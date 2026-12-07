package handler

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"soundsense/backend/internal/service"

	"github.com/gin-gonic/gin"
)

const maxFileSize = 64 << 20
const maxRequestSize = maxFileSize + (1 << 20)

var audioExtensions = map[string]bool{
	".wav": true, ".mp3": true, ".m4a": true, ".ogg": true,
	".flac": true, ".webm": true, ".aac": true, ".opus": true,
}

type api struct {
	inference *service.Inference
	uploads   chan struct{}
}

func Register(engine *gin.Engine, inference *service.Inference) {
	a := &api{
		inference: inference,
		uploads:   make(chan struct{}, service.MaxPredictionRequests),
	}
	engine.GET("/health", a.health)
	v1 := engine.Group("/api/v1")
	v1.GET("/ping", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"message": "pong"})
	})
	v1.GET("/classes", a.classes)
	v1.POST("/predict", a.predict)
}

func LocalCORS(c *gin.Context) {
	c.Writer.Header().Add("Vary", "Origin")
	origin := c.GetHeader("Origin")
	if origin != "" {
		frontendOrigin := strings.TrimSpace(os.Getenv("FRONTEND_ORIGIN"))
		if origin != "http://localhost:5177" && origin != "http://127.0.0.1:5177" &&
			!(strings.HasPrefix(frontendOrigin, "https://") && origin == frontendOrigin) {
			c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": "Origin is not allowed."})
			return
		}
		c.Header("Access-Control-Allow-Origin", origin)
		if c.Request.Method == http.MethodOptions && c.GetHeader("Access-Control-Request-Method") != "" {
			c.Header("Access-Control-Allow-Methods", "GET, POST")
			c.Header("Access-Control-Allow-Headers", "Content-Type")
			c.AbortWithStatus(http.StatusNoContent)
			return
		}
	}
	c.Next()
}

func (a *api) health(c *gin.Context) {
	ready := a.inference.Health(c.Request.Context())
	status := http.StatusOK
	if !ready {
		status = http.StatusServiceUnavailable
	}
	c.JSON(status, gin.H{"api_ready": true, "inference_ready": ready, "ready": ready})
}

func (a *api) classes(c *gin.Context) {
	classes, err := a.inference.Classes(c.Request.Context())
	if err != nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "Inference service is unavailable."})
		return
	}
	c.JSON(http.StatusOK, gin.H{"classes": classes})
}

func (a *api) predict(c *gin.Context) {
	select {
	case a.uploads <- struct{}{}:
		defer func() { <-a.uploads }()
	default:
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "Inference is busy. Try again shortly."})
		return
	}

	uploadStarted := time.Now()
	audio, extension, status, message := readUpload(c)
	uploadDuration := time.Since(uploadStarted)
	if status != 0 {
		c.JSON(status, gin.H{"error": message})
		return
	}
	requestCtx := c.Request.Context()
	status, result, timing, err := a.inference.Predict(requestCtx, extension, audio)
	defer func() {
		slog.Info("prediction timing",
			"upload_ms", float64(uploadDuration)/float64(time.Millisecond),
			"queue_ms", float64(timing.Queue)/float64(time.Millisecond),
			"inference_ms", float64(timing.Inference)/float64(time.Millisecond),
			"status", c.Writer.Status(),
			"client_cancelled", requestCtx.Err() != nil,
		)
	}()
	if errors.Is(err, context.Canceled) && requestCtx.Err() != nil {
		return
	}
	var timeout net.Error
	switch {
	case errors.Is(err, service.ErrPredictionQueueTimeout):
		c.Header("Retry-After", "3")
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "Sound analysis is busy. Try again in a few seconds."})
	case errors.Is(err, context.DeadlineExceeded), errors.As(err, &timeout) && timeout.Timeout():
		c.JSON(http.StatusGatewayTimeout, gin.H{"error": "Inference timed out."})
	case err != nil:
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "Inference service is unavailable."})
	case status == http.StatusOK, status == http.StatusBadRequest, status == http.StatusUnsupportedMediaType,
		status == http.StatusRequestEntityTooLarge, status == http.StatusUnprocessableEntity,
		status == http.StatusRequestTimeout, status == http.StatusServiceUnavailable:
		c.Data(status, "application/json", result)
	default:
		c.JSON(http.StatusBadGateway, gin.H{"error": "Inference service could not process the request."})
	}
}

func readUpload(c *gin.Context) ([]byte, string, int, string) {
	mediaType, _, err := mime.ParseMediaType(c.GetHeader("Content-Type"))
	if err != nil || mediaType != "multipart/form-data" {
		return nil, "", http.StatusUnsupportedMediaType, "Use multipart/form-data with a file field named file."
	}
	if c.Request.ContentLength > maxRequestSize {
		return nil, "", http.StatusRequestEntityTooLarge, "The maximum audio file size is 64 MiB."
	}
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, maxRequestSize)
	reader, err := c.Request.MultipartReader()
	if err != nil {
		return nil, "", http.StatusBadRequest, "Invalid multipart upload."
	}

	var audio []byte
	var extension string
	for {
		part, err := reader.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			status, message := uploadError(err)
			return nil, "", status, message
		}
		if part.FormName() != "file" {
			continue
		}
		if part.FileName() == "" || extension != "" {
			return nil, "", http.StatusBadRequest, "Send exactly one file in the file field."
		}
		extension = strings.ToLower(filepath.Ext(part.FileName()))
		if !audioExtensions[extension] {
			return nil, "", http.StatusUnsupportedMediaType, "Unsupported audio format."
		}
		audio, err = io.ReadAll(io.LimitReader(part, maxFileSize+1))
		if err != nil {
			status, message := uploadError(err)
			return nil, "", status, message
		}
		if len(audio) > maxFileSize {
			return nil, "", http.StatusRequestEntityTooLarge, "The maximum audio file size is 64 MiB."
		}
	}
	if extension == "" {
		return nil, "", http.StatusBadRequest, "A file field named file is required."
	}
	if len(audio) == 0 {
		return nil, "", http.StatusBadRequest, "The audio file is empty."
	}
	return audio, extension, 0, ""
}

func uploadError(err error) (int, string) {
	var tooLarge *http.MaxBytesError
	var timeout net.Error
	switch {
	case errors.As(err, &tooLarge):
		return http.StatusRequestEntityTooLarge, "The maximum audio file size is 64 MiB."
	case errors.As(err, &timeout) && timeout.Timeout():
		return http.StatusRequestTimeout, "The audio upload timed out."
	default:
		return http.StatusBadRequest, "Invalid or incomplete multipart upload."
	}
}
