package handler

import (
	"context"
	"errors"
	"io"
	"mime"
	"net"
	"net/http"
	"path/filepath"
	"strings"
	"time"

	"soundsense/backend/internal/repository"

	"github.com/gin-gonic/gin"
)

const maxFileSize = 64 << 20
const maxRequestSize = maxFileSize + (1 << 20)
const maxPredictionRequests = 10
const predictionTimeout = 120 * time.Second
const predictionQueueTimeout = (maxPredictionRequests - 1) * predictionTimeout
const PredictionWriteTimeout = predictionQueueTimeout + predictionTimeout + 35*time.Second

var audioExtensions = map[string]bool{
	".wav": true, ".mp3": true, ".m4a": true, ".ogg": true,
	".flac": true, ".webm": true, ".aac": true, ".opus": true,
}

type api struct {
	inference     *repository.Inference
	uploads       chan struct{}
	inferenceSlot chan struct{}
}

func Register(engine *gin.Engine, inference *repository.Inference) {
	a := &api{
		inference:     inference,
		uploads:       make(chan struct{}, maxPredictionRequests),
		inferenceSlot: make(chan struct{}, 1),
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
	if origin == "http://localhost:5173" || origin == "http://127.0.0.1:5173" {
		c.Header("Access-Control-Allow-Origin", origin)
		if c.Request.Method == http.MethodOptions && c.GetHeader("Access-Control-Request-Method") != "" {
			c.Header("Access-Control-Allow-Methods", "GET, POST")
			c.Header("Access-Control-Allow-Headers", "Content-Type")
			c.AbortWithStatus(http.StatusNoContent)
			return
		}
	}
	if origin != "" && origin != "http://localhost:5173" && origin != "http://127.0.0.1:5173" {
		c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": "Origin is not allowed."})
		return
	}
	c.Next()
}

func (a *api) health(c *gin.Context) {
	ctx, cancel := context.WithTimeout(c.Request.Context(), 2*time.Second)
	defer cancel()
	ready := a.inference.Health(ctx)
	status := http.StatusOK
	if !ready {
		status = http.StatusServiceUnavailable
	}
	c.JSON(status, gin.H{"api_ready": true, "inference_ready": ready, "ready": ready})
}

func (a *api) classes(c *gin.Context) {
	ctx, cancel := context.WithTimeout(c.Request.Context(), 2*time.Second)
	defer cancel()
	classes, err := a.inference.Classes(ctx)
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

	audio, extension, status, message := readUpload(c)
	if status != 0 {
		c.JSON(status, gin.H{"error": message})
		return
	}
	requestCtx := c.Request.Context()
	queueCtx, stopWaiting := context.WithTimeout(requestCtx, predictionQueueTimeout)
	select {
	case a.inferenceSlot <- struct{}{}:
		stopWaiting()
		defer func() { <-a.inferenceSlot }()
	case <-queueCtx.Done():
		stopWaiting()
		if requestCtx.Err() == nil {
			c.JSON(http.StatusGatewayTimeout, gin.H{"error": "Timed out waiting for sound analysis."})
		}
		return
	}
	if requestCtx.Err() != nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(requestCtx), predictionTimeout)
	defer cancel()
	status, result, err := a.inference.Predict(ctx, extension, audio)
	var timeout net.Error
	switch {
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
