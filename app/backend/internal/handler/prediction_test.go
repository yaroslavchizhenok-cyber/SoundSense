package handler

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"soundsense/backend/internal/service"
)

type inferenceStub func(context.Context, string, []byte) (int, json.RawMessage, error)

func (inferenceStub) Health(context.Context) bool { return true }

func (inferenceStub) Classes(context.Context) ([]string, error) { return []string{"stub"}, nil }

func (stub inferenceStub) Predict(ctx context.Context, extension string, audio []byte) (int, json.RawMessage, error) {
	return stub(ctx, extension, audio)
}

func newTestRouter(stub inferenceStub) *gin.Engine {
	router := gin.New()
	router.Use(LocalCORS)
	Register(router, service.NewInference(stub))
	return router
}

func predictRequest(t *testing.T, ctx context.Context, audio string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("file", "clip.wav")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write([]byte(audio)); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/predict", &body).WithContext(ctx)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	return req
}

func TestConcurrentPredictionsKeepResultsWithRequests(t *testing.T) {
	var active atomic.Int32
	router := newTestRouter(func(_ context.Context, extension string, audio []byte) (int, json.RawMessage, error) {
		concurrent := active.Add(1)
		defer active.Add(-1)
		if concurrent != 1 || extension != ".wav" {
			return 0, nil, fmt.Errorf("concurrent model calls: %d, extension: %q", concurrent, extension)
		}
		time.Sleep(10 * time.Millisecond)
		result, err := json.Marshal(string(audio))
		return http.StatusOK, result, err
	})

	var requests sync.WaitGroup
	start := make(chan struct{})
	for index := range service.MaxPredictionRequests {
		clip := fmt.Sprintf("clip-%d", index)
		req := predictRequest(t, context.Background(), clip)
		req.Header.Set("Origin", "http://localhost:5177")
		expected, _ := json.Marshal(clip)
		requests.Go(func() {
			<-start
			response := httptest.NewRecorder()
			router.ServeHTTP(response, req)
			if response.Header().Get("Access-Control-Allow-Origin") != "http://localhost:5177" {
				t.Errorf("%s did not allow the local frontend origin", clip)
			}
			if response.Code != http.StatusOK || response.Body.String() != string(expected) {
				t.Errorf("%s got %d %s", clip, response.Code, response.Body)
			}
		})
	}
	close(start)
	requests.Wait()
}

type observedContext struct {
	context.Context
	waiting chan struct{}
	seen    sync.Once
}

func (ctx *observedContext) Done() <-chan struct{} {
	ctx.seen.Do(func() { close(ctx.waiting) })
	return ctx.Context.Done()
}

func TestPredictionQueueCancellationAndTimeout(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	defer func() {
		select {
		case <-release:
		default:
			close(release)
		}
	}()
	router := newTestRouter(func(_ context.Context, _ string, audio []byte) (int, json.RawMessage, error) {
		if string(audio) == "first" {
			close(started)
			<-release
		}
		result, err := json.Marshal(string(audio))
		return http.StatusOK, result, err
	})

	first := predictRequest(t, context.Background(), "first")
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		router.ServeHTTP(httptest.NewRecorder(), first)
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("first request did not reach inference")
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	observed := &observedContext{Context: ctx, waiting: make(chan struct{})}
	cancelled := predictRequest(t, observed, "cancelled")
	abandoned := httptest.NewRecorder()
	cancelledDone := make(chan struct{})
	go func() {
		defer close(cancelledDone)
		router.ServeHTTP(abandoned, cancelled)
	}()
	select {
	case <-observed.waiting:
	case <-time.After(5 * time.Second):
		t.Fatal("second request did not reach the queue")
	}
	cancel()
	select {
	case <-cancelledDone:
	case <-time.After(time.Second):
		t.Fatal("cancelled request remained in the queue")
	}
	if abandoned.Body.Len() != 0 {
		t.Fatalf("cancelled request got %s", abandoned.Body)
	}

	busy := httptest.NewRecorder()
	router.ServeHTTP(busy, predictRequest(t, context.Background(), "busy"))
	if busy.Code != http.StatusServiceUnavailable || busy.Header().Get("Retry-After") != "3" {
		t.Fatalf("queued request got %d %s", busy.Code, busy.Body)
	}

	close(release)
	<-finished
	next := httptest.NewRecorder()
	router.ServeHTTP(next, predictRequest(t, context.Background(), "next"))
	if next.Code != http.StatusOK || next.Body.String() != `"next"` {
		t.Fatalf("next request got %d %s", next.Code, next.Body)
	}
}
