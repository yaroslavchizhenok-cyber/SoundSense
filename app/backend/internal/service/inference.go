package service

import (
	"context"
	"encoding/json"
	"errors"
	"time"
)

const MaxPredictionRequests = 10
const predictionTimeout = 120 * time.Second
const predictionQueueTimeout = 3 * time.Second
const PredictionWriteTimeout = predictionQueueTimeout + predictionTimeout + 35*time.Second

var ErrPredictionQueueTimeout = errors.New("timed out waiting for sound analysis")

type inferenceRepository interface {
	Health(context.Context) bool
	Classes(context.Context) ([]string, error)
	Predict(context.Context, string, []byte) (int, json.RawMessage, error)
}

type PredictionTiming struct {
	Queue     time.Duration
	Inference time.Duration
}

type Inference struct {
	repository inferenceRepository
	slot       chan struct{}
}

func NewInference(repo inferenceRepository) *Inference {
	return &Inference{repository: repo, slot: make(chan struct{}, 1)}
}

func (i *Inference) Health(ctx context.Context) bool {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	return i.repository.Health(ctx)
}

func (i *Inference) Classes(ctx context.Context) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	return i.repository.Classes(ctx)
}

func (i *Inference) Predict(ctx context.Context, extension string, audio []byte) (int, json.RawMessage, PredictionTiming, error) {
	queuedAt := time.Now()
	queueCtx, stopWaiting := context.WithTimeout(ctx, predictionQueueTimeout)
	select {
	case i.slot <- struct{}{}:
		stopWaiting()
		defer func() { <-i.slot }()
	case <-queueCtx.Done():
		stopWaiting()
		if err := ctx.Err(); err != nil {
			return 0, nil, PredictionTiming{Queue: time.Since(queuedAt)}, err
		}
		return 0, nil, PredictionTiming{Queue: time.Since(queuedAt)}, ErrPredictionQueueTimeout
	}
	if err := ctx.Err(); err != nil {
		return 0, nil, PredictionTiming{Queue: time.Since(queuedAt)}, err
	}

	// Keep the slot until inference finishes, even if the HTTP client disconnects.
	predictCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), predictionTimeout)
	defer cancel()
	started := time.Now()
	status, result, err := i.repository.Predict(predictCtx, extension, audio)
	return status, result, PredictionTiming{Queue: started.Sub(queuedAt), Inference: time.Since(started)}, err
}
