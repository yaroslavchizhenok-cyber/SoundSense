package repository

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"time"
)

type Inference struct {
	endpoint url.URL
	client   *http.Client
}

func NewInference(address string) (*Inference, error) {
	if address == "" {
		address = "http://127.0.0.1:8001"
	}
	endpoint, err := url.Parse(address)
	if err != nil || endpoint.Scheme != "http" || endpoint.User != nil ||
		endpoint.RawQuery != "" || endpoint.Fragment != "" || (endpoint.Path != "" && endpoint.Path != "/") {
		return nil, errors.New("INFERENCE_URL must be a local HTTP origin")
	}
	ip := net.ParseIP(endpoint.Hostname())
	if ip == nil || !ip.IsLoopback() || endpoint.Port() == "" {
		return nil, errors.New("INFERENCE_URL must use a loopback IP address and an explicit port")
	}

	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	return &Inference{
		endpoint: *endpoint,
		client: &http.Client{
			Transport: transport,
			Timeout:   120 * time.Second,
			CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}, nil
}

func (i *Inference) Health(ctx context.Context) bool {
	var result struct {
		Ready bool `json:"ready"`
	}
	status, err := i.request(ctx, http.MethodGet, "/health", "", nil, &result)
	return err == nil && status == http.StatusOK && result.Ready
}

func (i *Inference) Classes(ctx context.Context) ([]string, error) {
	var result struct {
		Classes []string `json:"classes"`
	}
	status, err := i.request(ctx, http.MethodGet, "/classes", "", nil, &result)
	if err == nil && (status != http.StatusOK || len(result.Classes) == 0) {
		err = errors.New("inference classes unavailable")
	}
	return result.Classes, err
}

func (i *Inference) Predict(ctx context.Context, extension string, audio []byte) (int, json.RawMessage, error) {
	var result json.RawMessage
	status, err := i.request(ctx, http.MethodPost, "/predict", extension, audio, &result)
	return status, result, err
}

func (i *Inference) request(ctx context.Context, method, route, extension string, audio []byte, result any) (int, error) {
	endpoint := i.endpoint
	endpoint.Path = route
	if extension != "" {
		endpoint.RawQuery = url.Values{"extension": {extension}}.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint.String(), bytes.NewReader(audio))
	if err != nil {
		return 0, err
	}
	if method == http.MethodPost {
		req.Header.Set("Content-Type", "application/octet-stream")
	}

	resp, err := i.client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	const maxResponse = 2 << 20
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponse+1))
	if err != nil {
		return 0, err
	}
	if len(body) > maxResponse {
		return 0, errors.New("inference response too large")
	}
	if err := json.Unmarshal(body, result); err != nil {
		return 0, fmt.Errorf("decode inference response: %w", err)
	}
	return resp.StatusCode, nil
}
