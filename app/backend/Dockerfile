FROM golang:1.26.3 AS go-build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN CGO_ENABLED=0 go build -o /out/soundsense-api ./cmd/server

FROM debian:bookworm-slim AS api
COPY --from=go-build /out/soundsense-api /usr/local/bin/soundsense-api
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/soundsense-api"]

FROM python:3.12-slim AS inference
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/soundsense-matplotlib
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install -r /tmp/requirements.txt
USER 10001:10001
WORKDIR /workspace/app/backend
CMD ["python", "-B", "inference_service.py"]