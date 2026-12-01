# SoundSense backend

The Go/Gin API listens on `http://127.0.0.1:9999`. A separate Python service listens on `http://127.0.0.1:8001` and loads the checkpoint once when it starts. Neither process requires a database.

## Setup

Run these commands in PowerShell from the SoundSense repository root. Use Go 1.26.3 and Python 3.12.

```powershell
Set-Location 'C:\Users\User\Desktop\ai_project\SoundSense'
Set-Location app/backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
go mod download
```

WAV uploads work directly. For MP3, M4A, OGG, FLAC, WebM, AAC, and Opus, install ffmpeg and make sure `ffmpeg -version` works in the Python service's terminal. On Windows you can install it with `winget install --id Gyan.FFmpeg -e` and reopen PowerShell.

## Start both processes

In one PowerShell terminal, from the SoundSense repository root, start Python.

```powershell
Set-Location app/backend
.\.venv\Scripts\python.exe -B inference_service.py
```

In a second PowerShell terminal, from the SoundSense repository root, start Go.

```powershell
Set-Location app/backend
go run ./cmd/server
```

The Python service defaults to `../../runs/deep_aug_set3_seed42` relative to this backend directory. It uses `best.pth` and `threshold.json`. Set `MODEL_RUN_DIR` to an absolute path or a path relative to this backend directory before starting Python to choose a different run. The same default and relative-path resolution apply if you launch Python from the repository root with `.\app\backend\.venv\Scripts\python.exe -B app/backend/inference_service.py`. For Go, use `go -C app/backend run ./cmd/server` from the repository root.

The Go server reads the optional `PORT` environment variable. If you change Python's `INFERENCE_PORT`, set Go's `INFERENCE_URL` to the corresponding loopback origin, for example `http://127.0.0.1:8002`. Set these variables in the terminals where you start the processes.

## API

| Method and route | Response |
| --- | --- |
| `GET /health` | Readiness of both processes. Returns HTTP 503 when inference is unavailable. |
| `GET /api/v1/classes` | The class names in checkpoint order, under `classes`. |
| `POST /api/v1/predict` | Prediction for one audio file in the multipart field `file`. |
| `GET /api/v1/ping` | `{"message":"pong"}` |

The prediction includes `label`, `confidence`, `threshold`, `duration_seconds`, and `windows`. Each window has `start_seconds`, `silent`, and `probabilities`. Probability positions match `GET /api/v1/classes`. The backend averages audible windows' probabilities before applying the saved threshold. Silent windows have `null` probabilities. An all-silent upload returns `"not sure"` with confidence `0`.

Uploads are limited to 64 MiB and 10 minutes. Python removes its temporary input file after preprocessing, including on preprocessing errors. Validation errors use a JSON `error` field.

The frontend will need to send `multipart/form-data` to `POST /api/v1/predict` with one `FormData` field named `file`. Let the browser set the multipart `Content-Type` with its boundary. Configure the frontend's API base URL to `http://127.0.0.1:9999` or proxy `/api` there. Direct browser requests are allowed from `http://localhost:5173` and `http://127.0.0.1:5173`.
