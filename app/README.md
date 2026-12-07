# SoundSense app

SoundSense runs locally with a React frontend, a Go API, and a Python audio inference service. The repository includes the default model checkpoint. No database or model training is needed.

[Live frontend](https://aiproject-dun-nu.vercel.app/) · [Production API ping](https://soundsense-api-production.up.railway.app/api/v1/ping)

## Get the code

If you already have the repository, open a terminal in its root. Otherwise, clone the app branch:

```sh
git clone --branch person_E https://github.com/yaroslavchizhenok-cyber/SoundSense.git
cd SoundSense
```

Install Node.js 24 LTS with npm for the frontend. Choose one setup below and follow its frontend startup steps.

## Option 1. Run the backend with Docker Compose

On Windows or macOS, start Docker Desktop. On Linux, use Docker Desktop or start Docker Engine with the Compose plugin installed. [Docker Compose installation](https://docs.docker.com/compose/install/)

From the repository root, run this command on any of the three platforms:

```sh
docker compose --env-file app/.env -f app/backend/docker.compose.yml up --build
```

Docker Compose starts **the backend only** (the Go API and Python model). The images include the backend dependencies and FFmpeg.

Leave Docker Compose running. Open a **second terminal** in the repository root and start the frontend:

```sh
cd app/frontend
npm ci
npm run dev
```

Run `npm ci` on first setup or after dependencies change. If PowerShell blocks `npm.ps1`, use the `npm.cmd` equivalents. Open [SoundSense](http://localhost:5177) and wait for [backend readiness](http://127.0.0.1:8888/health) to show `"ready": true` before analyzing audio.

## Option 2. Run the backend without Docker

Install Go 1.26.3 or newer and Python 3.12. For microphone recordings and compressed uploads, install FFmpeg and make sure `ffmpeg -version` works in the terminal that will run Python.

| Platform | FFmpeg installation example |
| --- | --- |
| Windows | `winget install --id Gyan.FFmpeg -e`, then reopen PowerShell |
| macOS with Homebrew | `brew install ffmpeg` |
| Debian or Ubuntu | `sudo apt install ffmpeg` |

### Install Python dependencies

Run the block for your platform from the repository root.

**Windows PowerShell**

```powershell
cd app/backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Windows, use `python` when `python --version` reports 3.12. If you use the Python launcher, use `py -3.12 -m venv .venv` to create the environment.

**macOS or Linux (bash/zsh)**

```sh
cd app/backend
python3.12 -m venv .venv

# On macOS
.venv/bin/python -m pip install torch

# On Linux, run this instead of the macOS command
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch

# On either platform
.venv/bin/python -m pip install -r requirements.txt
```

If the Linux `venv` command reports that `ensurepip` is unavailable, install your distribution's venv package for Python 3.12. See the [PyTorch installer](https://pytorch.org/get-started/locally/) for platform and hardware support.

### Start Python and Go

Open two terminals at the repository root and leave each process running.

**Terminal 1 — Python inference on port 8001**

Windows PowerShell:

```powershell
cd app/backend
.\.venv\Scripts\python.exe -B inference_service.py
```

macOS or Linux:

```sh
cd app/backend
.venv/bin/python -B inference_service.py
```

**Terminal 2 — Go API on port 8888**

```sh
go -C app/backend mod download
go -C app/backend run ./cmd/server
```

## Start the frontend after a native backend launch

Open another terminal at the repository root.

```sh
cd app/frontend
npm ci
npm run dev
```

If Windows PowerShell blocks `npm.ps1`, use `npm.cmd ci` and `npm.cmd run dev`. Vite uses port 5177 and reports an error if the port is already in use.

Open [http://localhost:5177](http://localhost:5177) and record a clip or attach an audio file. The development frontend uses `http://127.0.0.1:8888/api/v1` by default. See [Environment configuration](#environment-configuration) to change the API URL.

## Check the backend

Open [API ping](http://127.0.0.1:8888/api/v1/ping) to check for `{"message":"pong"}`. Open [backend readiness](http://127.0.0.1:8888/health) and wait for `"ready": true` before analyzing audio. Press Ctrl+C in each terminal to stop the processes.

See the [API reference](#api-reference) for routes and configuration.

## Environment configuration

[`app/.env`](.env) holds the shared public URLs and local Go settings. Vite reads `VITE_LOCAL_API_BASE_URL` for development and `VITE_HOSTED_API_BASE_URL` for production builds. An exported `VITE_API_BASE_URL` overrides either default. Change the API URL together with `PORT` if you use a different local port, then restart the services. Keep secrets in deployment settings or private process variables.

Go reads the shared file when started with the native command above. Compose reads `PORT` from it for the host port. Python reads `INFERENCE_PORT` from its process environment. If you change the Python port in a native run, also update Go's `INFERENCE_URL`.

The default model uses `best.pth` and `threshold.json` in `runs/deep_aug_set3_seed42`. To use another checkpoint in a native run, set `MODEL_RUN_DIR` in Python's terminal to an absolute path or a path relative to `app/backend`.

### Vercel frontend

Use `app/frontend` as the project root. Enable **Include source files outside of the Root Directory in the Build Step** so Vite can read `app/.env`. To override the production URL, set `VITE_API_BASE_URL` in Vercel's environment settings and redeploy. [Vercel settings for shared files](https://vercel.com/docs/monorepos/monorepo-faq) · [Vercel environment variables](https://vercel.com/docs/environment-variables)

### Railway backend

Use the repository root as the service root so the Docker build can access the checkpoint. Set these values in the Railway service's **Variables** tab:

```dotenv
RAILWAY_DOCKERFILE_PATH=/app/backend/Dockerfile.railway
API_HOST=0.0.0.0
FRONTEND_ORIGIN=https://aiproject-dun-nu.vercel.app
INFERENCE_PORT=8001
INFERENCE_URL=http://127.0.0.1:8001
```

`FRONTEND_ORIGIN` is the public Vercel origin without a path or trailing slash. Go receives Railway's `PORT` at runtime. Redeploy after applying the variables. [Railway variables](https://docs.railway.com/variables) · [Railway Dockerfiles](https://docs.railway.com/builds/dockerfiles)

## API reference
| Method and route | Response |
| --- | --- |
| `GET /health` | Readiness of both processes. Returns HTTP 503 when inference is unavailable. |
| `GET /api/v1/classes` | The class names in checkpoint order, under `classes`. |
| `POST /api/v1/predict` | Prediction for one audio file in the multipart field `file`. |
| `GET /api/v1/ping` | `{"message":"pong"}` |

The prediction includes `label`, `confidence`, `threshold`, `duration_seconds`, and `windows`. Each window has `start_seconds`, `silent`, and `probabilities`. Probability positions match `GET /api/v1/classes`. The backend averages audible windows' probabilities before applying the saved threshold. Silent windows have `null` probabilities. An all-silent upload returns `"not sure"` with confidence `0`.

Up to 10 prediction requests can be in flight, including uploads. The inference service processes one prediction at a time. A full queue or a wait beyond three seconds returns HTTP 503. The Go API logs upload, queue, and inference durations in milliseconds for valid prediction uploads.

Uploads are limited to 64 MiB and 10 minutes. Python removes its temporary input file after preprocessing, including on preprocessing errors. Validation errors use a JSON `error` field.

For browser uploads, send a `FormData` field named `file` and let the browser set the multipart boundary. The API accepts local requests from `http://localhost:5177` and `http://127.0.0.1:5177`.

## App structure

```text
app/
├── .env                      Shared URLs and local API defaults
├── .gitignore                App-wide Git ignore rules
├── README.md                 Setup, deployment, and API reference
├── backend/
│   ├── cmd/server/           Go entry point and dependency wiring
│   ├── internal/
│   │   ├── handler/          HTTP routes, upload validation, and API tests
│   │   ├── service/          Audio analysis workflow and prediction queue
│   │   └── repository/       HTTP client for Python inference
│   ├── inference_service.py  Model loading and audio inference
│   ├── go.mod                Go module and dependencies
│   ├── go.sum                Go dependency checksums
│   ├── requirements.txt      Python dependencies
│   ├── docker.compose.yml     Local backend services
│   ├── Dockerfile            Local Docker images
│   └── Dockerfile.railway    Railway backend image
└── frontend/
    ├── public/               Static assets
    ├── src/
    │   ├── components/       Monitor graphics, activity panel, and UI controls
    │   ├── layouts/          Shared page layout
    │   ├── lib/              API client and UI utilities
    │   ├── pages/            Sound monitor and recording workflow
    │   ├── routes/           Browser routes
    │   └── main.tsx          React entry point
    ├── package.json           Frontend dependencies and commands
    └── vite.config.ts        Dev server and shared environment settings
```
