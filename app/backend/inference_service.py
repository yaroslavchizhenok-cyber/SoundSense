import json
import os
import shutil
import struct
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

BACKEND = Path(__file__).resolve().parent
ROOT = BACKEND.parent.parent
DEFAULT_RUN = BACKEND / "../../runs/deep_aug_set3_seed42"
MAX_BYTES = 64 * 1024 * 1024

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np

import adapter_for_app
from adapter_for_app import AudioError, FFMPEG_TYPES, MAX_SECONDS, prepare_file
from predict import NOT_SURE, decide, load_bundle, predict_scaled


def validate_wav(data):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("Could not read this WAV file.")
    sample_rate = 0
    frame_size = 0
    position = 12
    while position + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, position)
        start = position + 8
        available = min(size, len(data) - start)
        if name == b"fmt " and available >= 16:
            _, channels, sample_rate, _, frame_size = struct.unpack_from("<HHIIH", data, start)
            if not sample_rate or not channels or frame_size < channels or frame_size % channels:
                raise AudioError("Could not read this WAV file.")
        elif name == b"data" and sample_rate:
            if available // frame_size > MAX_SECONDS * sample_rate:
                raise AudioError(f"The recording is longer than {MAX_SECONDS // 60} minutes.")
            return
        position = start + size + (size & 1)
    raise AudioError("Could not read this WAV file.")


def matches_compressed_format(data, extension):
    if extension == ".m4a":
        return data[4:8] in {b"ftyp", b"free", b"wide", b"mdat", b"moov"}
    if extension in {".ogg", ".opus"}:
        return data.startswith(b"OggS")
    if extension == ".flac":
        return data.startswith(b"fLaC") or data.startswith(b"ID3")
    if extension == ".webm":
        return data.startswith(b"\x1a\x45\xdf\xa3")
    if extension == ".aac" and data.startswith(b"ADIF"):
        return True
    return data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 255 and data[1] & 224 == 224)


def classify(bundle, audio, extension):
    if extension == ".wav":
        validate_wav(audio)
    elif not matches_compressed_format(audio, extension):
        raise AudioError("Could not decode this audio file.")

    stats = (bundle["mean"], bundle["std"])
    with TemporaryDirectory(prefix="soundsense-") as directory:
        path = Path(directory) / f"audio{extension}"
        path.write_bytes(audio)
        try:
            prepared = prepare_file(path, stats)
        except (ValueError, ZeroDivisionError, struct.error):
            raise AudioError("Could not decode this audio file.") from None
    if not np.isfinite(prepared.features).all():
        raise AudioError("The audio file contains invalid samples.")

    windows = [
        {"start_seconds": float(start), "silent": bool(silent), "probabilities": None}
        for start, silent in zip(prepared.starts, prepared.silent)
    ]
    label, confidence = NOT_SURE, 0.0
    audible = np.flatnonzero(~prepared.silent)
    if audible.size:
        probabilities = predict_scaled(bundle, prepared.features[audible])
        if not np.isfinite(probabilities).all():
            raise ValueError("Inference returned invalid probabilities")
        for index, scores in zip(audible, probabilities):
            windows[index]["probabilities"] = scores.tolist()
        label, confidence = decide(bundle, probabilities.mean(axis=0))

    return {
        "label": label,
        "confidence": confidence,
        "threshold": bundle["threshold"],
        "duration_seconds": prepared.duration,
        "windows": windows,
    }


class InferenceServer(ThreadingHTTPServer):
    def __init__(self, address, bundle):
        self.bundle = bundle
        self.slot = BoundedSemaphore(1)
        super().__init__(address, InferenceHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(30)
        return connection, address


class InferenceHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, status, result):
        payload = json.dumps(result, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def send_error(self, code, message=None, explain=None):
        self.send_json(code, {"error": HTTPStatus(code).phrase})

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ready": True})
        elif self.path == "/classes":
            self.send_json(200, {"classes": self.server.bundle["classes"]})
        else:
            self.send_error(404)

    def do_POST(self):
        endpoint = urlsplit(self.path)
        if endpoint.path != "/predict":
            self.send_error(404)
            return
        if self.headers.get("Content-Type") != "application/octet-stream":
            self.send_error(415)
            return
        extension = parse_qs(endpoint.query).get("extension", [""])[0]
        if extension != ".wav" and extension not in FFMPEG_TYPES:
            self.send_json(415, {"error": "Unsupported audio format."})
            return
        if extension != ".wav" and shutil.which("ffmpeg") is None:
            self.send_json(415, {"error": "This format requires ffmpeg. Please upload a WAV file."})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = 0
        if size <= 0:
            self.send_json(400, {"error": "The audio file is empty or incomplete."})
            return
        if size > MAX_BYTES:
            self.send_json(413, {"error": "The maximum audio file size is 64 MiB."})
            return
        if not self.server.slot.acquire(blocking=False):
            self.send_json(503, {"error": "Inference is busy. Try again shortly."})
            return

        try:
            audio = self.rfile.read(size)
            if len(audio) != size:
                self.send_json(400, {"error": "The audio upload is incomplete."})
                return
            result = classify(self.server.bundle, audio, extension)
        except TimeoutError:
            self.send_json(408, {"error": "The audio upload timed out."})
        except AudioError as exc:
            self.send_json(422, {"error": str(exc)})
        except ConnectionError:
            return
        except Exception:
            print("SoundSense inference failed.", file=sys.stderr, flush=True)
            self.send_json(500, {"error": "Inference could not process the audio."})
        else:
            self.send_json(200, result)
        finally:
            self.server.slot.release()


def main():
    adapter_for_app.SILENCE_DB = -60.0
    port = int(os.environ.get("INFERENCE_PORT", "8001"))
    run_dir = Path(os.environ.get("MODEL_RUN_DIR") or DEFAULT_RUN).expanduser()
    if not run_dir.is_absolute():
        run_dir = BACKEND / run_dir
    run_dir = run_dir.resolve()
    if not (run_dir / "threshold.json").is_file():
        raise SystemExit("The selected model run is missing threshold.json.")
    bundle = load_bundle(run_dir)
    if not 0 <= bundle["threshold"] <= 1:
        raise SystemExit("The saved confidence threshold must be between zero and one.")
    with InferenceServer(("127.0.0.1", port), bundle) as server:
        print(f"SoundSense inference ready on http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
