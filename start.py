"""Unified launcher for SalineShield FastAPI backend (port 8000) and Vite frontend (port 5173)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"


def main() -> None:
    artifact_path = ROOT_DIR / "ml_engine" / "artifacts" / "surrogate.pt"
    if not artifact_path.exists():
        print("Surrogate weights not found. Generating dataset & training model first...")
        subprocess.run([sys.executable, str(ROOT_DIR / "ml_engine" / "generate_dataset.py")], check=True)
        subprocess.run([sys.executable, str(ROOT_DIR / "ml_engine" / "train_surrogate.py")], check=True)

    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin is None:
        raise RuntimeError("npm was not found on PATH. Please install Node.js 18+.")

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    frontend_cmd = [npm_bin, "run", "dev"]

    print("Starting SalineShield Backend API -> http://127.0.0.1:8000")
    backend_proc = subprocess.Popen(backend_cmd, cwd=str(ROOT_DIR))

    time.sleep(1.5)
    print("Starting SalineShield Frontend UI -> http://localhost:5173")
    frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(FRONTEND_DIR))

    def shutdown(*_args: object) -> None:
        print("\nShutting down SalineShield services...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, shutdown)

    try:
        while True:
            if backend_proc.poll() is not None:
                print(f"Backend exited unexpectedly with code {backend_proc.returncode}")
                shutdown()
            if frontend_proc.poll() is not None:
                print(f"Frontend exited unexpectedly with code {frontend_proc.returncode}")
                shutdown()
            time.sleep(1.0)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
