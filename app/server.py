"""FastAPI service that exposes the model as a cloud API and serves the 3D GUI.

Endpoints
  GET  /          the 3D web client (app/client/index.html)
  GET  /health    liveness check
  POST /generate  {"prompt": str, "seconds": float} -> joints as JSON
"""
import socket
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .motion_utils import FPS, to_np

PAGE_PATH = Path(__file__).parent / "client" / "index.html"


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=300)
    seconds: float = Field(4.0, ge=1.0, le=10.0)


def create_app(generate_fn, info=None):
    """Build the FastAPI app.

    generate_fn(prompt, seconds) must return joints shaped (frames, 22, 3).
    Passing the function in keeps the server testable without a GPU or model.
    """
    app = FastAPI(title="FloodDiffusion Motion API")
    gpu_lock = threading.Lock()      # one generation at a time on the GPU
    info = info or {}

    @app.get("/health")
    def health():
        return {"status": "ok", **info}

    @app.post("/generate")
    def generate(req: GenerateRequest):
        t0 = time.time()
        with gpu_lock:
            joints = to_np(generate_fn(req.prompt, req.seconds))
        return {
            "prompt": req.prompt,
            "fps": FPS,
            "shape": list(joints.shape),
            "seconds": round(time.time() - t0, 2),
            "joints": np.round(joints, 3).tolist(),
        }

    @app.get("/", response_class=HTMLResponse)
    def home():
        return PAGE_PATH.read_text(encoding="utf-8")

    return app


def free_port():
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_in_thread(app, port=None):
    """Run uvicorn in a daemon thread (for notebooks). Returns the local URL."""
    import nest_asyncio
    import uvicorn

    nest_asyncio.apply()
    port = port or free_port()
    threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning"),
        daemon=True,
    ).start()
    time.sleep(3)
    return f"http://127.0.0.1:{port}"


if __name__ == "__main__":
    # Local run on a machine with a GPU:  python -m app.server
    import uvicorn

    from .model_loader import load_model
    from .motion_utils import generate_joints

    model, device = load_model()
    app = create_app(lambda p, s: generate_joints(model, p, s), {"device": str(device)})
    uvicorn.run(app, host="0.0.0.0", port=8000)
