"""
AR-y YOLO Lab — Python Ultralytics GPU/CPU Edge Offload WebSocket Server

Install dependencies:
    pip install ultralytics fastapi uvicorn opencv-python websockets

Optional (for Apple Silicon MPS / NVIDIA CUDA GPU acceleration):
    Ensure PyTorch with CUDA or MPS support is installed before running.

Usage:
    python server/yolo_edge_server.py --model yolo26n.pt --port 8765
    python server/yolo_edge_server.py --model yolo11n.pt --device cuda --half
    python server/yolo_edge_server.py --model public/models/yolo26n-480-fp16.onnx

WebSocket Endpoints:
    ws://<host>:8765/ws
    ws://<host>:8765/
    ws://<host>:8765/ws-edge  (Vite HTTPS -> WSS proxy target)

Binary Frame Protocol (matches src/engine/runners/edgeWsRunner.ts):
    [0..7]   float64 LE  ptsMs
    [8..11]  uint32  LE  inputSize (e.g. 320, 416, 480, 640)
    [12..15] float32 LE  confThreshold
    [16..]   bytes       raw JPEG frame

Text JSON Protocol:
    {"type": "ping", "t": 12345} -> {"type": "pong", "t": 12345}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from ultralytics import YOLO

HEADER_STRUCT = struct.Struct("<dIf")  # 8-byte float64 + 4-byte uint32 + 4-byte float32 = 16 bytes


def select_device(requested: str) -> str:
    """Auto-select best available accelerator: cuda -> mps -> cpu."""
    if requested and requested.lower() != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def run_yolo_inference(
    model: YOLO,
    device: str,
    use_half: bool,
    jpeg_bytes: bytes,
    input_size: int,
    conf_threshold: float,
) -> tuple[list[dict[str, Any]], float]:
    """Decode JPEG bytes, run Ultralytics YOLO inference, and return normalized detections."""
    t0 = time.perf_counter()

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return [], round((time.perf_counter() - t0) * 1000.0, 3)

    imgsz = max(160, min(1280, int(input_size) if input_size > 0 else 480))
    conf = max(0.01, min(0.99, float(conf_threshold) if np.isfinite(conf_threshold) else 0.25))

    results = model.predict(
        source=frame,
        imgsz=imgsz,
        conf=conf,
        device=device,
        half=bool(use_half and device.startswith("cuda")),
        verbose=False,
    )

    detections: list[dict[str, Any]] = []
    if results:
        res = results[0]
        boxes = res.boxes
        names = res.names or getattr(model, "names", {})
        if boxes is not None and len(boxes) > 0:
            xyxyn = boxes.xyxyn.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy()

            for i in range(len(xyxyn)):
                x1, y1, x2, y2 = (
                    clamp01(xyxyn[i][0]),
                    clamp01(xyxyn[i][1]),
                    clamp01(xyxyn[i][2]),
                    clamp01(xyxyn[i][3]),
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                class_id = int(clss[i])
                if isinstance(names, dict):
                    label = str(names.get(class_id, f"cls_{class_id}"))
                elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                    label = str(names[class_id])
                else:
                    label = f"cls_{class_id}"

                detections.append(
                    {
                        "x1": round(x1, 4),
                        "y1": round(y1, 4),
                        "x2": round(x2, 4),
                        "y2": round(y2, 4),
                        "score": round(float(confs[i]), 4),
                        "classId": class_id,
                        "label": label,
                    }
                )

    server_infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return detections, server_infer_ms


def create_app(model_path: str, requested_device: str, use_half: bool) -> FastAPI:
    selected_device = select_device(requested_device)
    backend_name = f"ultralytics-{selected_device.split(':')[0]}"
    state: dict[str, Any] = {
        "model": None,
        "device": selected_device,
        "backend": backend_name,
        "use_half": use_half,
        "model_path": model_path,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        print(f"[yolo_edge_server] Loading model '{model_path}' on device='{selected_device}'...")
        model = YOLO(model_path)
        # Warmup pass with tiny blank frame so first live frame has minimal JIT latency
        warmup = np.zeros((320, 320, 3), dtype=np.uint8)
        model.predict(
            source=warmup,
            imgsz=320,
            conf=0.5,
            device=selected_device,
            half=bool(use_half and selected_device.startswith("cuda")),
            verbose=False,
        )
        state["model"] = model
        print(f"[yolo_edge_server] Ready (backend={backend_name})")
        yield
        state["model"] = None

    app = FastAPI(title="AR-y YOLO Edge Server", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok" if state["model"] is not None else "loading",
            "model": state["model_path"],
            "device": state["device"],
            "backend": state["backend"],
        }

    async def handle_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        client = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "unknown"
        print(f"[yolo_edge_server] Client connected: {client} ({websocket.url.path})")

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                text_data = message.get("text")
                if text_data is not None:
                    try:
                        payload = json.loads(text_data)
                        if isinstance(payload, dict) and payload.get("type") == "ping":
                            await websocket.send_text(
                                json.dumps({"type": "pong", "t": payload.get("t", time.time() * 1000)})
                            )
                    except json.JSONDecodeError as exc:
                        await websocket.send_text(json.dumps({"error": f"Invalid JSON: {exc}"}))
                    continue

                raw_bytes = message.get("bytes")
                if raw_bytes is None:
                    continue

                if len(raw_bytes) < HEADER_STRUCT.size:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "error": f"Binary header too short ({len(raw_bytes)} < {HEADER_STRUCT.size})",
                                "detections": [],
                            }
                        )
                    )
                    continue

                pts_ms, input_size, conf_threshold = HEADER_STRUCT.unpack_from(raw_bytes, 0)
                jpeg_bytes = raw_bytes[HEADER_STRUCT.size :]

                model = state["model"]
                if model is None:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "ptsMs": pts_ms,
                                "serverInferMs": 0.0,
                                "backend": state["backend"],
                                "detections": [],
                                "error": "Model still initializing",
                            }
                        )
                    )
                    continue

                detections, server_infer_ms = await asyncio.to_thread(
                    run_yolo_inference,
                    model,
                    state["device"],
                    state["use_half"],
                    jpeg_bytes,
                    input_size,
                    conf_threshold,
                )

                response = {
                    "ptsMs": pts_ms,
                    "serverInferMs": server_infer_ms,
                    "backend": state["backend"],
                    "detections": detections,
                }
                await websocket.send_text(json.dumps(response))
        except WebSocketDisconnect:
            pass
        finally:
            print(f"[yolo_edge_server] Client disconnected: {client}")

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await handle_ws(websocket)

    @app.websocket("/")
    async def root_ws_endpoint(websocket: WebSocket) -> None:
        await handle_ws(websocket)

    @app.websocket("/ws-edge")
    async def vite_proxy_ws_endpoint(websocket: WebSocket) -> None:
        await handle_ws(websocket)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AR-y YOLO Lab Python Ultralytics WebSocket Edge Server"
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "0.0.0.0"),
        help="Bind host (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8765")),
        help="Listen port (default: 8765 or PORT env)",
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="YOLO model weights or ONNX path (e.g. yolo26n.pt, yolo11n.pt, yolov8n.pt)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to run on: auto, cuda, mps, cpu (default: auto)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Enable FP16 half precision inference on CUDA",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(model_path=args.model, requested_device=args.device, use_half=args.half)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
