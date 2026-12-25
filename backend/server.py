"""
server.py — Production FastAPI SSE inference server for FLOW·221 (TensorRT 11.5 + TAEF1).

Example launch:
  python server.py \
    --engine trt_artifacts/unet_mixed_fp16_b8.engine \
    --tag_encoder trt_artifacts/tag_encoder_ema.pt \
    --vocab tag_vocab.json \
    --stats latent_stats.pt \
    --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from engine import GenerationCancelled, InferenceEngine, parse_tags_report
from schemas import CompleteResponse, GenerateStreamRequest, HealthResponse, TagValidationResponse


def format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


class ServerRuntime:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.engine: Optional[InferenceEngine] = None
        # Strictly 1 GPU worker thread guarantees TensorRT context thread-safety
        self.gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trt-gpu")
        self.gpu_lock = asyncio.Lock()


def create_app(args: argparse.Namespace) -> FastAPI:
    rt = ServerRuntime(args)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        # Load TensorRT engine on the dedicated GPU thread so CUDA context affinity stays consistent
        rt.engine = await loop.run_in_executor(
            rt.gpu_executor,
            lambda: InferenceEngine(
                engine_path=args.engine,
                tag_encoder_path=args.tag_encoder,
                vocab_path=args.vocab,
                stats_path=args.stats,
                split_cfg=args.split_cfg,
                preview_jpeg_quality=args.preview_quality,
                save_dir=args.save_dir,
            ),
        )
        yield
        rt.gpu_executor.shutdown(wait=False)

    app = FastAPI(title="DanFlow 221M Inference Server", version="1.1.0", lifespan=lifespan)

    origins: List[str] = [o.strip() for o in args.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        if rt.engine is None:
            raise HTTPException(status_code=503, detail="Inference engine is still initializing.")
        return HealthResponse(**rt.engine.get_health(is_busy=rt.gpu_lock.locked()))

    @app.get("/api/tags/validate", response_model=TagValidationResponse)
    async def validate_tags(prompt: str = Query(default="")) -> TagValidationResponse:
        if rt.engine is None:
            raise HTTPException(status_code=503, detail="Inference engine is still initializing.")
        kept, dropped, truncated = parse_tags_report(prompt, rt.engine.vocab)
        return TagValidationResponse(
            kept=kept,
            dropped=dropped,
            total_valid=len(kept),
            truncated_count=truncated,
        )

    @app.post("/api/generate/stream")
    async def generate_stream(body: GenerateStreamRequest, request: Request) -> StreamingResponse:
        if rt.engine is None:
            raise HTTPException(status_code=503, detail="Inference engine is still initializing.")

        engine = rt.engine
        loop = asyncio.get_running_loop()

        async def event_generator() -> AsyncGenerator[str, None]:
            # Notify client immediately if another batch is currently using the GPU
            if rt.gpu_lock.locked():
                yield format_sse(
                    "status",
                    {"phase": "encoding", "message": "Waiting for GPU queue..."},
                )

            async with rt.gpu_lock:
                if await request.is_disconnected():
                    return

                queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
                cancel_event = threading.Event()

                def emit_from_gpu_thread(event_name: str, data: Dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(queue.put_nowait, format_sse(event_name, data))

                def gpu_task() -> None:
                    try:
                        engine.run_streaming(body, emit=emit_from_gpu_thread, cancel_event=cancel_event)
                    except GenerationCancelled:
                        pass
                    except torch.cuda.OutOfMemoryError:
                        engine.recover_oom()
                        emit_from_gpu_thread(
                            "error",
                            {
                                "message": (
                                    "CUDA out of memory. Try restarting server with --split_cfg "
                                    "or reducing concurrent GPU usage."
                                )
                            },
                        )
                    except Exception as exc:
                        emit_from_gpu_thread("error", {"message": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                worker_future = loop.run_in_executor(rt.gpu_executor, gpu_task)

                try:
                    while True:
                        try:
                            chunk = await asyncio.wait_for(queue.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            if await request.is_disconnected():
                                cancel_event.set()
                                break
                            continue

                        if chunk is None:
                            break

                        yield chunk

                        if await request.is_disconnected():
                            cancel_event.set()
                            break
                finally:
                    cancel_event.set()
                    # Ensure GPU thread finishes cleanly before releasing rt.gpu_lock
                    await asyncio.shield(worker_future)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/generate", response_model=CompleteResponse)
    async def generate_sync(body: GenerateStreamRequest) -> CompleteResponse:
        """Non-streaming JSON fallback endpoint returning the final `complete` payload."""
        if rt.engine is None:
            raise HTTPException(status_code=503, detail="Inference engine is still initializing.")

        engine = rt.engine
        loop = asyncio.get_running_loop()
        no_preview_req = body.model_copy(update={"live_preview": False, "preview_every": 0})

        async with rt.gpu_lock:
            cancel_event = threading.Event()
            try:
                result = await loop.run_in_executor(
                    rt.gpu_executor,
                    lambda: engine.run_streaming(
                        no_preview_req,
                        emit=lambda _ev, _data: None,
                        cancel_event=cancel_event,
                    ),
                )
                return CompleteResponse(**result)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except torch.cuda.OutOfMemoryError as exc:
                engine.recover_oom()
                raise HTTPException(
                    status_code=507,
                    detail="CUDA out of memory. Restart server with --split_cfg.",
                ) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Optional: serve the built React frontend (dist/) from the same port
    if args.frontend_dist:
        dist_path = Path(args.frontend_dist).resolve()
        if not dist_path.is_dir():
            raise SystemExit(f"--frontend-dist directory not found: {dist_path}")
        app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="frontend")
        print(f"[server] Serving built frontend from: {dist_path}")

    return app


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DanFlow 221M TensorRT FastAPI SSE Server")
    ap.add_argument("--engine", required=True, help="Path to TensorRT .engine file")
    ap.add_argument("--tag_encoder", required=True, help="Path to tag_encoder_ema.pt")
    ap.add_argument("--vocab", required=True, help="Path to tag_vocab.json")
    ap.add_argument("--stats", required=True, help="Path to latent_stats.pt")

    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--split_cfg",
        action="store_true",
        help="Run cond/uncond sequentially (halves UNet VRAM on 4GB GPUs)",
    )
    ap.add_argument(
        "--preview_quality",
        type=int,
        default=80,
        help="JPEG quality (50-95) for live denoising preview frames",
    )
    ap.add_argument(
        "--save_dir",
        default=None,
        help="Optional directory to auto-archive every batch + JSON sidecar to disk",
    )
    ap.add_argument(
        "--cors_origins",
        default="http://localhost:5173,http://127.0.0.1:5173",
        help="Comma-separated allowed CORS origins (use * for LAN testing)",
    )
    ap.add_argument(
        "--frontend_dist",
        default=None,
        help="Optional path to Vite production dist/ folder to serve UI + API on one port",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args)
    # workers=1 is mandatory so only a single process owns the TensorRT CUDA engine
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
