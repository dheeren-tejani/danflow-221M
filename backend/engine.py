"""
engine.py — High-throughput TensorRT 11.5 + TAEF1 streaming inference engine.
Supports all 5 aspect-ratio buckets, zero GPU pipeline bubbles, async CPU preview encoding,
and 4GB VRAM safety.
"""
from __future__ import annotations

import base64
import gc
import io
import json
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import tensorrt as trt
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from PIL import Image

from trt.model_export_def import (
    BUCKET_DIMS,
    BUCKET_LATENT_HW,
    BUCKET_TO_AR,
    FLUX_SCALING_FACTOR,
    FLUX_SHIFT_FACTOR,
    LATENT_CHANNELS,
    LATENT_H,
    LATENT_W,
    NUM_TRAIN_TIMESTEPS,
    TAG_MAX_LEN,
    TIME_SHIFT,
    ModelConfig,
    TagEncoder,
    encode_prompts_cpu,
)
from schemas import DEFAULT_BUCKET_ID, GenerateStreamRequest

NATIVE_WIDTH = LATENT_W * 8   # 448 (default 3:4 fallback)
NATIVE_HEIGHT = LATENT_H * 8  # 576 (default 3:4 fallback)


class GenerationCancelled(Exception):
    """Raised internally when the client disconnects or aborts mid-generation."""


def parse_tags_report(text: str, vocab: Dict[str, int]) -> Tuple[List[str], List[str], int]:
    """Mirrors parse_prompt_to_ids() in model_export_def.py for tag diagnostics."""
    if not text or not text.strip():
        return [], [], 0
    raw = [t.strip().lower().replace(" ", "_") for t in text.split(",") if t.strip()]
    seen, kept, dropped = set(), [], []
    for t in raw:
        if t in seen:
            continue
        seen.add(t)
        if t in vocab:
            kept.append(t)
        else:
            dropped.append(t)
    truncated = max(0, len(kept) - TAG_MAX_LEN)
    return kept[:TAG_MAX_LEN], dropped, truncated


def uint8_hwc_to_b64(arr_hwc, fmt: str = "PNG", jpeg_quality: int = 76) -> str:
    img = Image.fromarray(arr_hwc, mode="RGB")
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=False)
    else:
        # compress_level=1 is ~3x faster than level 3/6 with near-identical size
        img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TRTUNetRunner:
    """
    Zero-copy TensorRT 11.5 runner using PyTorch CUDA tensors + execute_async_v3.
    Automatically supports both single-profile dynamic-H/W engines and multi-profile
    per-bucket engines.
    """

    def __init__(self, engine_path: str, device: torch.device = torch.device("cuda")):
        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.stream = torch.cuda.Stream(device=self.device)

        with open(engine_path, "rb") as f:
            engine_bytes = f.read()

        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        for req in ("x", "t", "context", "attn_bias", "v_pred"):
            if req not in io_names:
                raise RuntimeError(f"Missing tensor '{req}' in engine IO: {io_names}")

        # Inspect all optimization profiles to detect supported aspect-ratio buckets
        num_profiles = int(self.engine.num_optimization_profiles)
        self._profiles: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []
        for p_idx in range(num_profiles):
            min_s, opt_s, max_s = self.engine.get_tensor_profile_shape("x", p_idx)
            self._profiles.append(
                (
                    tuple(int(d) for d in min_s),
                    tuple(int(d) for d in opt_s),
                    tuple(int(d) for d in max_s),
                )
            )

        if not self._profiles:
            raise RuntimeError("TensorRT engine exposes zero optimization profiles for 'x'.")

        self.max_unet_batch = max(p[2][0] for p in self._profiles)
        self.supported_buckets: List[int] = []
        self.bucket_max_batch: Dict[int, int] = {}

        for b_id, (lat_h, lat_w) in sorted(BUCKET_LATENT_HW.items()):
            matching = [
                max_s[0]
                for (min_s, _opt_s, max_s) in self._profiles
                if (min_s[2] <= lat_h <= max_s[2]) and (min_s[3] <= lat_w <= max_s[3])
            ]
            if matching:
                self.supported_buckets.append(b_id)
                self.bucket_max_batch[b_id] = max(matching)

        if not self.supported_buckets:
            raise RuntimeError(
                f"Engine 'x' profiles {self._profiles} do not match any bucket in BUCKET_LATENT_HW={BUCKET_LATENT_HW}."
            )

        self._active_profile: int = 0
        self._out_buf: Optional[torch.Tensor] = None
        self._last_shapes: Optional[tuple] = None

    def get_max_batch_for_bucket(self, bucket_id: int) -> int:
        return self.bucket_max_batch.get(bucket_id, 0)

    def _select_profile(self, batch: int, lat_h: int, lat_w: int) -> int:
        best_idx: Optional[int] = None
        best_rank: Tuple[int, int, int] = (-1, -1, -1)
        for p_idx, (min_s, opt_s, max_s) in enumerate(self._profiles):
            if not (
                min_s[0] <= batch <= max_s[0]
                and min_s[2] <= lat_h <= max_s[2]
                and min_s[3] <= lat_w <= max_s[3]
            ):
                continue
            exact_hw = 1 if (min_s[2] == max_s[2] == lat_h and min_s[3] == max_s[3] == lat_w) else 0
            opt_hw = 1 if (opt_s[2] == lat_h and opt_s[3] == lat_w) else 0
            hw_span = (max_s[2] - min_s[2]) + (max_s[3] - min_s[3])
            rank = (exact_hw, opt_hw, -hw_span)
            if rank > best_rank:
                best_rank = rank
                best_idx = p_idx

        if best_idx is None:
            raise RuntimeError(
                f"No TensorRT profile supports x shape (B={batch}, C={LATENT_CHANNELS}, "
                f"H={lat_h}, W={lat_w}). Profiles: {self._profiles}"
            )
        return best_idx

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.to(device=self.device, dtype=torch.float32).contiguous()
        t_c = t.to(device=self.device, dtype=torch.float32).contiguous()
        ctx_c = context.to(device=self.device, dtype=torch.float32).contiguous()
        bias_c = attn_bias.to(device=self.device, dtype=torch.float32).contiguous()

        cur_stream = torch.cuda.current_stream(self.device)
        stream_ptr = cur_stream.cuda_stream

        # Switch optimization profile cleanly when using a multi-profile per-bucket engine
        if len(self._profiles) > 1:
            target_profile = self._select_profile(x_c.shape[0], x_c.shape[2], x_c.shape[3])
            if target_profile != self._active_profile:
                cur_stream.synchronize()
                if not self.context.set_optimization_profile_async(target_profile, stream_ptr):
                    raise RuntimeError(f"Failed to switch TensorRT optimization profile to {target_profile}")
                self._active_profile = target_profile
                self._last_shapes = None

        shapes = (tuple(x_c.shape), tuple(t_c.shape), tuple(ctx_c.shape), tuple(bias_c.shape))
        if shapes != self._last_shapes:
            # Release previous shape buffer first to avoid momentary VRAM spikes on 4GB GPUs
            self._out_buf = None
            if not self.context.set_input_shape("x", shapes[0]):
                raise RuntimeError(
                    f"Invalid x shape {shapes[0]} for profile {self._active_profile} "
                    f"(bounds={self._profiles[self._active_profile]})"
                )
            if not self.context.set_input_shape("t", shapes[1]):
                raise RuntimeError(f"Invalid t shape {shapes[1]}")
            if not self.context.set_input_shape("context", shapes[2]):
                raise RuntimeError(f"Invalid context shape {shapes[2]}")
            if not self.context.set_input_shape("attn_bias", shapes[3]):
                raise RuntimeError(f"Invalid attn_bias shape {shapes[3]}")
            out_shape = tuple(self.context.get_tensor_shape("v_pred"))
            self._out_buf = torch.empty(out_shape, device=self.device, dtype=torch.float32)
            self._last_shapes = shapes

        assert self._out_buf is not None
        self.context.set_tensor_address("x", x_c.data_ptr())
        self.context.set_tensor_address("t", t_c.data_ptr())
        self.context.set_tensor_address("context", ctx_c.data_ptr())
        self.context.set_tensor_address("attn_bias", bias_c.data_ptr())
        self.context.set_tensor_address("v_pred", self._out_buf.data_ptr())

        if not self.context.execute_async_v3(stream_ptr):
            raise RuntimeError("TensorRT execute_async_v3 failed!")

        return self._out_buf


class InferenceEngine:
    """
    Holds the loaded TensorRT UNet, CPU TagEncoder, latent stats, and TAEF1 decoder.
    Uses CUDA event pipelining + async CPU image encoding across all 5 aspect-ratio buckets.
    """

    def __init__(
        self,
        engine_path: str,
        tag_encoder_path: str,
        vocab_path: str,
        stats_path: str,
        split_cfg: bool = False,
        preview_jpeg_quality: int = 76,
        save_dir: Optional[str] = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for TensorRT inference.")

        self.device = torch.device("cuda")
        self.split_cfg_default = split_cfg
        self.preview_jpeg_quality = preview_jpeg_quality
        self.save_dir = Path(save_dir) if save_dir else None
        self.engine_path = engine_path
        self._force_1by1_vae = False

        # Dedicated CPU pools so Pillow encoding never stalls the GPU thread
        self._preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-enc")
        self._png_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="png-enc")

        print(f"[engine] Loading vocab: {vocab_path}")
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab: Dict[str, int] = json.load(f)

        print(f"[engine] Loading TagEncoder (CPU FP32): {tag_encoder_path}")
        blob = torch.load(tag_encoder_path, map_location="cpu", weights_only=False)
        cfg = ModelConfig()
        self.tag_encoder = TagEncoder(
            vocab_size=blob["vocab_size"],
            dim=cfg.tag_dim,
            layers=cfg.tag_tf_layers,
            heads=cfg.tag_tf_heads,
            dropout=0.0,
        )
        self.tag_encoder.load_state_dict(blob["state_dict"], strict=True)
        self.tag_encoder.eval()

        print(f"[engine] Loading latent stats: {stats_path}")
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
        self.latent_mean = stats["mean"].to(self.device, dtype=torch.float32).view(1, -1, 1, 1)
        self.latent_std = stats["std"].to(self.device, dtype=torch.float32).view(1, -1, 1, 1)

        print(f"[engine] Deserializing TensorRT engine: {engine_path}")
        self.trt_unet = TRTUNetRunner(engine_path, device=self.device)
        supported_desc = ", ".join(
            f"{BUCKET_TO_AR[b]}({BUCKET_DIMS[b][0]}x{BUCKET_DIMS[b][1]})"
            for b in self.trt_unet.supported_buckets
        )
        print(
            f"[engine] Engine profiles={len(self.trt_unet._profiles)} | "
            f"max_batch={self.trt_unet.max_unet_batch} | buckets=[{supported_desc}]"
        )

        print("[engine] Loading TAEF1 decoder (madebyollin/taef1, FP16)...")
        self.vae = (
            AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.float16)
            .to(self.device)
            .eval()
        )

        self._warmup()

    @torch.no_grad()
    def _warmup(self) -> None:
        # Warm up every supported bucket (ending on default 3:4 if present) so TRT & TAEF1
        # caches are verified and primed before the first user request arrives.
        buckets = [b for b in self.trt_unet.supported_buckets if b != DEFAULT_BUCKET_ID]
        if DEFAULT_BUCKET_ID in self.trt_unet.supported_buckets:
            buckets.append(DEFAULT_BUCKET_ID)

        print(f"[engine] Warming up {len(buckets)} bucket(s)...")
        try:
            for b_id in buckets:
                b_max = self.trt_unet.get_max_batch_for_bucket(b_id)
                warm_n = min(4, b_max)
                dummy_req = GenerateStreamRequest(
                    prompt="1girl, solo",
                    negative_prompt="",
                    bucket_id=b_id,
                    num_images=warm_n,
                    steps=1,
                    cfg_scale=5.0,
                    time_shift=TIME_SHIFT,
                    seed=0,
                    live_preview=False,
                    preview_every=0,
                )
                self.run_streaming(
                    req=dummy_req,
                    emit=lambda _ev, _data: None,
                    cancel_event=threading.Event(),
                    save_override=False,
                )
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print("[engine] Warmup complete.")
        except Exception as exc:
            print(f"[engine] Warmup skipped: {exc}")

    @torch.no_grad()
    def _decode_latents_uint8_cpu(
        self,
        latents_norm: torch.Tensor,
        half_res: bool = False,
    ) -> torch.Tensor:
        """
        Decodes latents of any bucket shape (B, 16, lat_h, lat_w) to a (B, H, W, 3) uint8 CPU tensor.
        Uses fast batched TAEF1 decode first and falls back to 1-by-1 if VRAM is tight.
        `half_res=True` downscales on GPU by 0.5x for fast live previews.
        """
        z_all = latents_norm * self.latent_std + self.latent_mean
        z_all = (z_all - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR).to(self.vae.dtype)

        if not self._force_1by1_vae:
            try:
                decoded = self.vae.decode(z_all).sample
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._force_1by1_vae = True
                print("[engine] Switched TAEF1 decoder to 1-by-1 mode for low-VRAM safety.")
                decoded = torch.cat(
                    [self.vae.decode(z_all[i : i + 1]).sample for i in range(z_all.shape[0])],
                    dim=0,
                )
        else:
            decoded = torch.cat(
                [self.vae.decode(z_all[i : i + 1]).sample for i in range(z_all.shape[0])],
                dim=0,
            )

        if half_res:
            decoded = F.interpolate(decoded, scale_factor=0.5, mode="bilinear", align_corners=False)

        # Convert to uint8 on GPU -> 4x smaller PCIe transfer than FP32
        imgs_u8 = (
            (decoded.float() * 0.5 + 0.5)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        return imgs_u8.cpu()

    def _archive_to_disk(
        self,
        imgs_u8_np,
        req: GenerateStreamRequest,
        seeds: List[int],
        elapsed_ms: int,
        bucket_id: int,
        aspect_ratio: str,
        width: int,
        height: int,
    ) -> None:
        if not self.save_dir:
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ar_slug = aspect_ratio.replace(":", "x")
        slug = "".join(c if c.isalnum() or c in "_-" else "_" for c in req.prompt[:36]).strip("_") or "prompt"
        base = f"{ts}_{ar_slug}_s{seeds[0]}_{slug}"

        saved_files: List[str] = []
        for idx in range(imgs_u8_np.shape[0]):
            p = self.save_dir / f"{base}_{idx}_s{seeds[idx]}.png"
            Image.fromarray(imgs_u8_np[idx], mode="RGB").save(p, format="PNG", compress_level=1)
            saved_files.append(str(p))

        kept, dropped, truncated = parse_tags_report(req.prompt, self.vocab)
        meta = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "bucket_id": bucket_id,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "seeds": seeds,
            "steps": req.steps,
            "cfg_scale": req.cfg_scale,
            "time_shift": req.time_shift,
            "elapsed_ms": elapsed_ms,
            "prompt_tags_kept": kept,
            "prompt_tags_dropped": dropped,
            "prompt_tags_truncated": truncated,
            "files": saved_files,
            "timestamp": datetime.now().isoformat(),
        }
        (self.save_dir / f"{base}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @torch.no_grad()
    def run_streaming(
        self,
        req: GenerateStreamRequest,
        emit: Callable[[str, Dict[str, Any]], None],
        cancel_event: threading.Event,
        save_override: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        B = req.num_images
        seeds = [int(req.seed) + i for i in range(B)]
        job_id = uuid.uuid4().hex[:10]

        bucket_id = DEFAULT_BUCKET_ID if req.bucket_id is None else int(req.bucket_id)
        aspect_ratio = BUCKET_TO_AR[bucket_id]
        width, height = BUCKET_DIMS[bucket_id]
        lat_h, lat_w = BUCKET_LATENT_HW[bucket_id]

        if bucket_id not in self.trt_unet.supported_buckets:
            supported_ars = [BUCKET_TO_AR[b] for b in self.trt_unet.supported_buckets]
            raise ValueError(
                f"Aspect ratio '{aspect_ratio}' ({width}x{height}, latent {lat_h}x{lat_w}) is not "
                f"supported by the loaded TensorRT engine. Supported ratios: {supported_ars}. "
                f"Rebuild the engine with multi-bucket dynamic shapes."
            )

        bucket_max_batch = self.trt_unet.get_max_batch_for_bucket(bucket_id)
        use_cfg = req.cfg_scale > 1.0
        split_cfg = self.split_cfg_default

        if use_cfg and not split_cfg and (2 * B > bucket_max_batch):
            if B <= bucket_max_batch:
                split_cfg = True
            else:
                raise ValueError(
                    f"Engine max_unet_batch={bucket_max_batch} for {aspect_ratio} cannot run {B} images."
                )

        req_batch = B if (not use_cfg or split_cfg) else (2 * B)
        if req_batch > bucket_max_batch:
            raise ValueError(
                f"Requested UNet batch={req_batch} exceeds engine max_batch={bucket_max_batch} "
                f"for {aspect_ratio}."
            )

        emit(
            "start",
            {
                "job_id": job_id,
                "seeds": seeds,
                "total_steps": req.steps,
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio,
                "bucket_id": bucket_id,
            },
        )

        # ── Phase 1: CPU Tag Encoding ────────────────────────────────────────
        if cancel_event.is_set():
            raise GenerationCancelled()

        kept, dropped, _ = parse_tags_report(req.prompt, self.vocab)
        emit(
            "status",
            {
                "phase": "encoding",
                "message": f"Encoding {len(kept)} tags..."
                + (f" ({len(dropped)} unknown skipped)" if dropped else ""),
            },
        )

        prompts = [req.prompt] * B
        neg_prompts = [req.negative_prompt] * B if req.negative_prompt.strip() else None
        ctx_cpu, _, bias_cpu = encode_prompts_cpu(
            self.tag_encoder,
            self.vocab,
            prompts,
            guidance_scale=req.cfg_scale,
            negative_prompts=neg_prompts,
        )

        if cancel_event.is_set():
            raise GenerationCancelled()

        # ── Phase 2: Pipelined TensorRT Flow-Matching Denoising ──────────────
        emit("status", {"phase": "denoising", "message": "Denoising latents..."})

        # Precompute entire schedule on CPU -> zero .item() GPU syncs inside loop
        u_lin = [i / req.steps for i in range(req.steps + 1)]
        if req.time_shift != 1.0:
            u_cpu = [v / (req.time_shift - (req.time_shift - 1.0) * v) for v in u_lin]
        else:
            u_cpu = u_lin
        ts_cpu = [float(int(v * NUM_TRAIN_TIMESTEPS)) for v in u_cpu]
        dt_cpu = [u_cpu[i + 1] - u_cpu[i] for i in range(req.steps)]

        denoise_t0 = time.perf_counter()
        preview_gpu_time = 0.0
        preview_count = 0
        pending_preview_future: Optional[Future[None]] = None

        # 1-step-ahead CUDA event keeps GPU 100% busy while reporting honest step progress
        prev_step_info: Optional[Tuple[int, float, torch.cuda.Event]] = None

        def emit_completed_step(step_num: int, u_next: float) -> None:
            now = time.perf_counter()
            elapsed_ms = int((now - t_start) * 1000)
            denoise_elapsed_ms = (now - denoise_t0) * 1000.0
            ms_per_step = denoise_elapsed_ms / step_num
            eta_ms = max(0, int((req.steps - step_num) * ms_per_step))
            emit(
                "progress",
                {
                    "step": step_num,
                    "total_steps": req.steps,
                    "t": round(u_next, 3),
                    "elapsed_ms": elapsed_ms,
                    "eta_ms": eta_ms,
                },
            )

        with torch.cuda.stream(self.trt_unet.stream):
            ctx_g = ctx_cpu.to(self.device, non_blocking=True)
            bias_g = bias_cpu.to(self.device, non_blocking=True)

            noises = []
            for s in seeds:
                gen = torch.Generator(device=self.device).manual_seed(int(s))
                noises.append(
                    torch.randn(
                        (1, LATENT_CHANNELS, lat_h, lat_w),
                        generator=gen,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
            x = torch.cat(noises, dim=0)

            t_buf = torch.empty((req_batch,), device=self.device, dtype=torch.float32)
            if use_cfg and split_cfg:
                ctx_uncond, ctx_cond = ctx_g.chunk(2, dim=0)
                bias_uncond, bias_cond = bias_g.chunk(2, dim=0)

            for step_idx in range(req.steps):
                if cancel_event.is_set():
                    raise GenerationCancelled()

                step_num = step_idx + 1
                u_cur = u_cpu[step_idx]
                u_next = u_cpu[step_idx + 1]
                dt_f = dt_cpu[step_idx]
                t_buf.fill_(ts_cpu[step_idx])

                # Enqueue current TensorRT step on CUDA stream FIRST
                if use_cfg and not split_cfg:
                    x_in = torch.cat([x, x], dim=0)
                    v = self.trt_unet(x_in, t_buf, ctx_g, bias_g)
                    v_uncond, v_cond = v.chunk(2, dim=0)
                    v_guided = v_uncond + req.cfg_scale * (v_cond - v_uncond)
                elif use_cfg and split_cfg:
                    v_uncond = self.trt_unet(x, t_buf, ctx_uncond, bias_uncond).clone()
                    v_cond = self.trt_unet(x, t_buf, ctx_cond, bias_cond)
                    v_guided = v_uncond + req.cfg_scale * (v_cond - v_uncond)
                else:
                    v_guided = self.trt_unet(x, t_buf, ctx_g, bias_g)

                should_preview = (
                    req.live_preview
                    and req.preview_every > 0
                    and (step_num == 1 or step_num % req.preview_every == 0)
                    and step_num < req.steps
                )

                x1_hat = (x + v_guided * (1.0 - u_cur)) if should_preview else None
                x.add_(v_guided, alpha=dt_f)

                cur_event = torch.cuda.Event()
                cur_event.record(self.trt_unet.stream)

                # While GPU is already executing `step_num`, wait for `step_num - 1` and emit progress
                if prev_step_info is not None:
                    p_step, p_u_next, p_event = prev_step_info
                    p_event.synchronize()
                    emit_completed_step(p_step, p_u_next)
                prev_step_info = (step_num, u_next, cur_event)

                # Async live preview: fast GPU half-res uint8 decode -> offload JPEG to CPU thread
                if should_preview and x1_hat is not None:
                    # Skip if previous CPU JPEG job is still running (never let previews bottleneck GPU)
                    if pending_preview_future is None or pending_preview_future.done():
                        t_pv = time.perf_counter()
                        pv_u8_cpu = self._decode_latents_uint8_cpu(x1_hat, half_res=True)
                        preview_gpu_time += time.perf_counter() - t_pv
                        preview_count += 1

                        pv_np = pv_u8_cpu.numpy()
                        s_cap, u_cap = step_num, u_next

                        def _encode_and_emit_preview(arr=pv_np, s_num=s_cap, u_val=u_cap) -> None:
                            if cancel_event.is_set():
                                return
                            jpegs = [
                                uint8_hwc_to_b64(arr[i], fmt="JPEG", jpeg_quality=self.preview_jpeg_quality)
                                for i in range(arr.shape[0])
                            ]
                            emit(
                                "preview",
                                {
                                    "step": s_num,
                                    "total_steps": req.steps,
                                    "t": round(u_val, 3),
                                    "format": "jpeg",
                                    "images": jpegs,
                                },
                            )

                        pending_preview_future = self._preview_pool.submit(_encode_and_emit_preview)

            # Flush final step's progress event
            if prev_step_info is not None:
                p_step, p_u_next, p_event = prev_step_info
                p_event.synchronize()
                emit_completed_step(p_step, p_u_next)

            t_unet_total = time.perf_counter() - denoise_t0

            # ── Phase 3: Final Full-Resolution TAEF1 Decode ──────────────────
            if cancel_event.is_set():
                raise GenerationCancelled()

            emit("status", {"phase": "decoding", "message": "Final VAE decode..."})
            t_vae0 = time.perf_counter()
            final_u8_cpu = self._decode_latents_uint8_cpu(x, half_res=False)
            self.trt_unet.stream.synchronize()
            t_vae = time.perf_counter() - t_vae0

        # Ensure any in-flight preview finishes BEFORE emitting `complete`
        if pending_preview_future is not None:
            pending_preview_future.result()

        # Encode all 4 final PNGs in parallel across 4 CPU threads
        t_png0 = time.perf_counter()
        final_np = final_u8_cpu.numpy()
        png_futures = [
            self._png_pool.submit(uint8_hwc_to_b64, final_np[i], "PNG")
            for i in range(final_np.shape[0])
        ]
        final_b64 = [f.result() for f in png_futures]
        t_png = time.perf_counter() - t_png0

        total_elapsed_ms = int((time.perf_counter() - t_start) * 1000)

        should_save = self.save_dir is not None if save_override is None else save_override
        if should_save:
            try:
                self._archive_to_disk(
                    final_np, req, seeds, total_elapsed_ms, bucket_id, aspect_ratio, width, height
                )
            except Exception as exc:
                print(f"[engine] Warning: failed to archive outputs to disk: {exc}")

        pure_unet_s = max(0.0, t_unet_total - preview_gpu_time)
        print(
            f"[timing] {aspect_ratio} ({width}x{height}) | total={total_elapsed_ms / 1000:.2f}s | "
            f"unet={pure_unet_s:.2f}s ({1000 * pure_unet_s / max(1, req.steps):.1f} ms/step) | "
            f"previews={preview_count} ({preview_gpu_time:.2f}s) | "
            f"final_vae={t_vae:.2f}s | png_b64={t_png:.2f}s"
        )

        complete_payload: Dict[str, Any] = {
            "elapsed_ms": total_elapsed_ms,
            "seeds": seeds,
            "format": "png",
            "images": final_b64,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "bucket_id": bucket_id,
        }
        emit("complete", complete_payload)
        return complete_payload

    def get_health(self, is_busy: bool) -> Dict[str, Any]:
        props = torch.cuda.get_device_properties(self.device)
        supported_buckets = []
        for b_id in self.trt_unet.supported_buckets:
            w, h = BUCKET_DIMS[b_id]
            lh, lw = BUCKET_LATENT_HW[b_id]
            supported_buckets.append(
                {
                    "bucket_id": b_id,
                    "aspect_ratio": BUCKET_TO_AR[b_id],
                    "width": w,
                    "height": h,
                    "latent_h": lh,
                    "latent_w": lw,
                    "max_batch": self.trt_unet.get_max_batch_for_bucket(b_id),
                }
            )
        return {
            "status": "busy" if is_busy else "ready",
            "gpu_name": props.name,
            "vram_allocated_mb": round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1),
            "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
            "max_unet_batch": self.trt_unet.max_unet_batch,
            "split_cfg_default": self.split_cfg_default,
            "vocab_size": len(self.vocab),
            "native_width": NATIVE_WIDTH,
            "native_height": NATIVE_HEIGHT,
            "default_time_shift": TIME_SHIFT,
            "supported_buckets": supported_buckets,
        }

    def recover_oom(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
