"""
trt_infer.py — TensorRT 11.5 inference runner (1..4 imgs per batch).

Fixes in this version:
  • Ctrl+Backspace (^W) no longer pollutes prompts — readline + ECHOCTL off + string-level fallback
  • Dropped tags (not in vocab) reported for prompt and negative
  • Rich JSON sidecar: model / hardware / timing / kept+dropped tags
  • tqdm progress bar during denoising (interactive mode only)

  One-shot batch (unchanged):
    python trt_infer.py --engine trt_artifacts/unet_mixed_fp16_b8.engine \
      --tag_encoder trt_artifacts/tag_encoder_ema.pt --vocab tag_vocab.json --stats latent_stats.pt \
      --prompt "1girl, solo, smile, long hair, black hair, blue eyes, outdoors, sky" \
      --num_images 4 --seed 42 --out out.png

  Interactive loop (new):
    python trt_infer.py --engine trt_artifacts/unet_mixed_fp16_b8.engine \
      --tag_encoder trt_artifacts/tag_encoder_ema.pt --vocab tag_vocab.json --stats latent_stats.pt \
      --interactive --out_dir ./inference_outputs
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import tensorrt as trt
import torch
from diffusers import AutoencoderTiny
from torchvision.utils import save_image
from tqdm.auto import tqdm

from model_export_def import (
    AR_TO_BUCKET,
    BUCKET_DIMS,
    BUCKET_LATENT_HW,
    BUCKET_TO_AR,
    FLUX_SCALING_FACTOR,
    FLUX_SHIFT_FACTOR,
    LATENT_CHANNELS,
    LATENT_H,
    LATENT_W,
    NUM_TRAIN_TIMESTEPS,
    TIME_SHIFT,
    ModelConfig,
    TagEncoder,
    encode_prompts_cpu,
)


def resolve_bucket(spec: str):
    """Resolve '9:16'/'3:4'/'1:1'/'4:3'/'16:9' or '0'..'4' -> (bucket_id, ar_str, (lh, lw))."""
    s = str(spec).strip().lower()
    if s in AR_TO_BUCKET:
        b = AR_TO_BUCKET[s]
    elif s.isdigit() and int(s) in BUCKET_LATENT_HW:
        b = int(s)
    else:
        raise ValueError(f"Unknown aspect ratio/bucket '{spec}'. Valid: {list(AR_TO_BUCKET.keys())} or 0..4")
    return b, BUCKET_TO_AR[b], BUCKET_LATENT_HW[b]


# ═══════════════════════════════════════════════════════════════════════════
# Terminal hygiene
# ═══════════════════════════════════════════════════════════════════════════
def _setup_terminal():
    try:
        import readline
        readline.parse_and_bind("set editing-mode emacs")
        for seq in (
            r'"\C-w": unix-word-rubout',
            r'"\C-h": backward-delete-char',
            r'"\e\x7f": backward-kill-word',
            r'"\e[3;5~": backward-kill-word',
        ):
            try:
                readline.parse_and_bind(seq)
            except Exception:
                pass
    except ImportError:
        pass

    try:
        import termios
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        new[3] &= ~getattr(termios, "ECHOCTL", 0o1000)
        termios.tcsetattr(fd, termios.TCSANOW, new)

        def _restore():
            try:
                termios.tcsetattr(fd, termios.TCSANOW, old)
            except Exception:
                pass
        atexit.register(_restore)
    except Exception:
        pass


def _clean_input(line: str) -> str:
    if not any(c in line for c in "\x17\x08\x7f"):
        return "".join(c for c in line if c.isprintable() or c.isspace())
    result: List[str] = []
    for c in line:
        if c == "\x17":
            while result and result[-1].isspace():
                result.pop()
            while result and not result[-1].isspace():
                result.pop()
        elif c in ("\x08", "\x7f"):
            if result:
                result.pop()
        elif c.isprintable() or c.isspace():
            result.append(c)
    return "".join(result)


# ═══════════════════════════════════════════════════════════════════════════
# Environment / hardware info
# ═══════════════════════════════════════════════════════════════════════════
def collect_environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform":        platform.platform(),
        "torch_version":   torch.__version__,
        "cuda_version":    torch.version.cuda,
        "cudnn_version":   str(torch.backends.cudnn.version())
                           if torch.backends.cudnn.is_available() else None,
        "tensorrt_version": trt.__version__,
        "device":          "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name":                  props.name,
            "gpu_total_vram_mb":         round(props.total_memory / (1024 * 1024), 1),
            "gpu_multi_processor_count": props.multi_processor_count,
            "gpu_compute_capability":    f"{props.major}.{props.minor}",
        })
    return info


def vram_stats() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "peak_vram_mb":    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "reserved_vram_mb": round(torch.cuda.memory_reserved()     / (1024 * 1024), 1),
        "current_vram_mb": round(torch.cuda.memory_allocated()     / (1024 * 1024), 1),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Tag parsing — mirrors the (private) parsing in `encode_prompts_cpu`
# ═══════════════════════════════════════════════════════════════════════════
def _parse_tags_for_report(text: str, vocab: dict):
    """Best-effort replica of the parsing done by encode_prompts_cpu, used
    purely for reporting which tags got dropped. Does not affect encoding."""
    if not text or not text.strip():
        return [], []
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
    return kept, dropped


# ═══════════════════════════════════════════════════════════════════════════
# TRT runner (untouched)
# ═══════════════════════════════════════════════════════════════════════════
class TRTUNetRunner:
    """Zero-copy TensorRT 11.5 runner using PyTorch CUDA tensors + execute_async_v3."""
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

        self.io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        for req in ("x", "t", "context", "attn_bias", "v_pred"):
            assert req in self.io_names, f"Missing tensor '{req}' in engine IO: {self.io_names}"

        self.num_profiles = self.engine.num_optimization_profiles
        self.hw_to_profile: Dict[Any, int] = {}
        self.profile_max_batch: Dict[int, int] = {}
        for p in range(self.num_profiles):
            min_s, _, max_s = self.engine.get_tensor_profile_shape("x", p)
            if int(min_s[2]) == int(max_s[2]) and int(min_s[3]) == int(max_s[3]):
                self.hw_to_profile[(int(max_s[2]), int(max_s[3]))] = p
            else:
                self.hw_to_profile[("dynamic", p)] = p
            self.profile_max_batch[p] = int(max_s[0])
        self.max_unet_batch = min(self.profile_max_batch.values())
        self._active_profile = 0

        self._out_buf: Optional[torch.Tensor] = None
        self._last_shapes = None

    @torch.no_grad()
    def __call__(self, x, t, context, attn_bias):
        x_c    = x.to(device=self.device, dtype=torch.float32).contiguous()
        t_c    = t.to(device=self.device, dtype=torch.float32).contiguous()
        ctx_c  = context.to(device=self.device, dtype=torch.float32).contiguous()
        bias_c = attn_bias.to(device=self.device, dtype=torch.float32).contiguous()

        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream

        lh, lw = int(x_c.shape[2]), int(x_c.shape[3])
        if (lh, lw) in self.hw_to_profile:
            target_profile = self.hw_to_profile[(lh, lw)]
        elif ("dynamic", 0) in self.hw_to_profile:
            target_profile = 0
        else:
            avail = sorted(k for k in self.hw_to_profile if isinstance(k[0], int))
            raise ValueError(f"Unsupported latent (H, W)=({lh}, {lw}); engine supports {avail}")

        if target_profile != self._active_profile:
            assert self.context.set_optimization_profile_async(target_profile, stream_ptr), (
                f"Failed switching TensorRT optimization profile to {target_profile} for ({lh}, {lw})"
            )
            self._active_profile = target_profile
            self._last_shapes = None

        shapes = (tuple(x_c.shape), tuple(t_c.shape), tuple(ctx_c.shape), tuple(bias_c.shape))
        if shapes != self._last_shapes:
            max_b = self.profile_max_batch[self._active_profile]
            assert self.context.set_input_shape("x", shapes[0]),         f"Invalid x shape {shapes[0]} (max batch={max_b})"
            assert self.context.set_input_shape("t", shapes[1]),         f"Invalid t shape {shapes[1]}"
            assert self.context.set_input_shape("context", shapes[2]),   f"Invalid context shape {shapes[2]}"
            assert self.context.set_input_shape("attn_bias", shapes[3]), f"Invalid attn_bias shape {shapes[3]}"
            out_shape = tuple(self.context.get_tensor_shape("v_pred"))
            self._out_buf = None
            self._out_buf = torch.empty(out_shape, device=self.device, dtype=torch.float32)
            self._last_shapes = shapes

        self.context.set_tensor_address("x",         x_c.data_ptr())
        self.context.set_tensor_address("t",         t_c.data_ptr())
        self.context.set_tensor_address("context",   ctx_c.data_ptr())
        self.context.set_tensor_address("attn_bias", bias_c.data_ptr())
        self.context.set_tensor_address("v_pred",    self._out_buf.data_ptr())

        if not self.context.execute_async_v3(stream_ptr):
            raise RuntimeError("TensorRT execute_async_v3 failed!")

        return self._out_buf


@torch.no_grad()
def sample_flow_matching_trt(
    trt_unet: TRTUNetRunner,
    tag_encoder: TagEncoder,
    vocab: dict,
    prompts: List[str],
    negative_prompts: Optional[List[str]] = None,
    num_steps: int = 50,
    guidance_scale: float = 5.0,
    seed: int = 42,
    seeds: Optional[List[int]] = None,
    time_shift: float = TIME_SHIFT,
    latent_hw: tuple = (LATENT_H, LATENT_W),
    split_cfg: bool = False,
    device: torch.device = torch.device("cuda"),
    progress: bool = False,   # NEW
) -> torch.Tensor:
    B = len(prompts)
    if seeds is None:
        seeds = [seed + i for i in range(B)]
    assert len(seeds) == B, f"Got {len(seeds)} seeds for {B} prompts!"

    use_cfg = guidance_scale > 1.0
    req_batch = B if (not use_cfg or split_cfg) else (2 * B)
    if req_batch > trt_unet.max_unet_batch:
        raise ValueError(
            f"Requested UNet batch={req_batch} ({B} images, cfg={guidance_scale}, split_cfg={split_cfg}), "
            f"but engine max_batch={trt_unet.max_unet_batch}. "
            f"Either rebuild engine with maxShapes batch={req_batch} or pass --split_cfg."
        )

    ctx_cpu, _, bias_cpu = encode_prompts_cpu(
        tag_encoder, vocab, prompts, guidance_scale, negative_prompts=negative_prompts
    )

    caller_stream = torch.cuda.current_stream(device)
    with torch.cuda.stream(trt_unet.stream):
        trt_unet.stream.wait_stream(caller_stream)

        ctx_g  = ctx_cpu.to(device, non_blocking=True)
        bias_g = bias_cpu.to(device, non_blocking=True)

        noises = []
        for s in seeds:
            gen = torch.Generator(device=device).manual_seed(int(s))
            noises.append(
                torch.randn((1, LATENT_CHANNELS, latent_hw[0], latent_hw[1]), generator=gen, device=device, dtype=torch.float32)
            )
        x = torch.cat(noises, dim=0)

        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
        if time_shift != 1.0:
            u = u / (time_shift - (time_shift - 1.0) * u)
        ts_float = u * NUM_TRAIN_TIMESTEPS

        t_buf = torch.empty((req_batch,), device=device, dtype=torch.float32)
        if use_cfg and split_cfg:
            ctx_uncond, ctx_cond   = ctx_g.chunk(2, dim=0)
            bias_uncond, bias_cond = bias_g.chunk(2, dim=0)

        step_iter = range(num_steps)
        if progress:
            step_iter = tqdm(step_iter, desc="denoise", total=num_steps,
                             dynamic_ncols=True, leave=False, unit="step")

        for step_idx in step_iter:
            t_int = float(int(ts_float[step_idx].item()))
            dt = u[step_idx + 1] - u[step_idx]
            t_buf.fill_(t_int)

            if use_cfg and not split_cfg:
                x_in = torch.cat([x, x], dim=0)
                v = trt_unet(x_in, t_buf, ctx_g, bias_g)
                v_uncond, v_cond = v.chunk(2, dim=0)
                v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
            elif use_cfg and split_cfg:
                v_uncond = trt_unet(x, t_buf, ctx_uncond, bias_uncond).clone()
                v_cond   = trt_unet(x, t_buf, ctx_cond, bias_cond)
                v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v_guided = trt_unet(x, t_buf, ctx_g, bias_g)

            x = x + v_guided * dt

    caller_stream.wait_stream(trt_unet.stream)
    x.record_stream(caller_stream)
    return x


@torch.no_grad()
def decode_latents_taef1(latents_norm: torch.Tensor, vae: AutoencoderTiny, stats: dict) -> torch.Tensor:
    """Decodes latents 1-by-1 so a 4-image batch never spikes VRAM on a 4 GB GPU."""
    mean = stats["mean"].to(latents_norm.device, dtype=torch.float32).view(1, -1, 1, 1)
    std  = stats["std"].to(latents_norm.device, dtype=torch.float32).view(1, -1, 1, 1)
    z_all = latents_norm * std + mean
    z_all = z_all - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR

    imgs = []
    for i in range(z_all.shape[0]):
        img = vae.decode(z_all[i : i + 1].to(vae.dtype)).sample.float()
        imgs.append((img / 2.0 + 0.5).clamp(0.0, 1.0).cpu())
    return torch.cat(imgs, dim=0)


def load_standalone_tag_encoder(tag_ckpt_path: str, vocab_path: str):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    blob = torch.load(tag_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig()
    enc = TagEncoder(
        vocab_size=blob["vocab_size"],
        dim=cfg.tag_dim,
        layers=cfg.tag_tf_layers,
        heads=cfg.tag_tf_heads,
        dropout=0.0,
    )
    enc.load_state_dict(blob["state_dict"], strict=True)
    enc.eval()
    return enc, vocab


# ═══════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════
def load_models(args, device: torch.device):
    tag_encoder, vocab = load_standalone_tag_encoder(args.tag_encoder, args.vocab)
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    trt_unet = TRTUNetRunner(args.engine, device=device)
    vae = AutoencoderTiny.from_pretrained(
        "madebyollin/taef1", torch_dtype=torch.float16
    ).to(device).eval()
    return tag_encoder, vocab, stats, trt_unet, vae


def run_batch(trt_unet, tag_encoder, vocab, vae, stats,
              prompts, negative_prompts, seeds,
              num_steps, cfg_scale, split_cfg, device,
              latent_hw=(LATENT_H, LATENT_W),
              time_shift=TIME_SHIFT,
              progress: bool = False):
    """Returns (imgs, timing_dict)."""
    t0 = time.perf_counter()
    latents = sample_flow_matching_trt(
        trt_unet, tag_encoder, vocab, prompts,
        negative_prompts=negative_prompts,
        num_steps=num_steps, guidance_scale=cfg_scale, seeds=seeds,
        time_shift=time_shift, latent_hw=latent_hw,
        split_cfg=split_cfg, device=device, progress=progress,
    )
    torch.cuda.synchronize()
    t_unet = time.perf_counter() - t0

    t0 = time.perf_counter()
    imgs = decode_latents_taef1(latents, vae, stats)
    torch.cuda.synchronize()
    t_vae = time.perf_counter() - t0

    timing = {
        "unet_s":      round(t_unet, 3),
        "vae_s":       round(t_vae, 3),
        "total_s":     round(t_unet + t_vae, 3),
        "ms_per_step": round(1000 * t_unet / max(1, num_steps), 1),
    }
    return imgs, timing


def _slugify(text: str, max_len: int = 40) -> str:
    s = "".join(c if c.isalnum() or c in "_-" else "_" for c in text[:max_len])
    return s.strip("_") or "prompt"


def save_with_metadata(imgs, prompts, seeds, meta_base, out_dir):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if len(prompts) == 1:
        base = f"{ts}_s{seeds[0]}_{_slugify(prompts[0])}"
    elif all(p == prompts[0] for p in prompts):
        base = f"{ts}_{_slugify(prompts[0])}_x{len(prompts)}"
    else:
        base = f"{ts}_multi_{len(prompts)}"

    saved_files = []
    for i, img in enumerate(imgs):
        stem_i = f"{base}_{i}_s{seeds[i]}_{_slugify(prompts[i], 30)}"
        p = out / f"{stem_i}.png"
        save_image(img, p)
        saved_files.append(str(p))

    nrow = max(1, int(math.ceil(math.sqrt(len(prompts)))))
    grid_p = out / f"{base}_grid.png"
    save_image(imgs, grid_p, nrow=nrow)
    saved_files.append(str(grid_p))

    meta = {**meta_base, "prompts": prompts, "seeds": seeds,
            "output_files": saved_files,
            "timestamp": datetime.now().isoformat()}
    (out / f"{base}.json").write_text(json.dumps(meta, indent=2))
    return base, out


def interactive_loop(trt_unet, tag_encoder, vocab, vae, stats, args, device,
                     model_info, env_info):
    """Interactive prompt → generate → save loop with live parameter changes."""
    b_init, ar_init, hw_init = resolve_bucket(args.ar)
    st: Dict[str, Any] = dict(
        num_steps=args.steps,
        cfg_scale=args.cfg,
        seed=args.seed,
        n_images=args.num_images,
        negative=args.neg or "",
        split_cfg=args.split_cfg,
        save_dir=args.out_dir,
        bucket=b_init,
        ar=ar_init,
        latent_hw=hw_init,
        time_shift=args.time_shift,
    )

    # Warmup at the configured batch & aspect ratio
    use_cfg = st["cfg_scale"] > 1.0
    warm_req = st["n_images"] if (not use_cfg or st["split_cfg"]) else 2 * st["n_images"]
    if warm_req <= trt_unet.max_unet_batch:
        print("Warming up...")
        try:
            _ = run_batch(
                trt_unet, tag_encoder, vocab, vae, stats,
                prompts=["1girl"] * st["n_images"],
                negative_prompts=[st["negative"]] if st["negative"].strip() else None,
                seeds=list(range(st["n_images"])),
                num_steps=2, cfg_scale=st["cfg_scale"],
                split_cfg=st["split_cfg"], device=device,
                latent_hw=st["latent_hw"], time_shift=st["time_shift"],
                progress=False,
            )
            torch.cuda.synchronize()
            print("  ✓ warm")
        except Exception as e:
            print(f"  ⚠ warmup skipped ({e})")
    else:
        print(f"  ⚠ warmup skipped (initial n={st['n_images']} would exceed "
              f"engine max_batch={trt_unet.max_unet_batch}; adjust with n= or split_cfg=1)")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    def show_help():
        print("""
Commands:
  <tags>                Generate N images of this prompt
  ar=3:4       b=1      Set aspect ratio (9:16|3:4|1:1|4:3|16:9 or 0..4)
  shift=1.5             Set flow-matching time shift (1.5 FT / 2.0 pretrain)
  cfg=4.5      g=4.5    Set CFG scale
  seed=42      s=42     Set base seed (-1 = random each call)
  steps=50     st=50    Set inference steps
  neg=<tags>            Set negative prompt (neg= clears → learned null)
  n=4                   Images per prompt
  split_cfg=1|0         Sequential cond/uncond (halves VRAM; slower)
  save_dir=<path>       Change output directory
  help                  Show this
  quit|exit|q|stop      Exit""")

    pw, ph = BUCKET_DIMS[st["bucket"]]
    print("\n" + "═" * 66)
    print(f" READY  ar={st['ar']} ({pw}x{ph})  shift={st['time_shift']}  cfg={st['cfg_scale']}  "
          f"steps={st['num_steps']}  seed={st['seed']}  n={st['n_images']}  split_cfg={st['split_cfg']}")
    print(f"        neg='{st['negative']}'   save_dir={st['save_dir']}")
    print(f"        engine max_batch = {trt_unet.max_unet_batch}  profiles = {trt_unet.num_profiles}")
    print("═" * 66)
    show_help()

    while True:
        try:
            raw = input("\n>>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye"); break

        line = _clean_input(raw).strip()
        if not line:
            continue
        low = line.lower()

        if low in ("quit", "exit", "q", "stop"):
            print("bye"); break
        if low == "help":
            show_help(); continue

        if "=" in line:
            key, _, val = line.partition("=")
            key, val = key.strip().lower(), val.strip()
            try:
                if key in ("cfg", "g"):
                    st["cfg_scale"] = float(val); print(f"  cfg_scale = {st['cfg_scale']}")
                elif key in ("seed", "s"):
                    st["seed"] = int(val);        print(f"  seed = {st['seed']}")
                elif key in ("steps", "st"):
                    st["num_steps"] = max(1, int(val)); print(f"  steps = {st['num_steps']}")
                elif key in ("n", "n_images"):
                    st["n_images"] = max(1, int(val));  print(f"  n_images = {st['n_images']}")
                elif key in ("neg", "negative", "negprompt"):
                    st["negative"] = val;         print(f"  negative = {st['negative']!r}")
                elif key in ("split_cfg", "split"):
                    st["split_cfg"] = (val.lower() not in ("0", "false", "no", "off"))
                    print(f"  split_cfg = {st['split_cfg']}")
                elif key in ("save_dir", "output", "out"):
                    st["save_dir"] = val;         print(f"  save_dir = {st['save_dir']}")
                elif key in ("ar", "aspect", "bucket", "b"):
                    b_id, ar_s, hw = resolve_bucket(val)
                    st["bucket"], st["ar"], st["latent_hw"] = b_id, ar_s, hw
                    pw, ph = BUCKET_DIMS[b_id]
                    print(f"  ar = {ar_s} (bucket {b_id}, {pw}x{ph}, latent {hw[0]}x{hw[1]})")
                elif key in ("shift", "time_shift"):
                    st["time_shift"] = float(val); print(f"  time_shift = {st['time_shift']}")
                else:
                    print(f"  ⚠ unknown command: {key}")
            except Exception as e:
                print(f"  ⚠ parse error: {e}")
            continue

        # ── Generate ──
        n = st["n_images"]
        use_cfg = st["cfg_scale"] > 1.0
        req = n if (not use_cfg or st["split_cfg"]) else 2 * n
        if req > trt_unet.max_unet_batch:
            suggested = trt_unet.max_unet_batch if st["split_cfg"] else trt_unet.max_unet_batch // 2
            print(f"  ⚠ would need UNet batch={req} but engine max={trt_unet.max_unet_batch}. "
                  f"Try: split_cfg=1 or n={suggested}")
            continue

        base_seed = st["seed"] if st["seed"] >= 0 else random.randint(0, 2**31 - 1)
        seeds = [base_seed + i for i in range(n)]

        # Report dropped tags up front (so the user sees them even before generation)
        pos_kept, pos_dropped = _parse_tags_for_report(line, vocab)
        if pos_dropped:
            shown = ", ".join(pos_dropped[:20]) + ("..." if len(pos_dropped) > 20 else "")
            print(f"    ⚠ prompt: dropped {len(pos_dropped)} tag(s) not in vocab: {shown}")
        neg_kept, neg_dropped = [], []
        if st["negative"].strip():
            neg_kept, neg_dropped = _parse_tags_for_report(st["negative"], vocab)
            if neg_dropped:
                shown = ", ".join(neg_dropped[:20]) + ("..." if len(neg_dropped) > 20 else "")
                print(f"    ⚠ negative: dropped {len(neg_dropped)} tag(s) not in vocab: {shown}")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        pw, ph = BUCKET_DIMS[st["bucket"]]
        print(f"  generating {n} imgs  [ar={st['ar']} ({pw}x{ph})  shift={st['time_shift']}  "
              f"cfg={st['cfg_scale']}  steps={st['num_steps']}  seed={base_seed}  split_cfg={st['split_cfg']}]")
        try:
            imgs, timing = run_batch(
                trt_unet, tag_encoder, vocab, vae, stats,
                prompts=[line] * n,
                negative_prompts=[st["negative"]] if st["negative"].strip() else None,
                seeds=seeds,
                num_steps=st["num_steps"],
                cfg_scale=st["cfg_scale"],
                split_cfg=st["split_cfg"],
                device=device,
                latent_hw=st["latent_hw"],
                time_shift=st["time_shift"],
                progress=True,
            )
            torch.cuda.synchronize()
        except KeyboardInterrupt:
            print("  generation interrupted"); continue
        except Exception as e:
            print(f"  ❌ generation failed: {e}"); continue

        meta_base = {
            "prompt":                line,
            "negative":              st["negative"],
            "base_seed":             base_seed,
            "cfg_scale":             st["cfg_scale"],
            "num_steps":             st["num_steps"],
            "n_images":              n,
            "split_cfg":             st["split_cfg"],
            "prompt_tags_kept":      pos_kept,
            "prompt_tags_dropped":   pos_dropped,
            "negative_tags_kept":    neg_kept,
            "negative_tags_dropped": neg_dropped,
            "aspect_ratio":          st["ar"],
            "bucket":                st["bucket"],
            "latent_shape":          [LATENT_CHANNELS, st["latent_hw"][0], st["latent_hw"][1]],
            "time_shift":            st["time_shift"],
            "model":                 model_info,
            "environment":           env_info,
            "timing":                timing,
            "vram":                  vram_stats(),
        }
        base, out = save_with_metadata(imgs, [line] * n, seeds, meta_base, st["save_dir"])

        print(f"  ✓ {n} imgs → {out}/  ({timing['total_s']:.2f}s, "
              f"{timing['ms_per_step']:.1f} ms/step, VAE {timing['vae_s']:.2f}s)")
        print(f"    grid: {base}_grid.png   seed: {base_seed}")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tag_encoder", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--stats", required=True)

    grp = ap.add_mutually_exclusive_group(required=False)
    grp.add_argument("--prompt", type=str)
    grp.add_argument("--prompts", type=str, nargs="+")
    ap.add_argument("--neg", type=str, default=None)
    ap.add_argument("--negs", type=str, nargs="+", default=None)

    ap.add_argument("--num_images", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--ar", type=str, default="3:4",
                    help="Aspect ratio (9:16, 3:4, 1:1, 4:3, 16:9) or bucket id (0..4)")
    ap.add_argument("--time_shift", type=float, default=TIME_SHIFT,
                    help="Flow-matching time shift (1.5 for aesthetic FT, 2.0 for 0-800k pretrain)")
    ap.add_argument("--split_cfg", action="store_true")

    ap.add_argument("--out", default="trt_out.png")
    ap.add_argument("--timestamped", action="store_true")
    ap.add_argument("--out_dir", default="./inference_outputs")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    _setup_terminal()

    have_prompt = (args.prompt is not None) or (args.prompts is not None)
    if args.interactive and have_prompt:
        raise SystemExit("--interactive cannot be combined with --prompt/--prompts.")
    go_interactive = args.interactive or (not have_prompt)

    device = torch.device("cuda")
    tag_encoder, vocab, stats, trt_unet, vae = load_models(args, device)

    # Shared metadata used by every JSON sidecar
    env_info = collect_environment_info()
    bucket_id, ar_str, latent_hw = resolve_bucket(args.ar)
    model_info = {
        "engine":            str(args.engine),
        "tag_encoder":       str(args.tag_encoder),
        "vocab_size":        len(vocab),
        "vae":               "madebyollin/taef1",
        "max_unet_batch":    trt_unet.max_unet_batch,
        "num_profiles":      trt_unet.num_profiles,
        "aspect_ratio":      ar_str,
        "bucket":            bucket_id,
        "latent_shape":      [LATENT_CHANNELS, latent_hw[0], latent_hw[1]],
        "time_shift":        args.time_shift,
        "num_train_timesteps": NUM_TRAIN_TIMESTEPS,
    }

    if go_interactive:
        interactive_loop(trt_unet, tag_encoder, vocab, vae, stats, args, device,
                         model_info, env_info)
        return

    # ══════════════════════════ ONE-SHOT PATH (unchanged) ══════════════════════════
    if args.prompts is not None:
        prompts = args.prompts
    else:
        n = len(args.seeds) if args.seeds is not None else args.num_images
        prompts = [args.prompt] * n

    if args.negs is not None:
        negative_prompts = args.negs
    elif args.neg is not None:
        negative_prompts = [args.neg]
    else:
        negative_prompts = None

    seeds = args.seeds if args.seeds is not None else [args.seed + i for i in range(len(prompts))]
    if len(seeds) != len(prompts):
        raise SystemExit(f"Mismatch: {len(prompts)} prompts vs {len(seeds)} seeds.")

    # Report drops in one-shot too (harmless, same info that will land in JSON)
    for i, p in enumerate(prompts):
        _, dropped = _parse_tags_for_report(p, vocab)
        if dropped:
            shown = ", ".join(dropped[:20]) + ("..." if len(dropped) > 20 else "")
            print(f"  ⚠ prompt[{i}]: dropped {len(dropped)} tag(s) not in vocab: {shown}")
    if negative_prompts:
        for i, p in enumerate(negative_prompts):
            if not p: continue
            _, dropped = _parse_tags_for_report(p, vocab)
            if dropped:
                shown = ", ".join(dropped[:20]) + ("..." if len(dropped) > 20 else "")
                print(f"  ⚠ neg[{i}]: dropped {len(dropped)} tag(s) not in vocab: {shown}")

    _ = sample_flow_matching_trt(
        trt_unet, tag_encoder, vocab, prompts, negative_prompts=negative_prompts,
        num_steps=2, guidance_scale=args.cfg, seeds=seeds,
        time_shift=args.time_shift, latent_hw=latent_hw,
        split_cfg=args.split_cfg, device=device, progress=False,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    latents = sample_flow_matching_trt(
        trt_unet, tag_encoder, vocab, prompts, negative_prompts=negative_prompts,
        num_steps=args.steps, guidance_scale=args.cfg, seeds=seeds,
        time_shift=args.time_shift, latent_hw=latent_hw,
        split_cfg=args.split_cfg, device=device, progress=False,
    )
    torch.cuda.synchronize()
    t_unet = time.perf_counter() - t0

    t0 = time.perf_counter()
    imgs = decode_latents_taef1(latents, vae, stats)
    torch.cuda.synchronize()
    t_vae = time.perf_counter() - t0
    t_total = t_unet + t_vae

    if args.timestamped:
        meta = {
            "prompts_in":      prompts,
            "negatives_in":    negative_prompts,
            "base_seed":       args.seed,
            "cfg_scale":       args.cfg,
            "num_steps":       args.steps,
            "split_cfg":       args.split_cfg,
            "model":           model_info,
            "environment":     env_info,
            "timing": {
                "unet_s":      round(t_unet, 3),
                "vae_s":       round(t_vae, 3),
                "total_s":     round(t_total, 3),
                "ms_per_step": round(1000 * t_unet / max(1, args.steps), 1),
            },
            "vram":            vram_stats(),
        }
        base, out = save_with_metadata(imgs, prompts, seeds, meta, args.out_dir)
        print(f"Saved → {out}/{base}_grid.png (+ {len(prompts)} individual PNGs + JSON)")
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(prompts) == 1:
            save_image(imgs[0], out_path)
            print(f"Saved -> {out_path}")
        else:
            nrow = int(math.ceil(math.sqrt(len(prompts))))
            grid_path = out_path.with_stem(out_path.stem + "_grid")
            save_image(imgs, grid_path, nrow=nrow)
            for i in range(len(prompts)):
                indiv = out_path.with_stem(f"{out_path.stem}_{i}_s{seeds[i]}")
                save_image(imgs[i], indiv)
            print(f"Saved grid -> {grid_path} (+ {len(prompts)} individual PNGs)")

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(f"Batch={len(prompts)} images | UNet ({args.steps} steps): {t_unet:.2f}s "
          f"({1000*t_unet/args.steps:.1f} ms/step) | Total w/ VAE: {t_total:.2f}s "
          f"({t_total/len(prompts):.2f}s/img) | PyTorch peak VRAM: {peak_mb:.0f} MB")


if __name__ == "__main__":
    main()