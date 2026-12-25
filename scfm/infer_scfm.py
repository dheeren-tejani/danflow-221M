#!/usr/bin/env python3
"""
Production 5-Bucket Inference & Teacher Comparison Script for SCFM v2 (Path A).

Modes:
  1. normal  : Run SCFM at 8, 4, or 3 steps across 1 or all 5 aspect-ratio buckets
               -> individual PNGs + labeled grid (+ optional --bake_out FP32 ckpt).
  2. compare : Run Teacher (50 steps) vs SCFM (8, 4, and/or 3 steps) on the EXACT
               same prompt, negative prompt, CFG scale, and initial noise seeds
               -> aligned row-by-row comparison sheet per bucket with speedup,
               Latent Cosine Similarity, MSE, Std ratio, and 2D Laplacian HF ratio.
"""
from __future__ import annotations

import os
import sys
import gc
import math
import json
import time
import inspect
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (SCRIPT_DIR, "/kaggle/working", "/content"):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

# Prefer train_finetune.py (does not require tag_init.pt); fallback to train.py
ARCH_MOD = None
for _mod_name in ("finetune.train_finetune", "pretraining.train"):
    try:
        ARCH_MOD = __import__(_mod_name)
        break
    except SyntaxError as e:
        raise RuntimeError(
            f"Failed to import {_mod_name}.py due to SyntaxError. "
            f"Remove any leading '%%writefile' magic line first."
        ) from e
    except ImportError:
        continue

if ARCH_MOD is None:
    raise ImportError("Could not import train_finetune.py or train.py from working directory.")


# ==============================================================================
# Constants & Verified SCFM v2 5-Bucket Optimal Presets (Step-5000 Sweep)
# ==============================================================================

FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8

BUCKET_DIMS: Dict[int, Tuple[int, int]] = {
    0: (384, 704),   # 9:16  -> latent (16, 88, 48)
    1: (448, 576),   # 3:4   -> latent (16, 72, 56)
    2: (512, 512),   # 1:1   -> latent (16, 64, 64)
    3: (576, 448),   # 4:3   -> latent (16, 56, 72)
    4: (704, 384),   # 16:9  -> latent (16, 48, 88)
}
BUCKET_LATENT_SHAPES: Dict[int, Tuple[int, int, int]] = {
    b: (LATENT_CHANNELS, h // SPATIAL_COMPRESSION, w // SPATIAL_COMPRESSION)
    for b, (w, h) in BUCKET_DIMS.items()
}
BUCKET_TAGS: Dict[int, str] = {
    0: "9x16",
    1: "3x4",
    2: "1x1",
    3: "4x3",
    4: "16x9",
}
BUCKET_LABELS: Dict[int, str] = {
    0: "b0 9:16 (384x704)",
    1: "b1 3:4 (448x576)",
    2: "b2 1:1 (512x512)",
    3: "b3 4:3 (576x448)",
    4: "b4 16:9 (704x384)",
}

# Verified 5-bucket macro sweep optima (CFG=4.5, last_step_cfg=None)
# Note: for 8-step extra crispness (hf~0.98-1.00), pass --alpha 0.60 or 0.70.
OPTIMAL_PRESETS: Dict[int, Dict[str, float]] = {
    8: {"alpha": 0.50, "time_shift": 2.00, "cfg_scale": 4.5},  # cos=0.9157, mse=0.2077, std=1.001, hf=0.954
    4: {"alpha": 1.00, "time_shift": 2.50, "cfg_scale": 4.5},  # cos=0.8938, mse=0.2610, std=1.013, hf=0.904
    3: {"alpha": 1.15, "time_shift": 2.50, "cfg_scale": 4.5},  # cos=0.8855, mse=0.2778, std=1.004, hf=0.861
}

DEFAULT_TEACHER_SHIFT = 1.5
DEFAULT_TEACHER_STEPS = 50
DEFAULT_CFG_SCALE     = 4.5


def get_optimal_params(
    steps: int,
    alpha_override: Optional[float],
    shift_override: Optional[float],
) -> Tuple[float, float]:
    if steps in OPTIMAL_PRESETS:
        preset = OPTIMAL_PRESETS[steps]
        a_def, s_def = preset["alpha"], preset["time_shift"]
    elif steps >= 10:
        a_def, s_def = 0.40, 1.75
    elif steps >= 5:
        a_def, s_def = 0.75, 2.25
    else:
        a_def, s_def = 1.15, 2.50

    alpha = a_def if alpha_override is None else float(alpha_override)
    shift = s_def if shift_override is None else float(shift_override)
    return alpha, shift


# ==============================================================================
# Parsing & Path Helpers
# ==============================================================================

def resolve_existing_path(
    primary: Optional[str],
    fallbacks: List[str],
    label: str,
    required: bool = True,
) -> Optional[str]:
    candidates = ([primary] if primary else []) + fallbacks
    for c in candidates:
        if c and os.path.exists(c):
            return c
    if required:
        raise FileNotFoundError(f"{label} not found. Checked: {candidates}")
    return None


def parse_buckets(bucket_str: str) -> List[int]:
    s = str(bucket_str).strip().lower()
    if s == "all":
        return [0, 1, 2, 3, 4]
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    assert len(vals) >= 1 and all(v in BUCKET_DIMS for v in vals), (
        f"Invalid --bucket '{bucket_str}'. Use 0..4, comma-separated list, or 'all'."
    )
    return vals


def parse_steps_list(steps_str: str) -> List[int]:
    vals = [int(x.strip()) for x in str(steps_str).split(",") if x.strip()]
    assert len(vals) >= 1 and all(v >= 1 for v in vals), f"Invalid --steps: {steps_str}"
    return vals


def parse_optional_float_list(raw: Optional[str], n_steps: int, name: str) -> List[Optional[float]]:
    if raw is None or not str(raw).strip():
        return [None] * n_steps
    parts = [x.strip() for x in str(raw).split(",") if x.strip()]
    vals = [None if p.lower() in ("none", "auto", "null") else float(p) for p in parts]
    if len(vals) == 1:
        return vals * n_steps
    if len(vals) != n_steps:
        raise ValueError(f"--{name} expects 1 value or {n_steps} comma-separated values (got {len(vals)}).")
    return vals


def parse_seeds(seed: int, num_images: int, seeds_str: Optional[str]) -> List[int]:
    if seeds_str:
        out = [int(x.strip()) for x in seeds_str.split(",") if x.strip()]
        assert len(out) >= 1, "Empty --seeds"
        return out
    return [int(seed) + i for i in range(int(num_images))]


# ==============================================================================
# Model, FP32 State Extraction & Task-Vector Blending
# ==============================================================================

def clean_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for prefix in ("_orig_mod.", "module."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        out[nk] = v
    return out


def extract_ema_fp32_checkpoint(
    ckpt_path: str,
    label: str = "UNet",
) -> Tuple[Dict[str, torch.Tensor], Optional[Any], Dict[str, Any], Any]:
    """
    Loads a checkpoint strictly on CPU in FP32 (model_state_dict overlaid with
    ema_state_dict) so task-vector subtraction has ZERO FP16 quantization noise.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"[{label}] Checkpoint missing 'model_state_dict': {ckpt_path}")

    sd = clean_state_dict(ckpt["model_state_dict"])
    ema_raw = ckpt.get("ema_state_dict", None)
    used_ema = False
    if ema_raw is not None and len(ema_raw) > 0:
        ema_sd = clean_state_dict(ema_raw)
        for k, v in ema_sd.items():
            sd[k] = v
        used_ema = True

    fp32_sd = {k: v.detach().float().cpu() for k, v in sd.items()}
    step_info = ckpt.get("opt_step", ckpt.get("step", ckpt.get("global_step", "?")))
    meta = ckpt.get("scfm_meta", {})
    cfg_raw = ckpt.get("config", None)
    src_tag = "EMA" if used_ema else "raw"
    print(f"[MODEL] Loaded {label} ({src_tag}, FP32 CPU) from {ckpt_path} (step={step_info})")
    return fp32_sd, cfg_raw, meta, step_info


def build_unet_config(
    ckpt_cfg: Any,
    vocab_size: int,
    tag_vocab_path: str,
    tag_init_path: Optional[str],
) -> Any:
    tcfg = ARCH_MOD.Config()
    if isinstance(ckpt_cfg, dict):
        for k, v in ckpt_cfg.items():
            if hasattr(tcfg, k):
                try:
                    setattr(tcfg, k, v)
                except Exception:
                    pass
    elif ckpt_cfg is not None:
        for k in dir(tcfg):
            if not k.startswith("_") and hasattr(ckpt_cfg, k):
                val = getattr(ckpt_cfg, k)
                if not callable(val):
                    try:
                        setattr(tcfg, k, val)
                    except Exception:
                        pass

    if hasattr(tcfg, "tag_vocab_path"):
        tcfg.tag_vocab_path = tag_vocab_path
    if hasattr(tcfg, "tag_init_path"):
        if tag_init_path and os.path.exists(tag_init_path):
            tcfg.tag_init_path = tag_init_path
        else:
            dummy_p = "/tmp/infer_dummy_tag_init.pt"
            tag_dim = getattr(tcfg, "tag_dim", 768)
            if not os.path.exists(dummy_p):
                torch.save({"emb": torch.zeros(vocab_size, tag_dim)}, dummy_p)
            tcfg.tag_init_path = dummy_p
    if hasattr(tcfg, "use_checkpoint"):
        tcfg.use_checkpoint = False
    if hasattr(tcfg, "use_gradient_checkpointing"):
        tcfg.use_gradient_checkpointing = False
    if hasattr(tcfg, "dropout"):
        tcfg.dropout = 0.0
    return tcfg


def instantiate_gpu_unet(
    fp32_sd: Dict[str, torch.Tensor],
    tcfg: Any,
    vocab_size: int,
    device: torch.device,
    use_amp: bool,
) -> nn.Module:
    sig = inspect.signature(ARCH_MOD.UNet.__init__)
    if "vocab_size" in sig.parameters:
        model = ARCH_MOD.UNet(tcfg, vocab_size=vocab_size)
    else:
        model = ARCH_MOD.UNet(tcfg)

    model.load_state_dict(fp32_sd, strict=True)
    model = model.to(device=device, dtype=(torch.float16 if use_amp else torch.float32)).eval()
    if getattr(model, "tag_encoder", None) is not None:
        model.tag_encoder.float()  # Exact FP32 TagEncoder parity
    model.requires_grad_(False)
    return model


class FP32TaskVectorBlender:
    """
    Computes exact FP32 task vectors on CPU:
        theta(alpha) = theta_teacher_fp32 + alpha * (theta_scfm_fp32 - theta_teacher_fp32)
    and copies into a single GPU work UNet (downcasting to FP16 only AFTER FP32 blending).
    Preserves exact FP32 TagEncoder weights for both teacher and SCFM.
    """
    def __init__(self, teacher_sd: Dict[str, torch.Tensor], scfm_sd: Dict[str, torch.Tensor]):
        self.t_body: Dict[str, torch.Tensor] = {}
        self.d_body: Dict[str, torch.Tensor] = {}
        self.t_te: Dict[str, torch.Tensor] = {}
        self.s_te: Dict[str, torch.Tensor] = {}

        te_diff_sq = 0.0
        for k, tv in teacher_sd.items():
            if k not in scfm_sd:
                raise KeyError(f"Key '{k}' present in teacher_sd but missing from scfm_sd")
            sv = scfm_sd[k]
            if k.startswith("tag_encoder."):
                self.t_te[k] = tv
                self.s_te[k] = sv
                te_diff_sq += float((sv - tv).pow(2).sum().item())
            else:
                self.t_body[k] = tv
                self.d_body[k] = sv - tv

        body_d = sum(float(v.pow(2).sum().item()) for v in self.d_body.values())
        body_r = sum(float(v.pow(2).sum().item()) for v in self.t_body.values())
        rel_drift = math.sqrt(body_d / max(body_r, 1e-12))
        print(f"[BLEND] Exact FP32 task vector ready | UNet rel_drift={rel_drift:.4f} | TagEncoder L2 diff={math.sqrt(te_diff_sq):.2e}")

    @torch.no_grad()
    def apply_to(self, model: nn.Module, alpha: float, use_teacher_te: bool = False):
        a = float(alpha)
        te_src = self.t_te if use_teacher_te else self.s_te
        for name, param in model.named_parameters():
            if name in self.t_body:
                if abs(a) < 1e-9:
                    blended = self.t_body[name]
                elif abs(a - 1.0) < 1e-9:
                    blended = self.t_body[name] + self.d_body[name]
                else:
                    blended = self.t_body[name] + a * self.d_body[name]
                param.data.copy_(blended.to(device=param.device, dtype=param.dtype))
            elif name in te_src:
                param.data.copy_(te_src[name].to(device=param.device, dtype=param.dtype))

    def build_baked_fp32_sd(self, alpha: float) -> Dict[str, torch.Tensor]:
        a = float(alpha)
        out: Dict[str, torch.Tensor] = {}
        for k, tv in self.t_body.items():
            out[k] = (tv + a * self.d_body[k]).float().cpu()
        for k, sv in self.s_te.items():
            out[k] = sv.float().cpu()
        return out


# ==============================================================================
# Tag Tokenization (With Automatic WD14 Parenthesis-Escaping Fallback)
# ==============================================================================

def lookup_tag_id(tag: str, vocab: Dict[str, int]) -> Optional[int]:
    tid = vocab.get(tag)
    if tid is not None and tid >= 2:
        return int(tid)
    if "(" in tag or ")" in tag:
        esc = tag.replace(r"\(", "(").replace(r"\)", ")").replace("(", r"\(").replace(")", r"\)")
        tid = vocab.get(esc)
        if tid is not None and tid >= 2:
            return int(tid)
    return None


def tokenize_prompt_with_report(
    prompt: str,
    vocab: Dict[str, int],
    max_tags: int = 96,
    drop_common_first: bool = True,
    label: str = "Prompt",
) -> torch.Tensor:
    if not prompt or not prompt.strip():
        print(f"[TAGS] {label}: <NULL / unconditional> -> [1]")
        return torch.tensor([[1]], dtype=torch.long)

    raw = [t.strip().lower().replace(" ", "_") for t in prompt.split(",") if t.strip()]
    seen, uniq = set(), []
    for t in raw:
        if t not in seen:
            seen.add(t)
            uniq.append(t)

    oov_tags, ids = [], []
    for t in uniq:
        tid = lookup_tag_id(t, vocab)
        if tid is not None:
            ids.append(tid)
        else:
            oov_tags.append(t)

    if not ids:
        print(f"[TAGS] WARN {label}: ZERO tags matched vocab! Falling back to <NULL> [1]. OOV={oov_tags}")
        return torch.tensor([[1]], dtype=torch.long)

    if len(ids) > max_tags:
        if drop_common_first:
            ids.sort(reverse=True)
        ids = ids[:max_tags]

    oov_str = f" | OOV skipped ({len(oov_tags)}): {', '.join(oov_tags)}" if oov_tags else " | 100% in-vocab"
    print(f"[TAGS] {label}: matched {len(ids)}/{len(uniq)} tags{oov_str}")
    return torch.tensor([ids], dtype=torch.long)


# ==============================================================================
# VAE Decoder (Supports Both TAEF1 & Full FLUX AutoencoderKL Cleanly)
# ==============================================================================

class VAEDecoder:
    def __init__(self, stats_path: str, vae_model_id: str, hf_token: Optional[str] = None):
        raw_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
        if isinstance(raw_stats, dict):
            self.mean = raw_stats["mean"].float().reshape(1, -1, 1, 1)
            self.std = raw_stats["std"].float().reshape(1, -1, 1, 1)
        else:
            self.mean = raw_stats[0].float().reshape(1, -1, 1, 1)
            self.std = raw_stats[1].float().reshape(1, -1, 1, 1)
        self.vae_model_id = vae_model_id
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.vae = None
        self.is_tiny = True

    def _ensure_loaded(self):
        if self.vae is not None:
            return
        from diffusers import AutoencoderKL, AutoencoderTiny
        self.is_tiny = "tae" in self.vae_model_id.lower()
        vae_cls = AutoencoderTiny if self.is_tiny else AutoencoderKL
        kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if self.is_tiny else torch.bfloat16,
            "low_cpu_mem_usage": False,
        }
        if self.hf_token:
            kwargs["token"] = self.hf_token
        try:
            self.vae = vae_cls.from_pretrained(self.vae_model_id, subfolder="vae", **kwargs)
        except Exception:
            self.vae = vae_cls.from_pretrained(self.vae_model_id, **kwargs)
        self.vae.eval().requires_grad_(False)
        print(f"[VAE] Loaded {vae_cls.__name__} from '{self.vae_model_id}'")

    @torch.no_grad()
    def decode(self, latents_norm: torch.Tensor, device: torch.device, batch_size: int = 4) -> List[Image.Image]:
        self._ensure_loaded()
        self.vae.to(device)
        m = self.mean.to(device)
        s = self.std.to(device)
        imgs: List[Image.Image] = []
        try:
            for i in range(0, latents_norm.shape[0], batch_size):
                z = latents_norm[i : i + batch_size].float().to(device) * s + m
                if self.is_tiny:
                    z_in = z - (FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR)
                else:
                    sf = getattr(self.vae.config, "scaling_factor", FLUX_SCALING_FACTOR)
                    z_in = z / sf
                dec = self.vae.decode(z_in.to(self.vae.dtype)).sample.float()
                dec = (dec / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0
                for arr in dec.permute(0, 2, 3, 1).round().to(torch.uint8).cpu().numpy():
                    imgs.append(Image.fromarray(arr))
            return imgs
        finally:
            self.vae.to("cpu")
            torch.cuda.empty_cache()


# ==============================================================================
# Forward-Convention Shifted Euler Sampler & Sharpness Metrics
# ==============================================================================

def compute_latent_hf_energy(z: torch.Tensor) -> float:
    """2D discrete Laplacian RMS energy — detects L2 mean-averaging blur."""
    zf = z.float()
    lap = (
        4.0 * zf[..., 1:-1, 1:-1]
        - zf[..., :-2, 1:-1]
        - zf[..., 2:, 1:-1]
        - zf[..., 1:-1, :-2]
        - zf[..., 1:-1, 2:]
    )
    return float(lap.pow(2).mean().sqrt().item())


def make_batch_noise(seeds: List[int], latent_shape: Tuple[int, int, int]) -> torch.Tensor:
    noises = []
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(s))
        noises.append(torch.randn((1, *latent_shape), generator=g, dtype=torch.float32))
    return torch.cat(noises, dim=0)


@torch.no_grad()
def sample_euler_cfg(
    model: nn.Module,
    pos_ids_1: torch.Tensor,
    neg_ids_1: torch.Tensor,
    init_noise: torch.Tensor,
    num_steps: int,
    cfg_scale: float,
    time_shift: float,
    device: torch.device,
    use_amp: bool = True,
    last_step_cfg: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Forward Euler ODE integration (0=noise -> 1=data) on shifted grid:
        t_j = u_j / (s - (s - 1)*u_j),  u_j = j / num_steps
    Exact SCFM v2 parity: round(t * 1000), FP32 TagEncoder/CFG/ODE, optional FP16 AMP UNet.
    """
    model.eval()
    B = init_noise.shape[0]

    pos_b = pos_ids_1.expand(B, -1).to(device)
    neg_b = neg_ids_1.expand(B, -1).to(device)
    target_len = ((max(pos_b.shape[1], neg_b.shape[1]) + 7) // 8) * 8
    if pos_b.shape[1] < target_len:
        pad = torch.zeros((B, target_len - pos_b.shape[1]), dtype=torch.long, device=device)
        pos_b = torch.cat([pos_b, pad], dim=1)
    if neg_b.shape[1] < target_len:
        pad = torch.zeros((B, target_len - neg_b.shape[1]), dtype=torch.long, device=device)
        neg_b = torch.cat([neg_b, pad], dim=1)

    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t_grid = (u / (time_shift - (time_shift - 1.0) * u)).float()

    x = init_noise.to(device=device, dtype=torch.float32).clone()
    final_cfg = float(cfg_scale if (last_step_cfg is None or last_step_cfg <= 0.0) else last_step_cfg)
    needs_cfg = (abs(cfg_scale - 1.0) > 1e-5) or (abs(final_cfg - 1.0) > 1e-5)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with autocast("cuda", enabled=False):
        pos_emb, pos_mask = model.tag_encoder(pos_b)
        if needs_cfg:
            neg_emb, neg_mask = model.tag_encoder(neg_b)
            ctx_in = torch.cat([neg_emb, pos_emb], dim=0)
            mask_in = torch.cat([neg_mask, pos_mask], dim=0) if pos_mask is not None else None
        else:
            ctx_in, mask_in = pos_emb, pos_mask

    for j in range(num_steps):
        t_curr = float(t_grid[j].item())
        dt = float((t_grid[j + 1] - t_grid[j]).item())
        t_int_val = min(max(int(round(t_curr * 1000)), 0), 999)
        w = final_cfg if (j == num_steps - 1) else float(cfg_scale)

        if abs(w - 1.0) > 1e-5:
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.full((2 * B,), t_int_val, device=device, dtype=torch.long)
            with autocast("cuda", dtype=torch.float16, enabled=use_amp):
                v_all = model(x_in, t_in, ctx_in, mask_in)
            v_neg, v_pos = v_all.float().chunk(2, dim=0)
            v = v_neg + w * (v_pos - v_neg)
        else:
            t_in = torch.full((B,), t_int_val, device=device, dtype=torch.long)
            with autocast("cuda", dtype=torch.float16, enabled=use_amp):
                v = model(x, t_in, pos_emb, pos_mask).float()

        x = x + dt * v

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return x.cpu(), elapsed


@torch.no_grad()
def warmup_gpu(model: nn.Module, latent_shape: Tuple[int, int, int], device: torch.device, use_amp: bool):
    x = torch.zeros((2, *latent_shape), device=device, dtype=torch.float32)
    t = torch.zeros((2,), device=device, dtype=torch.long)
    ids = torch.ones((2, 8), device=device, dtype=torch.long)
    with autocast("cuda", enabled=False):
        emb, mask = model.tag_encoder(ids)
    with autocast("cuda", dtype=torch.float16, enabled=use_amp):
        _ = model(x, t, emb, mask)
    torch.cuda.synchronize()


# ==============================================================================
# Clean Labeled PIL Grids (Aspect-Safe Across All 5 Buckets)
# ==============================================================================

def _load_font(size: int = 18):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_normal_grid(
    images: List[Image.Image],
    seeds: List[int],
    header_text: str,
    cols: int = 2,
) -> Image.Image:
    n = len(images)
    cols = min(cols, n)
    rows = int(math.ceil(n / cols))
    w, h = images[0].size
    pad = 8
    canvas_w = cols * w + (cols + 1) * pad
    font_h = _load_font(16 if canvas_w < 1000 else 19)
    font_s = _load_font(15)
    header_h = 44
    seed_bar_h = 26

    canvas_h = header_h + rows * (h + seed_bar_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(30, 34, 44))
    draw.text((pad + 4, 12), header_text, fill=(240, 240, 245), font=font_h)

    for idx, (img, s) in enumerate(zip(images, seeds)):
        r, c = divmod(idx, cols)
        x0 = pad + c * (w + pad)
        y0 = header_h + pad // 2 + r * (h + seed_bar_h + pad)
        draw.rectangle([x0, y0, x0 + w, y0 + seed_bar_h], fill=(32, 34, 42))
        draw.text((x0 + 8, y0 + 4), f"seed = {s}", fill=(190, 210, 255), font=font_s)
        canvas.paste(img, (x0, y0 + seed_bar_h))

    return canvas


def build_compare_sheet(
    rows_data: List[Tuple[str, List[Image.Image]]],
    seeds: List[int],
    bucket_label: str,
    prompt_preview: str,
    neg_preview: str,
) -> Image.Image:
    n_cols = len(rows_data[0][1])
    w, h = rows_data[0][1][0].size
    pad = 8
    canvas_w = n_cols * w + (n_cols + 1) * pad
    narrow = canvas_w < 1200
    font_title = _load_font(14 if narrow else 17)
    font_row = _load_font(14 if narrow else 18)
    top_h = 68
    row_label_h = 34

    canvas_h = top_h + len(rows_data) * (row_label_h + h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)

    max_chars = 95 if narrow else 155
    p_txt = (prompt_preview[:max_chars] + "...") if len(prompt_preview) > max_chars else prompt_preview
    n_raw = neg_preview or "<none / null>"
    n_txt = (n_raw[:max_chars - 30] + "...") if len(n_raw) > max_chars - 30 else n_raw

    draw.text((pad + 4, 10), f"[{bucket_label}]  POS: {p_txt}", fill=(235, 240, 250), font=font_title)
    draw.text((pad + 4, 36), f"NEG: {n_txt}   |   Seeds: {seeds}", fill=(180, 190, 210), font=font_title)

    y = top_h
    for r_idx, (label, imgs) in enumerate(rows_data):
        bar_color = (42, 36, 56) if r_idx == 0 else (26, 46, 42)
        txt_color = (255, 225, 165) if r_idx == 0 else (155, 255, 200)
        draw.rectangle([pad, y, canvas_w - pad, y + row_label_h], fill=bar_color)
        draw.text((pad + 10, y + 7), label, fill=txt_color, font=font_row)
        y += row_label_h
        for c_idx, img in enumerate(imgs):
            x0 = pad + c_idx * (w + pad)
            canvas.paste(img, (x0, y))
        y += h + pad

    return canvas


# ==============================================================================
# Main Execution Modes
# ==============================================================================

def run_normal_mode(args, device: torch.device, vocab: Dict[str, int], buckets: List[int], seeds: List[int]):
    use_amp = not args.no_amp
    steps_list = parse_steps_list(args.steps)
    alpha_list = parse_optional_float_list(args.alpha, len(steps_list), "alpha")
    shift_list = parse_optional_float_list(args.time_shift, len(steps_list), "time_shift")

    scfm_path = resolve_existing_path(
        args.scfm_ckpt,
        [
            "/kaggle/working/scfm/ckpts/scfm_final_infer.pt",
            "/kaggle/working/scfm/ckpts/scfm_best_4step_infer.pt",
            "/kaggle/working/scfm_5b_out/ckpts/scfm_final_infer.pt",
            "/content/scfm/ckpts/scfm_final_infer.pt",
        ],
        label="SCFM checkpoint",
    )
    scfm_sd, ckpt_cfg, meta, step_info = extract_ema_fp32_checkpoint(scfm_path, label="SCFM")
    baked_alpha = meta.get("baked_alpha", None)

    needs_teacher = any(
        abs(get_optimal_params(st, a_ov, s_ov)[0] - 1.0) > 1e-4
        for st, a_ov, s_ov in zip(steps_list, alpha_list, shift_list)
    )

    blender = None
    if needs_teacher and baked_alpha is None:
        teacher_path = resolve_existing_path(
            args.teacher_ckpt,
            [
                "/kaggle/working/unet_nft_s250_a100.pt",
                "/kaggle/working/finetune_output/checkpoints/unet_ft_final.pt",
                "/content/checkpoints/unet_ft_final.pt",
            ],
            label="Teacher checkpoint (for FP32 alpha blending)",
            required=False,
        )
        if teacher_path is not None:
            teacher_sd, t_cfg_raw, _, _ = extract_ema_fp32_checkpoint(teacher_path, label="Teacher (for FP32 blend)")
            if ckpt_cfg is None:
                ckpt_cfg = t_cfg_raw
            blender = FP32TaskVectorBlender(teacher_sd, scfm_sd)
            del teacher_sd
            gc.collect()
        else:
            print("[WARN] --teacher_ckpt not found; running raw SCFM weights at alpha=1.0.")

    tcfg = build_unet_config(ckpt_cfg, len(vocab), args.tag_vocab_path, args.tag_init_path)
    work_net = instantiate_gpu_unet(scfm_sd, tcfg, len(vocab), device, use_amp=use_amp)

    if args.bake_out:
        if len(steps_list) != 1:
            raise ValueError("--bake_out requires a single --steps value (e.g. --steps 8).")
        bake_alpha, bake_shift = get_optimal_params(steps_list[0], alpha_list[0], shift_list[0])
        baked_sd = blender.build_baked_fp32_sd(bake_alpha) if blender is not None else scfm_sd
        os.makedirs(os.path.dirname(os.path.abspath(args.bake_out)), exist_ok=True)
        tmp_p = args.bake_out + ".tmp"
        torch.save(
            {
                "opt_step": step_info,
                "model_state_dict": baked_sd,
                "ema_state_dict": baked_sd,
                "scfm_meta": {
                    "baked_alpha": float(bake_alpha),
                    "recommended_steps": int(steps_list[0]),
                    "recommended_shift": float(bake_shift),
                    "recommended_cfg": float(args.cfg_scale),
                },
            },
            tmp_p,
        )
        os.replace(tmp_p, args.bake_out)
        print(f"[BAKE] Saved standalone FP32 checkpoint (alpha={bake_alpha:.2f}) -> {args.bake_out}")

    del scfm_sd
    gc.collect()

    pos_ids = tokenize_prompt_with_report(args.prompt, vocab, label="Positive")
    neg_ids = tokenize_prompt_with_report(args.neg_prompt, vocab, label="Negative")
    vae = VAEDecoder(args.latent_stats_path, args.vae_model_id, args.hf_token)

    os.makedirs(args.output_dir, exist_ok=True)
    for b in buckets:
        shape = BUCKET_LATENT_SHAPES[b]
        b_tag = BUCKET_TAGS[b]
        init_noise = make_batch_noise(seeds, shape)
        warmup_gpu(work_net, shape, device, use_amp=use_amp)

        for st, a_ov, s_ov in zip(steps_list, alpha_list, shift_list):
            alpha, shift = get_optimal_params(st, a_ov, s_ov)
            if baked_alpha is not None:
                eff_alpha = float(baked_alpha)
            elif blender is not None:
                blender.apply_to(work_net, alpha, use_teacher_te=False)
                eff_alpha = alpha
            else:
                eff_alpha = 1.0

            print(
                f"\n[NORMAL] {BUCKET_LABELS[b]} | steps={st} | alpha={eff_alpha:.2f} | "
                f"shift={shift:.2f} | cfg={args.cfg_scale:.2f}"
            )
            lats, elapsed = sample_euler_cfg(
                work_net, pos_ids, neg_ids, init_noise,
                num_steps=st, cfg_scale=args.cfg_scale, time_shift=shift,
                device=device, use_amp=use_amp, last_step_cfg=args.last_step_cfg,
            )
            imgs = vae.decode(lats, device)

            tag = f"normal_b{b}_{b_tag}_{st}step_a{eff_alpha:.2f}_s{shift:.2f}_cfg{args.cfg_scale:.1f}"
            if not args.grid_only:
                for img, s in zip(imgs, seeds):
                    img.save(os.path.join(args.output_dir, f"{tag}_seed{s}.png"))

            header = (
                f"{BUCKET_LABELS[b]}  |  SCFM {st}-step  |  a={eff_alpha:.2f} s={shift:.2f} "
                f"CFG={args.cfg_scale:.1f}  |  {elapsed:.2f}s ({elapsed / len(seeds):.2f}s/img)"
            )
            grid = build_normal_grid(imgs, seeds, header_text=header, cols=2)
            grid_path = os.path.join(args.output_dir, f"{tag}_grid.png")
            grid.save(grid_path)
            print(f"[SAVED] {grid_path}  ({elapsed:.2f}s = {elapsed / len(seeds):.2f}s/img)")


def run_compare_mode(args, device: torch.device, vocab: Dict[str, int], buckets: List[int], seeds: List[int]):
    use_amp = not args.no_amp
    steps_list = parse_steps_list(args.steps)
    alpha_list = parse_optional_float_list(args.alpha, len(steps_list), "alpha")
    shift_list = parse_optional_float_list(args.time_shift, len(steps_list), "time_shift")

    teacher_path = resolve_existing_path(
        args.teacher_ckpt,
        [
            "/kaggle/working/unet_nft_s250_a100.pt",
            "/kaggle/working/finetune_output/checkpoints/unet_ft_final.pt",
            "/content/checkpoints/unet_ft_final.pt",
        ],
        label="Teacher checkpoint",
        required=True,
    )
    scfm_path = resolve_existing_path(
        args.scfm_ckpt,
        [
            "/kaggle/working/scfm/ckpts/scfm_final_infer.pt",
            "/kaggle/working/scfm/ckpts/scfm_best_4step_infer.pt",
            "/kaggle/working/scfm_5b_out/ckpts/scfm_final_infer.pt",
            "/content/scfm/ckpts/scfm_final_infer.pt",
        ],
        label="SCFM checkpoint",
        required=True,
    )

    teacher_sd, t_cfg_raw, _, _ = extract_ema_fp32_checkpoint(teacher_path, label="Teacher-50step")
    scfm_sd, s_cfg_raw, meta, _ = extract_ema_fp32_checkpoint(scfm_path, label="SCFM")
    baked_alpha = meta.get("baked_alpha", None)

    tcfg = build_unet_config(t_cfg_raw or s_cfg_raw, len(vocab), args.tag_vocab_path, args.tag_init_path)
    work_net = instantiate_gpu_unet(teacher_sd, tcfg, len(vocab), device, use_amp=use_amp)

    # Single GPU work_net + exact FP32 CPU task-vector blender (zero FP16 blend noise!)
    blender = FP32TaskVectorBlender(teacher_sd, scfm_sd)
    del teacher_sd, scfm_sd
    gc.collect()

    pos_ids = tokenize_prompt_with_report(args.prompt, vocab, label="Positive")
    neg_ids = tokenize_prompt_with_report(args.neg_prompt, vocab, label="Negative")
    vae = VAEDecoder(args.latent_stats_path, args.vae_model_id, args.hf_token)

    os.makedirs(args.output_dir, exist_ok=True)
    steps_tag = "_".join(str(x) for x in steps_list)

    for b in buckets:
        shape = BUCKET_LATENT_SHAPES[b]
        b_tag = BUCKET_TAGS[b]
        b_lbl = BUCKET_LABELS[b]
        init_noise = make_batch_noise(seeds, shape)
        warmup_gpu(work_net, shape, device, use_amp=use_amp)

        # ── 1. Teacher @ 50 steps (exact alpha=0.0 + teacher TagEncoder) ──
        blender.apply_to(work_net, 0.0, use_teacher_te=True)
        print(
            f"\n[COMPARE {b_lbl}] Teacher @ {args.teacher_steps} steps "
            f"(shift={args.teacher_shift:.2f}, cfg={args.cfg_scale:.2f})..."
        )
        teacher_lats, teacher_sec = sample_euler_cfg(
            work_net, pos_ids, neg_ids, init_noise,
            num_steps=args.teacher_steps, cfg_scale=args.cfg_scale,
            time_shift=args.teacher_shift, device=device, use_amp=use_amp,
        )
        teacher_imgs = vae.decode(teacher_lats, device)
        print(f"  -> Teacher done in {teacher_sec:.2f}s ({teacher_sec / len(seeds):.2f}s/img)")

        if not args.grid_only:
            for img, s in zip(teacher_imgs, seeds):
                img.save(os.path.join(args.output_dir, f"compare_b{b}_{b_tag}_teacher{args.teacher_steps}_seed{s}.png"))

        t_flat = teacher_lats.float().reshape(len(seeds), -1)
        t_std = max(float(teacher_lats.float().std().item()), 1e-6)
        t_hf = max(compute_latent_hf_energy(teacher_lats), 1e-6)

        rows_data: List[Tuple[str, List[Image.Image]]] = [
            (
                f"TEACHER {args.teacher_steps:2d}s | s={args.teacher_shift:.2f} CFG={args.cfg_scale:.1f} | "
                f"{teacher_sec:.2f}s ({teacher_sec / len(seeds):.2f}s/img) [1.0x baseline]",
                teacher_imgs,
            )
        ]

        # ── 2. SCFM rows across requested step counts ──
        for st, a_ov, s_ov in zip(steps_list, alpha_list, shift_list):
            alpha, shift = get_optimal_params(st, a_ov, s_ov)
            if baked_alpha is not None:
                blender.apply_to(work_net, 1.0, use_teacher_te=False)
                eff_alpha = float(baked_alpha)
            else:
                blender.apply_to(work_net, alpha, use_teacher_te=False)
                eff_alpha = alpha

            print(
                f"[COMPARE {b_lbl}] SCFM @ {st} steps "
                f"(alpha={eff_alpha:.2f}, shift={shift:.2f}, cfg={args.cfg_scale:.2f})..."
            )
            scfm_lats, scfm_sec = sample_euler_cfg(
                work_net, pos_ids, neg_ids, init_noise,
                num_steps=st, cfg_scale=args.cfg_scale, time_shift=shift,
                device=device, use_amp=use_amp, last_step_cfg=args.last_step_cfg,
            )
            scfm_imgs = vae.decode(scfm_lats, device)

            mse = float(F.mse_loss(scfm_lats.float(), teacher_lats.float()).item())
            cos = float(F.cosine_similarity(scfm_lats.float().reshape(len(seeds), -1), t_flat, dim=1).mean().item())
            std_ratio = float(scfm_lats.float().std().item()) / t_std
            hf_ratio = compute_latent_hf_energy(scfm_lats) / t_hf
            speedup = teacher_sec / max(scfm_sec, 1e-6)

            if not args.grid_only:
                for img, s in zip(scfm_imgs, seeds):
                    img.save(
                        os.path.join(
                            args.output_dir,
                            f"compare_b{b}_{b_tag}_scfm{st}s_a{eff_alpha:.2f}_s{shift:.2f}_seed{s}.png",
                        )
                    )

            row_label = (
                f"SCFM {st:2d}s | a={eff_alpha:.2f} s={shift:.2f} CFG={args.cfg_scale:.1f} | "
                f"{scfm_sec:.2f}s ({scfm_sec / len(seeds):.2f}s/img) [{speedup:.1f}x] | "
                f"cos={cos:.4f} mse={mse:.4f} std={std_ratio:.3f} hf={hf_ratio:.3f}"
            )
            rows_data.append((row_label, scfm_imgs))
            print(f"  -> {row_label}")

        sheet = build_compare_sheet(rows_data, seeds, b_lbl, args.prompt, args.neg_prompt)
        sheet_path = os.path.join(
            args.output_dir,
            f"compare_b{b}_{b_tag}_teacher{args.teacher_steps}_vs_scfm_{steps_tag}step.png",
        )
        sheet.save(sheet_path)
        print(f"[SAVED] Comparison sheet -> {sheet_path}")


def parse_args():
    p = argparse.ArgumentParser(description="5-Bucket SCFM v2 Inference & Teacher Comparison (Path A)")
    p.add_argument("--mode", type=str, choices=["normal", "compare"], default="compare",
                   help="'normal' = SCFM only; 'compare' = Teacher 50-step vs SCFM side-by-side")
    p.add_argument("--bucket", type=str, default="1",
                   help="Aspect bucket: 0 (9:16), 1 (3:4), 2 (1:1), 3 (4:3), 4 (16:9), comma list, or 'all'")
    p.add_argument("--prompt", type=str, required=True, help="Comma-separated Danbooru positive tags")
    p.add_argument("--neg_prompt", type=str, default="", help="Comma-separated Danbooru negative tags (empty = null)")

    # Step / Seed / Sampling controls
    p.add_argument("--steps", type=str, default="8,4,3",
                   help="SCFM steps: single value like '4' or comma-separated like '8,4,3'")
    p.add_argument("--num_images", type=int, default=4, help="Number of images per bucket")
    p.add_argument("--seed", type=int, default=42, help="Base seed (generates seed, seed+1, ..., seed+N-1)")
    p.add_argument("--seeds", type=str, default=None, help="Explicit comma-separated seeds e.g. '100,101,102,103'")
    p.add_argument("--cfg_scale", type=float, default=DEFAULT_CFG_SCALE,
                   help="CFG guidance scale (default 4.5 for aesthetic FT; 1.0 disables CFG)")
    p.add_argument("--alpha", type=str, default=None,
                   help="Optional override: single float or comma list matching --steps (e.g. '0.60,1.00,1.15')")
    p.add_argument("--time_shift", type=str, default=None,
                   help="Optional override: single float or comma list matching --steps (e.g. '2.0,2.5,2.5')")
    p.add_argument("--last_step_cfg", type=float, default=None,
                   help="Optional final-step CFG override (default None = constant CFG)")
    p.add_argument("--no_amp", action="store_true", help="Disable FP16 autocast and run full FP32 UNet")
    p.add_argument("--grid_only", action="store_true", help="Save only comparison/grid sheets (skip individual PNGs)")
    p.add_argument("--bake_out", type=str, default=None,
                   help="[normal mode, single --steps] Optional path to save standalone FP32 alpha-blended ckpt")

    # Teacher baseline controls
    p.add_argument("--teacher_steps", type=int, default=DEFAULT_TEACHER_STEPS)
    p.add_argument("--teacher_shift", type=float, default=DEFAULT_TEACHER_SHIFT)

    # Paths (Kaggle defaults with auto-fallbacks)
    p.add_argument("--scfm_ckpt", type=str, default="/kaggle/working/scfm/ckpts/scfm_final_infer.pt")
    p.add_argument("--teacher_ckpt", type=str, default="/kaggle/working/unet_nft_s250_a100.pt")
    p.add_argument("--latent_stats_path", type=str, default="/kaggle/working/latent_stats.pt")
    p.add_argument("--tag_vocab_path", type=str, default="/kaggle/working/tag_vocab.json")
    p.add_argument("--tag_init_path", type=str, default=None)
    p.add_argument("--vae_model_id", type=str, default="madebyollin/taef1")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="/kaggle/working/infer_out")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for inference.")

    torch.backends.cudnn.benchmark = False
    vocab_path = resolve_existing_path(
        args.tag_vocab_path,
        ["/kaggle/working/tag_vocab.json", "/content/tag_vocab.json"],
        label="tag_vocab.json",
    )
    args.tag_vocab_path = vocab_path
    args.latent_stats_path = resolve_existing_path(
        args.latent_stats_path,
        ["/kaggle/working/latent_stats.pt", "/content/latent_stats.pt"],
        label="latent_stats.pt",
    )

    vocab = json.load(open(vocab_path, "r", encoding="utf-8"))
    buckets = parse_buckets(args.bucket)
    seeds = parse_seeds(args.seed, args.num_images, args.seeds)
    print(
        f"[INFER v2] Mode={args.mode} | Device={torch.cuda.get_device_name(0)} | "
        f"Buckets={[BUCKET_TAGS[b] for b in buckets]} | Seeds={seeds} | AMP={not args.no_amp}"
    )

    if args.mode == "normal":
        run_normal_mode(args, device, vocab, buckets, seeds)
    else:
        run_compare_mode(args, device, vocab, buckets, seeds)


if __name__ == "__main__":
    main()
