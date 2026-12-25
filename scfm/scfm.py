#!/usr/bin/env python3
"""
SCFM v2 — 5-Bucket Aesthetic DDP Post-Training (Algorithm 2, Fast-Slow Dual EMA)
Path A: External CFG preserved (tunable CFG scale + negative prompt support).
Hardware target: Kaggle 2x T4 (DDP) or Single T4/Colab (graceful single-GPU fallback).

Upgrades applied over v1:
  1. Native 5-bucket aesthetic dataset (9:16, 3:4, 1:1, 4:3, 16:9) from HF
     `dheeren-tejani/dit_latents_aesthetic_5b` cached compactly in /tmp (~12.9 GB).
  2. Full DDP (`torchrun --standalone --nproc_per_node=2`) wrapping ONLY `student`
     with `no_sync()` accumulation, lockstep 5-bucket round-robin (`b = micro % 5`),
     and cross-rank FP16 overflow synchronization before Dual-EMA updates.
  3. Path A CFG conditioning fixes:
       - Widened `cfg_train` in [2.0, 5.5]
       - Variance-normalized Pseudo-Huber loss (`1 / (1 - 2w + 2w^2)`, MSE-matched)
       - 15% teacher-grounded anchoring at w in {0.0, 1.0} (kappa: ~3300 -> <25)
  4. Optional distributed on-manifold CFG teacher-trajectory cache & mixing
     (default 256 pairs/bucket @ 25 steps, 20% batch mix; set 0 to disable).
  5. Faster Dual-EMA (`mu_fast=0.97`, `mu_slow=0.995`) matched to 4k-6k opt steps.
  6. Distributed 5-bucket static validation (`val_bucket_0..4`) logging per-bucket
     `cos`, `mse`, `std_ratio`, AND 2D Laplacian high-frequency `hf_ratio`, with
     sharpness-aware best-checkpoint selection + 5-row cross-AR visual sheets.
  7. Non-blocking background `AsyncHFUploader`, `/tmp` rolling resumable ckpts
     (zero `/kaggle/working` overflow), pruned infer exports, and FP32 exports for
     quantization-free task-vector alpha blending.
  8. Single shared frozen FP32 `TagEncoder` on GPU (~330-500 MB VRAM saved/GPU),
     clean `train_finetune.UNet` import (no `tag_init.pt` required), cleaned
     negative-tag pool, parenthesis-escape fallback, and `.round().long()` t-index.
"""
from __future__ import annotations

import os
import sys
import gc
import math
import json
import time
import glob
import array
import mmap
import queue
import struct
import signal
import random
import shutil
import inspect
import argparse
import resource
import threading
from pathlib import Path
from datetime import timedelta
from dataclasses import dataclass, fields, asdict
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, get_token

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

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except Exception:
    HAS_BNB = False


# ==============================================================================
# Constants (Exact Match to train_finetune.py & curate_pass2_repack.py)
# ==============================================================================

FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8
ENTRY_FMT           = "<Q I H H B 3x I"
ENTRY_SIZE          = struct.calcsize(ENTRY_FMT)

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
BUCKET_NAMES: Dict[int, str] = {
    0: "9:16 (384x704)",
    1: "3:4  (448x576)",
    2: "1:1  (512x512)",
    3: "4:3  (576x448)",
    4: "16:9 (704x384)",
}


# ==============================================================================
# 1. Configuration
# ==============================================================================

@dataclass
class SCFMConfig:
    # ── Paths & Dataset ──
    teacher_ckpt: str = "/kaggle/working/finetune_output/checkpoints/unet_ft_final.pt"
    dataset_repo: str = "dheeren-tejani/dit_latents_aesthetic_5b"
    cache_dir: str = "/tmp/scfm_5b_cache"
    ckpt_dir: str = "/tmp/scfm_ckpts"          # Resumable 2.7 GB ckpts stay in /tmp!
    output_dir: str = "/kaggle/working/scfm_5b_out"
    latent_stats_path: str = "/kaggle/working/latent_stats.pt"
    tag_vocab_path: str = "/kaggle/working/tag_vocab.json"
    tag_init_path: str = "/kaggle/working/tag_init.pt"  # Only used if falling back to train.py

    # ── Mode & Resume ──
    mode: str = "train"                        # "train" | "smoke_test" | "alpha_sweep"
    resume: Optional[str] = "auto"             # "auto" | path/to/ckpt.pt | "none"
    scfm_ckpt: Optional[str] = None            # Used for --mode alpha_sweep

    # ── 5-Bucket Data Setup ──
    buckets: str = "0,1,2,3,4"                 # Comma-separated active buckets
    shards_per_bucket: int = 1                 # 1 IID curated shard/bucket = ~20k/bucket (~12.9 GB total)
    val_eval_per_bucket: int = 16              # 16 x 5 = 80 static val prompts for fast quantitative eval
    max_tags: int = 96
    drop_common_first: bool = True
    tag_dropout_per_tag: float = 0.0

    # ── SCFM Algorithm 2 Hyperparameters ──
    n_grid: int = 32                           # Teacher grid resolution (power of 2)
    max_skip: int = 4                          # {2, 4} -> 8-step & 4-step shortcuts
    teacher_ratio: float = 0.40                # Exact k=2 out of batch_size=5
    shift_min: float = 1.5                     # Matches aesthetic FT teacher's 1.5
    shift_max: float = 3.0                     # Covers 4-step high-shift grids cleanly
    cfg_train_min: float = 2.0                 # Widened from 3.5 -> cuts Path-A kappa >3x
    cfg_train_max: float = 5.5
    anchor_w1_prob: float = 0.15               # 15% of teacher-grounded items anchor w in {0.0, 1.0}
    loss_cfg_norm: bool = True                 # Variance-normalize by 1 / (1 - 2w + 2w^2)
    use_pseudo_huber: bool = True              # Smooth MSE near 0, L1 clipping on noisy m=4 spikes
    huber_c: float = 0.50                      # Transition RMS scale (calibrated at ref_w = 4.5)
    neg_prompt_prob: float = 0.20              # 20% real in-vocab negative tags, 80% null [1]
    neg_tags_min: int = 2
    neg_tags_max: int = 6
    mu_fast: float = 0.97                      # Fast EMA (half-life ~23 opt steps)
    mu_slow: float = 0.995                     # Slow EMA (half-life ~138 opt steps)

    # ── Optional On-Manifold Teacher CFG Trajectory Mixing (Fixes Exposure Bias) ──
    teacher_traj_per_bucket: int = 256         # 256 x 5 = 1,280 cached CFG pairs (~5.5 min on 2x T4); 0=off
    teacher_traj_steps: int = 25               # Euler steps for cached CFG trajectory endpoints
    teacher_traj_ratio: float = 0.20           # 20% of micro-batch samples drawn from CFG trajectories

    # ── Optimization (2x T4 DDP: B=5 x 2 GPUs x 5 buckets = 50 eff batch!) ──
    batch_size: int = 5                        # 2x5 = 10 UNet images/micro-step under Path A
    accumulation_steps: int = 5                # 5 = exact 1 micro-step per bucket per opt step!
    lr: float = 1.5e-5
    lr_min: float = 4e-6
    lr_schedule: str = "cosine"                # "constant" | "cosine"
    warmup_opt_steps: int = 200
    max_opt_steps: int = 5000
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    gradient_clip: float = 1.0
    use_amp: bool = True
    use_8bit_adam: bool = True
    use_grad_ckpt: bool = False

    # ── Logging, Eval & Checkpointing (ALL in optimizer steps) ──
    seed: int = 1337
    log_every: int = 25
    eval_every: int = 500
    save_every: int = 500
    keep_last_k: int = 2                       # Prunes scfm_infer_step_*.pt; resumable keeps 1 in /tmp
    export_dtype: str = "fp32"                 # "fp32" (exact task-vector math) | "bf16" | "fp16"
    teacher_shift: float = 1.5                 # Exact aesthetic FT teacher shift
    infer_cfg_scale: float = 4.5               # Exact aesthetic FT optimal CFG
    eval_shift_8: float = 1.75                 # Crisp 8-step eval shift
    eval_shift_4: float = 2.00                 # Balanced 4-step eval shift (avoids shift=3 blur)
    eval_shift_3: float = 2.25
    eval_last_step_cfg: float = 2.5            # Curbs final-step CFG highlight blowout at <=4 steps (<=0 disables)
    vae_model_id: str = "madebyollin/taef1"

    # ── Optional HuggingFace Sync (Non-Blocking Background Thread) ──
    hf_repo_id: Optional[str] = "dheeren-tejani/unet-conditional-5b-aesthetic"
    hf_token: Optional[str] = None
    hf_subdir: str = "scfm_5b"
    upload_resumable_ckpt: bool = True


# 4 Shared Cross-Bucket Visual Prompts (pure in-vocab Danbooru tags, zero OOV meta tags)
SHARED_VIS_PROMPTS = [
    "1girl, solo, looking_at_viewer, smile, blush, wavy_hair, blonde_hair, blue_eyes, sun_hat, straw_hat, white_dress, sundress, flower_field, sunflower, sunlight, outdoors, blue_sky, depth_of_field",
    "1girl, solo, looking_at_viewer, long_hair, black_hair, red_eyes, gothic_lolita, black_dress, frills, moon, night_sky, starry_sky, glowing, light_particles",
    "1boy, solo, male_focus, looking_at_viewer, smile, messy_hair, blonde_hair, blue_eyes, hoodie, headphones, city, street, sunset, orange_sky, outdoors, backlighting, depth_of_field",
    "no_humans, scenery, cityscape, skyscraper, street, rain, puddle, reflection, neon_lights, glowing, night, cloudy_sky, depth_of_field",
]

# Cleaned Negative Tag Pool (removed aesthetic positives: motion_blur, chromatic_aberration, film_grain, vignetting)
COMMON_NEG_TAG_POOL = [
    # ── Image Quality & Artifact Tags ──
    "blurry", "glitch", "jaggy_lines", "pixelated", "dithering", "artistic_error",
    # ── Anatomy & Structural Errors ──
    "fewer_digits", "bad_feet", "bad_anatomy", "deformed", "wrong_foot",
    "long_neck", "bad_perspective",
    # ── Color / Unfinished / Off-Style ──
    "monochrome", "greyscale", "sketch", "spot_color", "lineart",
    "sepia", "partially_colored", "tegaki", "oekaki",
    # ── Watermarks, Signatures, Logos & Text Clutter ──
    "signature", "artist_name", "twitter_username", "dated", "english_text",
    "watermark", "web_address", "patreon_username", "text_focus", "logo",
    "barcode", "sample_watermark", "qr_code",
    # ── Comics, Borders, Frames & Multi-View Clutter ──
    "comic", "multiple_views", "border", "speech_bubble", "letterboxed",
    "white_border", "reference_sheet", "black_border", "4koma", "split_screen", "collage",
]

NEGATIVE_STRESS_PROMPTS = [
    (
        "1girl, solo, looking_at_viewer, smile, blush, wavy_hair, blonde_hair, blue_eyes, "
        "hair_between_eyes, sidelocks, floating_hair, sun_hat, straw_hat, white_dress, sundress, "
        "flower_field, sunflower, grass, petals, outdoors, blue_sky, sunlight, backlighting, depth_of_field",
        "blurry, pixelated, bad_anatomy, bad_feet, bad_perspective, deformed, watermark, signature",
    ),
    (
        "1girl, solo, looking_at_viewer, smile, blush, short_hair, pink_hair, blue_eyes, "
        "school_uniform, serafuku, white_shirt, sailor_collar, pleated_skirt, cherry_blossoms, "
        "falling_petals, outdoors, blue_sky, sunlight, depth_of_field, cowboy_shot",
        "monochrome, greyscale, sketch, blurry, bad_anatomy, fewer_digits, watermark, signature",
    ),
    (
        "1girl, solo, looking_at_viewer, closed_mouth, head_tilt, long_hair, grey_hair, red_eyes, "
        "maid, maid_headdress, black_dress, white_apron, lace_trim, indoors, window, light_rays, depth_of_field",
        "monochrome, greyscale, blurry, pixelated, jaggy_lines, bad_anatomy, deformed, border, comic",
    ),
    (
        "1boy, solo, male_focus, looking_at_viewer, serious, short_hair, grey_hair, purple_eyes, "
        "military_uniform, peaked_cap, white_gloves, black_cape, sword, castle, indoors, dark_background",
        "blurry, sketch, lineart, monochrome, bad_anatomy, watermark, text_focus, border",
    ),
]


# ==============================================================================
# 2. DDP, Logging, Async HF Sync & Utility Helpers
# ==============================================================================

def setup_distributed() -> Tuple[int, int, int, bool, bool, torch.device]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, False, True, device
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    device = torch.device(f"cuda:{local_rank}")
    return rank, world_size, local_rank, True, (rank == 0), device


def cleanup_distributed(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def set_all_seeds(seed: int, rank: int = 0):
    s = int(seed) + int(rank) * 1009
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def get_ram_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def get_vram_gb() -> Tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.memory_allocated() / (1024 ** 3),
        torch.cuda.max_memory_allocated() / (1024 ** 3),
    )


def clean_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for prefix in ("_orig_mod.", "module."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        out[nk] = v
    return out


def atomic_torch_save(obj: Any, path: str):
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def parse_bucket_list(buckets_str: str) -> List[int]:
    bs = [int(x.strip()) for x in str(buckets_str).split(",") if x.strip()]
    assert len(bs) >= 1 and all(b in BUCKET_DIMS for b in bs), f"Invalid --buckets: {buckets_str}"
    return bs


def _hf_auth_headers(token: Optional[str] = None) -> Dict[str, str]:
    tok = token or os.environ.get("HF_TOKEN") or get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def direct_download_hf_dataset_file(repo_id: str, filename: str, local_path: str, token: Optional[str] = None):
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    headers = _hf_auth_headers(token)
    retry_wait = 2.0
    for attempt in range(8):
        tmp_p = local_path + ".tmp"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                with open(tmp_p, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_p, local_path)
            return
        except Exception as e:
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
            if attempt == 7:
                raise
            print(f"  [WARN] download retry ({filename}): {e} (wait {retry_wait:.0f}s)", flush=True)
            time.sleep(retry_wait)
            retry_wait = min(retry_wait * 2.0, 90.0)


class TeeLogger:
    def __init__(self, stream, log_path: str):
        self.stream = stream
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self.file = open(log_path, "a", encoding="utf-8", buffering=1)

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()


class AsyncHFUploader:
    """
    Non-blocking background HF uploader with snapshot isolation so overwriting
    scfm_latest.pt or logs on disk never corrupts an in-flight upload.
    """
    def __init__(self, repo_id: Optional[str], token: Optional[str], subdir: str, snap_dir: str):
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN") or get_token()
        self.subdir = (subdir or "").strip("/")
        self.snap_dir = snap_dir
        self.api = None
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.stop_evt = threading.Event()
        self._uploaded = 0
        self._errors = 0
        self.thread = None

        if self.repo_id and self.token:
            try:
                self.api = HfApi(token=self.token)
                self.api.create_repo(self.repo_id, repo_type="model", private=True, exist_ok=True)
                os.makedirs(snap_dir, exist_ok=True)
                self.thread = threading.Thread(target=self._worker, daemon=True)
                self.thread.start()
                dest = f"{self.repo_id}/{self.subdir}" if self.subdir else self.repo_id
                print(f"[HF] Async uploader connected -> {dest}", flush=True)
            except Exception as e:
                print(f"[WARN] HF upload disabled ({e})", flush=True)
                self.api = None

    def _remote(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self.subdir}/{clean}" if self.subdir else clean

    def _worker(self):
        while not self.stop_evt.is_set() or not self.q.empty():
            try:
                snap_path, rel_path, delete_snap = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if os.path.exists(snap_path):
                    remote = self._remote(rel_path)
                    self.api.upload_file(
                        path_or_fileobj=snap_path,
                        path_in_repo=remote,
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"scfm sync {os.path.basename(rel_path)}",
                    )
                    self._uploaded += 1
                    print(f"  [HF] Synced -> {remote}", flush=True)
            except Exception as e:
                self._errors += 1
                print(f"  [WARN] HF sync failed ({rel_path}): {e}", flush=True)
            finally:
                if delete_snap and os.path.exists(snap_path):
                    try:
                        os.remove(snap_path)
                    except OSError:
                        pass
                self.q.task_done()

    def submit(self, local_path: str, rel_path: str, snapshot: bool = False):
        if self.api is None or not os.path.exists(local_path):
            return
        send_path = local_path
        delete_snap = False
        if snapshot:
            send_path = os.path.join(self.snap_dir, f"snap_{time.time_ns()}_{os.path.basename(local_path)}")
            try:
                os.link(local_path, send_path)  # Zero-cost hardlink on same FS!
            except OSError:
                shutil.copy2(local_path, send_path)
            delete_snap = True
        try:
            self.q.put_nowait((send_path, rel_path, delete_snap))
        except queue.Full:
            if delete_snap and os.path.exists(send_path):
                try:
                    os.remove(send_path)
                except OSError:
                    pass
            print(f"  [WARN] HF queue full; skipped {rel_path}", flush=True)

    def pull_if_exists(self, rel_path: str, local_dest: str) -> bool:
        if self.api is None:
            return False
        remote = self._remote(rel_path)
        try:
            files = set(self.api.list_repo_files(self.repo_id, repo_type="model"))
            if remote not in files:
                return False
            print(f"[HF] Pulling remote resume checkpoint {remote} ...", flush=True)
            cached = hf_hub_download(repo_id=self.repo_id, filename=remote, repo_type="model", token=self.token)
            os.makedirs(os.path.dirname(os.path.abspath(local_dest)), exist_ok=True)
            shutil.copyfile(cached, local_dest)
            return True
        except Exception as e:
            print(f"[WARN] HF resume pull skipped ({e})", flush=True)
            return False

    def wait_and_close(self):
        if self.thread is None:
            return
        self.stop_evt.set()
        self.q.join()
        print(f"[HF] Finished async uploads ({self._uploaded} ok, {self._errors} err)", flush=True)


# ==============================================================================
# 3. Stats, Vocab, Model Loading & Shared Frozen TagEncoder
# ==============================================================================

def load_latent_stats(stats_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Pretraining latent_stats.pt not found: {stats_path}")
    raw = torch.load(stats_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        mean = raw["mean"].float().reshape(-1)
        std = raw["std"].float().reshape(-1)
    else:
        mean = raw[0].float().reshape(-1)
        std = raw[1].float().reshape(-1)
    assert mean.numel() == std.numel() == LATENT_CHANNELS
    return mean, std


def lookup_tag_id(tag: str, vocab: Dict[str, int]) -> Optional[int]:
    """Lookup normalized tag with automatic WD14 parenthesis-escaping fallback."""
    tid = vocab.get(tag)
    if tid is not None and tid >= 2:
        return int(tid)
    if "(" in tag or ")" in tag:
        esc = tag.replace(r"\(", "(").replace(r"\)", ")").replace("(", r"\(").replace(")", r"\)")
        tid = vocab.get(esc)
        if tid is not None and tid >= 2:
            return int(tid)
    return None


def caption_to_id_list(caption: str, vocab: Dict[str, int], max_tags: int = 96, drop_common_first: bool = True) -> List[int]:
    raw = [t.strip().lower().replace(" ", "_") for t in caption.split(",") if t.strip()]
    seen = set()
    ids: List[int] = []
    for t in raw:
        if t in seen:
            continue
        seen.add(t)
        tid = lookup_tag_id(t, vocab)
        if tid is not None:
            ids.append(tid)
    if not ids:
        return [1]
    if len(ids) > max_tags:
        if drop_common_first:
            ids.sort(reverse=True)
        ids = ids[:max_tags]
    return ids


def collate_tag_ids_aligned(tag_list: List[torch.Tensor]) -> torch.Tensor:
    seqs = []
    max_l = 1
    for t in tag_list:
        t1 = t.reshape(-1).long() if isinstance(t, torch.Tensor) else torch.tensor(list(t), dtype=torch.long)
        if t1.numel() == 0:
            t1 = torch.tensor([1], dtype=torch.long)
        max_l = max(max_l, int(t1.numel()))
        seqs.append(t1)
    max_l = ((max_l + 7) // 8) * 8  # Cutlass / SDPA multiple-of-8 alignment
    out = torch.zeros((len(seqs), max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : s.numel()] = s
    return out


def tokenize_tag_prompts(prompts: List[str], vocab: Dict[str, int], max_len: int = 96, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    rows = [torch.tensor(caption_to_id_list(p, vocab, max_len, True), dtype=torch.long) for p in prompts]
    return collate_tag_ids_aligned(rows).to(device)


def build_unet_config(scfg: SCFMConfig, ckpt: Dict[str, Any], vocab_size: int) -> Any:
    tcfg = ARCH_MOD.Config()
    ckpt_cfg = ckpt.get("config", None)
    if isinstance(ckpt_cfg, dict):
        for k, v in ckpt_cfg.items():
            if hasattr(tcfg, k):
                try:
                    setattr(tcfg, k, v)
                except Exception:
                    pass
    if hasattr(tcfg, "tag_vocab_path"):
        tcfg.tag_vocab_path = scfg.tag_vocab_path
    if hasattr(tcfg, "tag_init_path"):
        if os.path.exists(scfg.tag_init_path):
            tcfg.tag_init_path = scfg.tag_init_path
        else:
            # Valid dict format {"emb": zeros(V, tag_dim)} if train.py fallback is ever used
            dummy_p = "/tmp/scfm_dummy_tag_init.pt"
            tag_dim = getattr(tcfg, "tag_dim", 768)
            if not os.path.exists(dummy_p):
                torch.save({"emb": torch.zeros(vocab_size, tag_dim)}, dummy_p)
            tcfg.tag_init_path = dummy_p
    if hasattr(tcfg, "use_checkpoint"):
        tcfg.use_checkpoint = scfg.use_grad_ckpt
    if hasattr(tcfg, "dropout"):
        tcfg.dropout = 0.0
    return tcfg


def instantiate_unet_from_ckpt(
    tcfg: Any,
    ckpt: Dict[str, Any],
    vocab_size: int,
    device: torch.device,
    use_grad_ckpt: bool = False,
    strip_tag_encoder: bool = True,
    label: str = "UNet",
    is_main: bool = True,
) -> Tuple[nn.Module, Optional[nn.Module]]:
    """
    Instantiates UNet (supporting both train_finetune.UNet(cfg, vocab_size) and
    train.UNet(cfg)), loads model_state_dict + overlays ema_state_dict, and
    optionally detaches `tag_encoder` so only ONE shared frozen copy lives on GPU!
    """
    old_gc = getattr(tcfg, "use_checkpoint", False)
    if hasattr(tcfg, "use_checkpoint"):
        tcfg.use_checkpoint = use_grad_ckpt

    sig = inspect.signature(ARCH_MOD.UNet.__init__)
    if "vocab_size" in sig.parameters:
        model = ARCH_MOD.UNet(tcfg, vocab_size=vocab_size)
    else:
        model = ARCH_MOD.UNet(tcfg)

    if hasattr(tcfg, "use_checkpoint"):
        tcfg.use_checkpoint = old_gc

    model_sd = clean_state_dict(ckpt["model_state_dict"])
    model.load_state_dict(model_sd, strict=True)

    ema_sd_raw = ckpt.get("ema_state_dict", None)
    if ema_sd_raw is not None and len(ema_sd_raw) > 0:
        ema_sd = clean_state_dict(ema_sd_raw)
        _, unexpected = model.load_state_dict(ema_sd, strict=False)
        if unexpected:
            raise RuntimeError(f"[{label}] Unexpected EMA keys: {unexpected[:8]}")
        if is_main:
            step_val = ckpt.get("opt_step", ckpt.get("step", "?"))
            print(f"[OK] {label}: loaded model + {len(ema_sd)} EMA tensors (step={step_val})", flush=True)
    elif is_main:
        print(f"[WARN] {label}: no ema_state_dict; using raw model_state_dict", flush=True)

    extracted_te = None
    if strip_tag_encoder and getattr(model, "tag_encoder", None) is not None:
        extracted_te = model.tag_encoder
        model.tag_encoder = None

    return model.to(device), extracted_te


def cast_body_for_eval(model: nn.Module, use_amp: bool) -> nn.Module:
    if use_amp:
        model.half()
    else:
        model.float()
    model.eval()
    model.requires_grad_(False)
    return model


# ==============================================================================
# 4. 5-Bucket Curated Local Cache & Per-Bucket mmap Datasets
# ==============================================================================

def prepare_5bucket_local_cache(scfg: SCFMConfig, active_buckets: List[int], is_main: bool, is_ddp: bool):
    """
    Downloads 1..shards_per_bucket curated IID train shards per bucket + static
    val_bucket_0..4 + tags_aesthetic.jsonl + val_tags.jsonl into /tmp (Rank 0 only).
    """
    if is_main:
        os.makedirs(scfg.cache_dir, exist_ok=True)
        for stale in glob.glob(os.path.join(scfg.cache_dir, "*.tmp")):
            try:
                os.remove(stale)
            except OSError:
                pass

        token = scfg.hf_token or os.environ.get("HF_TOKEN") or get_token()
        api = HfApi(token=token)
        remote_files = set(api.list_repo_files(scfg.dataset_repo, repo_type="dataset"))

        needed_files: List[str] = ["tags_aesthetic.jsonl", "val_tags.jsonl"]
        for b in active_buckets:
            prefix = f"latent_bucket_{b}_shard_"
            mmaps = sorted(
                (f for f in remote_files if f.startswith(prefix) and f.endswith(".mmap")),
                key=lambda p: int(p.split("_shard_")[-1].split(".")[0]),
            )
            chosen = mmaps[: scfg.shards_per_bucket]
            if not chosen:
                raise RuntimeError(f"No train shards found for bucket {b} in {scfg.dataset_repo}")
            for mp in chosen:
                bp = mp[:-5] + ".bin"
                assert bp in remote_files, f"Missing {bp} in {scfg.dataset_repo}"
                needed_files.extend([mp, bp])

            v_mp, v_bp = f"val_bucket_{b}.mmap", f"val_bucket_{b}.bin"
            assert v_mp in remote_files and v_bp in remote_files, f"Missing val_bucket_{b} in {scfg.dataset_repo}"
            needed_files.extend([v_mp, v_bp])

        missing = [f for f in needed_files if not os.path.exists(os.path.join(scfg.cache_dir, f))]
        if missing:
            print(f"[DATA] Caching {len(missing)} curated 5-bucket file(s) from {scfg.dataset_repo} -> {scfg.cache_dir} ...", flush=True)
            for fn in missing:
                lp = os.path.join(scfg.cache_dir, fn)
                t0 = time.time()
                direct_download_hf_dataset_file(scfg.dataset_repo, fn, lp, token=token)
                sz_mb = os.path.getsize(lp) / (1024 ** 2)
                if sz_mb > 10.0:
                    print(f"  [DATA] Downloaded {fn} ({sz_mb:.0f} MB in {time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"[DATA] All {len(needed_files)} curated 5-bucket files already cached in {scfg.cache_dir}", flush=True)

    if is_ddp:
        dist.barrier()


def load_tags_for_shard_names(tags_file: str, wanted_shards: set) -> Dict[Tuple[str, int], str]:
    tags: Dict[Tuple[str, int], str] = {}
    with open(tags_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                sk = rec.get("shard")
                if sk in wanted_shards:
                    tags[(sk, int(rec["idx"]))] = rec.get("caption", "")
            except Exception:
                continue
    return tags


class BucketMmapDataset:
    """Fast zero-overhead mmap dataset for one aspect-ratio bucket."""
    def __init__(
        self,
        bucket: int,
        shard_pairs: List[Tuple[str, str, str]],  # (shard_key, bin_path, mmap_path)
        mean: torch.Tensor,
        std: torch.Tensor,
        tags: Dict[Tuple[str, int], str],
        vocab: Dict[str, int],
        max_tags: int = 96,
        drop_common_first: bool = True,
    ):
        self.bucket = bucket
        self.C, self.lh, self.lw = BUCKET_LATENT_SHAPES[bucket]
        self.mean = mean.float().view(self.C, 1, 1)
        self.std = std.float().clamp(min=1e-4).view(self.C, 1, 1)

        self.shards = []
        sizes = []
        for sk, bp, mp in shard_pairs:
            n = os.path.getsize(mp) // ENTRY_SIZE
            if n == 0:
                continue
            f_mm = open(mp, "rb")
            mm = mmap.mmap(f_mm.fileno(), 0, access=mmap.ACCESS_READ)
            f_bin = open(bp, "rb")
            bm = mmap.mmap(f_bin.fileno(), 0, access=mmap.ACCESS_READ)
            self.shards.append((sk, n, f_mm, mm, f_bin, bm))
            sizes.append(n)

        self.cum = np.cumsum([0] + sizes)
        self.total = int(self.cum[-1])

        all_ids = array.array("i")
        offsets = array.array("q", [0])
        for sk, n, *_ in self.shards:
            for li in range(n):
                cap = tags.get((sk, li), "")
                ids = caption_to_id_list(cap, vocab, max_tags=max_tags, drop_common_first=drop_common_first)
                all_ids.extend(ids)
                offsets.append(len(all_ids))

        self.flat_tag_ids = torch.from_numpy(np.frombuffer(all_ids, dtype=np.int32).copy())
        self.tag_offsets = torch.from_numpy(np.frombuffer(offsets, dtype=np.int64).copy())
        del all_ids, offsets

    def __len__(self) -> int:
        return self.total

    def get_tag_ids(self, gidx: int) -> torch.Tensor:
        st = int(self.tag_offsets[gidx])
        en = int(self.tag_offsets[gidx + 1])
        return self.flat_tag_ids[st:en].long()

    def get_item(self, gidx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        si = int(np.searchsorted(self.cum, gidx, side="right") - 1)
        base = int(self.cum[si])
        li = int(gidx - base)
        _, n, _, mm, _, bm = self.shards[si]
        off = li * ENTRY_SIZE
        offset, length, _, _, _, _ = struct.unpack(ENTRY_FMT, mm[off : off + ENTRY_SIZE])
        arr = np.frombuffer(bm[offset : offset + length], dtype=np.uint16).copy()
        z = torch.from_numpy(arr).view(torch.bfloat16).float().view(self.C, self.lh, self.lw)
        z = (z - self.mean) / self.std
        return z, self.get_tag_ids(gidx)

    def close(self):
        for _, _, f_mm, mm, f_bin, bm in self.shards:
            try:
                mm.close(); f_mm.close()
                bm.close(); f_bin.close()
            except Exception:
                pass
        self.shards.clear()


def build_5bucket_datasets(
    scfg: SCFMConfig,
    active_buckets: List[int],
    mean: torch.Tensor,
    std: torch.Tensor,
    vocab: Dict[str, int],
    is_main: bool,
) -> Tuple[Dict[int, BucketMmapDataset], Dict[int, BucketMmapDataset]]:
    train_pairs_by_b: Dict[int, List[Tuple[str, str, str]]] = {}
    val_pairs_by_b: Dict[int, List[Tuple[str, str, str]]] = {}
    wanted_train_shards = set()
    wanted_val_shards = set()

    for b in active_buckets:
        mmaps = sorted(
            glob.glob(os.path.join(scfg.cache_dir, f"latent_bucket_{b}_shard_*.mmap")),
            key=lambda p: int(os.path.basename(p).split("_shard_")[-1].split(".")[0]),
        )[: scfg.shards_per_bucket]
        t_pairs = []
        for mp in mmaps:
            bp = mp[:-5] + ".bin"
            sk = os.path.basename(mp)[:-5]
            if sk.startswith("latent_"):
                sk = sk[len("latent_"):]
            t_pairs.append((sk, bp, mp))
            wanted_train_shards.add(sk)
        train_pairs_by_b[b] = t_pairs

        v_mp = os.path.join(scfg.cache_dir, f"val_bucket_{b}.mmap")
        v_bp = os.path.join(scfg.cache_dir, f"val_bucket_{b}.bin")
        vk = f"val_bucket_{b}"
        val_pairs_by_b[b] = [(vk, v_bp, v_mp)]
        wanted_val_shards.add(vk)

    tr_tags = load_tags_for_shard_names(os.path.join(scfg.cache_dir, "tags_aesthetic.jsonl"), wanted_train_shards)
    vl_tags = load_tags_for_shard_names(os.path.join(scfg.cache_dir, "val_tags.jsonl"), wanted_val_shards)

    train_ds: Dict[int, BucketMmapDataset] = {}
    val_ds: Dict[int, BucketMmapDataset] = {}
    for b in active_buckets:
        train_ds[b] = BucketMmapDataset(
            b, train_pairs_by_b[b], mean, std, tr_tags, vocab,
            max_tags=scfg.max_tags, drop_common_first=scfg.drop_common_first,
        )
        val_ds[b] = BucketMmapDataset(
            b, val_pairs_by_b[b], mean, std, vl_tags, vocab,
            max_tags=scfg.max_tags, drop_common_first=scfg.drop_common_first,
        )
        if is_main:
            print(
                f"  [DATA] b{b} {BUCKET_NAMES[b]}: train={len(train_ds[b]):,} | val={len(val_ds[b]):,} | shape={BUCKET_LATENT_SHAPES[b]}",
                flush=True,
            )

    del tr_tags, vl_tags
    gc.collect()
    return train_ds, val_ds


class RankShardedBucketCursor:
    """Disjoint per-rank infinite shuffled index stream for one bucket."""
    def __init__(self, total_n: int, rank: int, world_size: int, seed: int):
        base_perm = np.random.default_rng(seed).permutation(total_n)
        self.my_indices = base_perm[rank::world_size].copy()
        self.rng = np.random.default_rng(seed + 7919 * (rank + 1))
        self.rng.shuffle(self.my_indices)
        self.ptr = 0

    def next_indices(self, count: int) -> List[int]:
        out = []
        while len(out) < count:
            if self.ptr >= len(self.my_indices):
                self.rng.shuffle(self.my_indices)
                self.ptr = 0
            take = min(count - len(out), len(self.my_indices) - self.ptr)
            out.extend(self.my_indices[self.ptr : self.ptr + take].tolist())
            self.ptr += take
        return out


# ==============================================================================
# 5. VAE Decoder & Crisp 5-Bucket Aspect-Preserving Visual Grid
# ==============================================================================

class SafeVAEDecoder:
    """TAEF1 decoder kept on CPU between evaluations (0 GPU VRAM during training)."""
    def __init__(self, scfg: SCFMConfig, mean: torch.Tensor, std: torch.Tensor):
        self.scfg = scfg
        self.mean = mean.float().view(1, -1, 1, 1)
        self.std = std.float().view(1, -1, 1, 1)
        self.vae = None
        self.disabled = False

    def _ensure_loaded(self):
        if self.vae is not None or self.disabled:
            return
        try:
            from diffusers import AutoencoderKL, AutoencoderTiny
            vae_id = self.scfg.vae_model_id or "madebyollin/taef1"
            kwargs: Dict[str, Any] = {"torch_dtype": torch.float16, "low_cpu_mem_usage": False}
            tok = self.scfg.hf_token or os.environ.get("HF_TOKEN") or get_token()
            if tok:
                kwargs["token"] = tok
            vae_cls = AutoencoderTiny if "tae" in vae_id.lower() else AutoencoderKL
            try:
                self.vae = vae_cls.from_pretrained(vae_id, subfolder="vae", **kwargs)
            except Exception:
                self.vae = vae_cls.from_pretrained(vae_id, **kwargs)
            self.vae.eval().requires_grad_(False)
        except Exception as e:
            print(f"[WARN] VAE unavailable ({e}); skipping PNG previews.", flush=True)
            self.disabled = True

    @torch.no_grad()
    def decode_to_pil(self, latents_norm: torch.Tensor, device: torch.device, batch_size: int = 4) -> Optional[List[Image.Image]]:
        self._ensure_loaded()
        if self.vae is None:
            return None
        self.vae.to(device)
        m = self.mean.to(device)
        s = self.std.to(device)
        imgs: List[Image.Image] = []
        try:
            for i in range(0, latents_norm.shape[0], batch_size):
                z = latents_norm[i : i + batch_size].float().to(device) * s + m
                z = z - (FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR)
                dec = self.vae.decode(z.to(self.vae.dtype)).sample.float()
                dec = (dec / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0
                for arr in dec.permute(0, 2, 3, 1).round().to(torch.uint8).cpu().numpy():
                    imgs.append(Image.fromarray(arr))
            return imgs
        finally:
            self.vae.to("cpu")
            torch.cuda.empty_cache()


def _load_font(size: int = 16):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_5bucket_sheet(
    rows_by_bucket: List[Tuple[str, List[Image.Image]]],
    title: str,
    tile_max_side: int = 280,
) -> Image.Image:
    """Renders 1 row per bucket with aspect-ratio-preserving thumbnails & dark labels."""
    pad = 8
    title_h = 38
    row_lbl_h = 26
    n_cols = max(len(imgs) for _, imgs in rows_by_bucket)

    scaled_rows = []
    max_row_w = 0
    for lbl, imgs in rows_by_bucket:
        thumbs = []
        for im in imgs:
            t = im.copy()
            t.thumbnail((tile_max_side, tile_max_side), Image.Resampling.LANCZOS)
            thumbs.append(t)
        rh = max(t.height for t in thumbs)
        rw = pad + sum(t.width + pad for t in thumbs)
        max_row_w = max(max_row_w, rw)
        scaled_rows.append((lbl, thumbs, rh))

    W_tot = max(max_row_w, 600)
    H_tot = title_h + pad + sum(row_lbl_h + rh + pad for _, _, rh in scaled_rows)

    canvas = Image.new("RGB", (W_tot, H_tot), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_row = _load_font(15)

    draw.rectangle([0, 0, W_tot, title_h], fill=(32, 36, 46))
    draw.text((10, 9), title, fill=(240, 244, 250), font=f_title)

    y = title_h + pad
    for lbl, thumbs, rh in scaled_rows:
        draw.rectangle([pad, y, W_tot - pad, y + row_lbl_h], fill=(36, 42, 54))
        draw.text((pad + 8, y + 5), lbl, fill=(180, 225, 255), font=f_row)
        y += row_lbl_h + 2
        x = pad
        for t in thumbs:
            oy = y + (rh - t.height) // 2
            canvas.paste(t, (x, oy))
            x += t.width + pad
        y += rh + pad

    return canvas


# ==============================================================================
# 6. Core SCFM Algorithm 2 Components (Forward Convention: 0=noise -> 1=data)
# ==============================================================================

class DualEMA:
    """SCFM Algorithm 2 Fast-Slow Dual EMA (FP32 master shadows, UNet body only)."""
    def __init__(self, student: nn.Module, mu_fast: float = 0.97, mu_slow: float = 0.995):
        self.mu_fast = mu_fast
        self.mu_slow = mu_slow
        self.fast_shadow: Dict[str, torch.Tensor] = {}
        self.slow_shadow: Dict[str, torch.Tensor] = {}
        for name, param in student.named_parameters():
            if param.requires_grad:
                p32 = param.detach().float().clone()
                self.fast_shadow[name] = p32
                self.slow_shadow[name] = p32.clone()

    @torch.no_grad()
    def update(self, student: nn.Module):
        a_fast = 1.0 - self.mu_fast
        a_slow = 1.0 - self.mu_slow
        for name, param in student.named_parameters():
            if param.requires_grad and name in self.fast_shadow:
                p32 = param.detach().float()
                self.fast_shadow[name].mul_(self.mu_fast).add_(p32, alpha=a_fast)
                self.slow_shadow[name].mul_(self.mu_slow).add_(p32, alpha=a_slow)

    @torch.no_grad()
    def sync_to(self, eval_model: nn.Module, which: str = "slow"):
        shadow = self.fast_shadow if which == "fast" else self.slow_shadow
        for name, param in eval_model.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(dtype=param.dtype, device=param.device))

    @torch.no_grad()
    def relative_drift_from(self, teacher: nn.Module, which: str = "slow") -> float:
        shadow = self.fast_shadow if which == "fast" else self.slow_shadow
        diff_sq, ref_sq = 0.0, 0.0
        for name, t_param in teacher.named_parameters():
            if name in shadow:
                t32 = t_param.detach().float()
                d = shadow[name] - t32
                diff_sq += float(d.pow(2).sum().item())
                ref_sq += float(t32.pow(2).sum().item())
        return math.sqrt(diff_sq / max(ref_sq, 1e-12))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mu_fast": self.mu_fast,
            "mu_slow": self.mu_slow,
            "fast_shadow": {k: v.cpu() for k, v in self.fast_shadow.items()},
            "slow_shadow": {k: v.cpu() for k, v in self.slow_shadow.items()},
        }

    def load_state_dict(self, sd: Dict[str, Any], device: torch.device):
        self.mu_fast = float(sd.get("mu_fast", self.mu_fast))
        self.mu_slow = float(sd.get("mu_slow", self.mu_slow))
        self.fast_shadow = {k: v.to(device=device, dtype=torch.float32) for k, v in sd["fast_shadow"].items()}
        self.slow_shadow = {k: v.to(device=device, dtype=torch.float32) for k, v in sd["slow_shadow"].items()}


class SCFMGridSampler:
    """Samples 0 <= tau1 < tau2 < tau3 <= 1 on shifted grid L_n with .round().long() t-index."""
    def __init__(
        self,
        n_grid: int = 32,
        max_skip: int = 4,
        shift_min: float = 1.5,
        shift_max: float = 3.0,
        teacher_ratio: float = 0.40,
        T: int = 1000,
    ):
        assert (n_grid & (n_grid - 1)) == 0 and n_grid >= 8
        assert 2 <= max_skip <= n_grid // 2
        self.n = n_grid
        self.shift_min = shift_min
        self.shift_max = shift_max
        self.teacher_ratio = teacher_ratio
        self.T = T
        self.self_skips = []
        m = 2
        while m <= max_skip:
            self.self_skips.append(m)
            m *= 2
        self.u_base = torch.linspace(0.0, 1.0, n_grid + 1, dtype=torch.float64)

    def sample_batch_triplets(self, B: int, device: torch.device):
        s = random.uniform(self.shift_min, self.shift_max)
        u = self.u_base
        t_grid = (u / (s - (s - 1.0) * u)).to(dtype=torch.float32, device=device)
        k = max(1, min(B - 1, int(round(B * self.teacher_ratio))))

        idx1 = torch.empty(B, dtype=torch.long, device=device)
        idx2 = torch.empty(B, dtype=torch.long, device=device)
        idx3 = torch.empty(B, dtype=torch.long, device=device)
        skips = torch.empty(B, dtype=torch.long, device=device)

        i_t = torch.randint(0, self.n - 1, (k,), device=device)
        idx1[:k], idx2[:k], idx3[:k], skips[:k] = i_t, i_t + 1, i_t + 2, 1

        for b in range(k, B):
            m = random.choice(self.self_skips)
            i_s = random.randint(0, self.n - 2 * m)
            idx1[b], idx2[b], idx3[b], skips[b] = i_s, i_s + m, i_s + 2 * m, m

        tau1, tau2, tau3 = t_grid[idx1], t_grid[idx2], t_grid[idx3]
        t1_int = (tau1 * self.T).round().long().clamp(0, self.T - 1)
        t2_int = (tau2 * self.T).round().long().clamp(0, self.T - 1)
        d1 = (tau2 - tau1).view(B, 1, 1, 1)
        d2 = (tau3 - tau2).view(B, 1, 1, 1)
        return k, s, tau1, tau2, tau3, t1_int, t2_int, d1, d2, skips


def predict_cfg_velocity(
    model: nn.Module,
    x: torch.Tensor,
    t_int: torch.Tensor,
    text_emb: torch.Tensor,
    text_mask: Optional[torch.Tensor],
    uncond_emb: torch.Tensor,
    uncond_mask: Optional[torch.Tensor],
    cfg_scale: torch.Tensor,
    use_amp: bool = True,
) -> torch.Tensor:
    x_in = torch.cat([x, x], dim=0)
    t_in = torch.cat([t_int, t_int], dim=0)
    ctx_in = torch.cat([uncond_emb, text_emb], dim=0)
    mask_in = torch.cat([uncond_mask, text_mask], dim=0) if text_mask is not None else None
    with autocast("cuda", dtype=torch.float16, enabled=use_amp):
        v_all = model(x_in, t_in, ctx_in, mask_in)
    v_uncond, v_cond = v_all.float().chunk(2, dim=0)
    w = cfg_scale.view(-1, 1, 1, 1).float()
    return v_uncond + w * (v_cond - v_uncond)


def compute_latent_hf_energy(z: torch.Tensor) -> float:
    """2D discrete Laplacian RMS energy — detects L2 mean-averaging blur directly in latent space."""
    zf = z.float()
    lap = (
        4.0 * zf[..., 1:-1, 1:-1]
        - zf[..., :-2, 1:-1]
        - zf[..., 2:, 1:-1]
        - zf[..., 1:-1, :-2]
        - zf[..., 1:-1, 2:]
    )
    return float(lap.pow(2).mean().sqrt().item())


@torch.no_grad()
def scfm_sample_euler(
    model: nn.Module,
    tag_encoder: nn.Module,
    pos_tag_ids: torch.Tensor,
    num_steps: int,
    latent_shape: Tuple[int, int, int],
    device: torch.device,
    cfg_scale: float = 4.5,
    time_shift: float = 1.5,
    last_step_cfg: Optional[float] = None,
    neg_tag_ids: Optional[torch.Tensor] = None,
    init_noise: Optional[torch.Tensor] = None,
    seed: int = 10000,
    use_amp: bool = True,
    batch_size: int = 8,
    per_sample_cfg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Forward-convention (0=noise -> 1=data) shifted Euler sampler with Path A CFG."""
    model.eval()
    tag_encoder.eval()
    N = pos_tag_ids.shape[0]
    C, H, W = latent_shape

    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t_grid = (u / (time_shift - (time_shift - 1.0) * u)).float()

    if init_noise is None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_noise = torch.randn((N, C, H, W), generator=gen, dtype=torch.float32)

    if neg_tag_ids is None:
        neg_tag_ids = torch.zeros_like(pos_tag_ids)
        neg_tag_ids[:, 0] = 1

    target_len = ((max(pos_tag_ids.shape[1], neg_tag_ids.shape[1]) + 7) // 8) * 8
    if pos_tag_ids.shape[1] < target_len:
        pad = torch.zeros((N, target_len - pos_tag_ids.shape[1]), dtype=torch.long, device=pos_tag_ids.device)
        pos_tag_ids = torch.cat([pos_tag_ids, pad], dim=1)
    if neg_tag_ids.shape[1] < target_len:
        pad = torch.zeros((N, target_len - neg_tag_ids.shape[1]), dtype=torch.long, device=neg_tag_ids.device)
        neg_tag_ids = torch.cat([neg_tag_ids, pad], dim=1)

    outputs = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        B = end - start
        x = init_noise[start:end].to(device=device, dtype=torch.float32).clone()
        pos_b = pos_tag_ids[start:end].to(device)
        neg_b = neg_tag_ids[start:end].to(device)

        with autocast("cuda", enabled=False):
            pos_emb, pos_mask = tag_encoder(pos_b)
            neg_emb, neg_mask = tag_encoder(neg_b)

        base_w = (
            per_sample_cfg[start:end].to(device=device, dtype=torch.float32)
            if per_sample_cfg is not None
            else torch.full((B,), float(cfg_scale), device=device, dtype=torch.float32)
        )

        for j in range(num_steps):
            t_curr = float(t_grid[j].item())
            dt = float((t_grid[j + 1] - t_grid[j]).item())
            t_int = torch.full((B,), min(max(int(round(t_curr * 1000)), 0), 999), device=device, dtype=torch.long)

            if last_step_cfg is not None and last_step_cfg > 0.0 and j == num_steps - 1 and per_sample_cfg is None:
                w_vec = torch.full((B,), float(last_step_cfg), device=device, dtype=torch.float32)
            else:
                w_vec = base_w

            v = predict_cfg_velocity(model, x, t_int, pos_emb, pos_mask, neg_emb, neg_mask, w_vec, use_amp=use_amp)
            x = x + dt * v

        outputs.append(x.cpu())

    return torch.cat(outputs, dim=0)


# ==============================================================================
# 7. Full 5-Bucket DDP SCFM Trainer
# ==============================================================================

class SCFMTrainer:
    def __init__(self, scfg: SCFMConfig, rank: int, world_size: int, local_rank: int, is_ddp: bool, is_main: bool, device: torch.device):
        self.scfg = scfg
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_ddp = is_ddp
        self.is_main = is_main
        self.device = device
        self.active_buckets = parse_bucket_list(scfg.buckets)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if self.is_main:
            os.makedirs(scfg.output_dir, exist_ok=True)
            os.makedirs(os.path.join(scfg.output_dir, "samples"), exist_ok=True)
            os.makedirs(os.path.join(scfg.output_dir, "ckpts"), exist_ok=True)
            os.makedirs(scfg.ckpt_dir, exist_ok=True)
        if self.is_ddp:
            dist.barrier()

        self.metrics_path = os.path.join(scfg.output_dir, "scfm_metrics.jsonl")
        self.log_path = os.path.join(scfg.output_dir, "scfm_train.log")
        self.hf = (
            AsyncHFUploader(
                scfg.hf_repo_id, scfg.hf_token, scfg.hf_subdir,
                snap_dir=os.path.join(scfg.ckpt_dir, "_hf_snaps"),
            )
            if self.is_main
            else None
        )

        if self.is_main:
            cfg_json = os.path.join(scfg.output_dir, "scfm_config.json")
            with open(cfg_json, "w") as f:
                json.dump({**asdict(scfg), "hf_token": None}, f, indent=2)
            self.hf.submit(cfg_json, "scfm_config.json", snapshot=True)

        # ── 1. Stats & Vocab ──
        self.mean, self.std = load_latent_stats(scfg.latent_stats_path)
        with open(scfg.tag_vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        self.neg_tag_ids_pool: List[int] = [
            tid for t in COMMON_NEG_TAG_POOL
            for tid in [lookup_tag_id(t, self.vocab)]
            if tid is not None
        ]
        if self.is_main:
            eff_bs = scfg.batch_size * world_size * scfg.accumulation_steps
            print(
                f"[INIT] 5-Bucket SCFM v2 | world={world_size} | {torch.cuda.get_device_name(local_rank)} | "
                f"buckets={self.active_buckets} | eff_batch={scfg.batch_size}x{world_size}x{scfg.accumulation_steps}={eff_bs}",
                flush=True,
            )
            print(
                f"[INIT] Vocab={len(self.vocab):,} | neg_pool={len(self.neg_tag_ids_pool)}/{len(COMMON_NEG_TAG_POOL)} | "
                f"cfg=[{scfg.cfg_train_min},{scfg.cfg_train_max}] | anchor_w1={scfg.anchor_w1_prob:.2f} | "
                f"huber={scfg.use_pseudo_huber}(c={scfg.huber_c}) | mu=({scfg.mu_fast},{scfg.mu_slow})",
                flush=True,
            )

        # ── 2. Load Pretrained Aesthetic 5-Bucket Teacher ──
        if self.is_main:
            print(f"[INIT] Loading teacher checkpoint: {scfg.teacher_ckpt}", flush=True)
        teacher_ckpt = torch.load(scfg.teacher_ckpt, map_location="cpu", weights_only=False)
        self.tcfg = build_unet_config(scfg, teacher_ckpt, len(self.vocab))

        # ── 3. Instantiate 4 UNet Bodies + 1 Shared Frozen FP32 TagEncoder ──
        self.teacher, shared_te = instantiate_unet_from_ckpt(
            self.tcfg, teacher_ckpt, len(self.vocab), self.device,
            use_grad_ckpt=False, strip_tag_encoder=True, label="Teacher (frozen)", is_main=self.is_main,
        )
        self.teacher = cast_body_for_eval(self.teacher, scfg.use_amp)

        assert shared_te is not None, "Checkpoint UNet missing tag_encoder!"
        self.tag_encoder = shared_te.to(device=self.device, dtype=torch.float32).eval()
        self.tag_encoder.requires_grad_(False)

        self.ema_fast_net, _ = instantiate_unet_from_ckpt(
            self.tcfg, teacher_ckpt, len(self.vocab), self.device,
            use_grad_ckpt=False, strip_tag_encoder=True, label="Fast-EMA", is_main=False,
        )
        self.ema_fast_net = cast_body_for_eval(self.ema_fast_net, scfg.use_amp)

        self.ema_slow_net, _ = instantiate_unet_from_ckpt(
            self.tcfg, teacher_ckpt, len(self.vocab), self.device,
            use_grad_ckpt=False, strip_tag_encoder=True, label="Slow-EMA", is_main=False,
        )
        self.ema_slow_net = cast_body_for_eval(self.ema_slow_net, scfg.use_amp)

        self.student, _ = instantiate_unet_from_ckpt(
            self.tcfg, teacher_ckpt, len(self.vocab), self.device,
            use_grad_ckpt=scfg.use_grad_ckpt, strip_tag_encoder=True, label="Student (trainable)", is_main=False,
        )
        self.student = self.student.float()

        del teacher_ckpt
        gc.collect()

        self.trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        if self.is_ddp:
            self.ddp_student: nn.Module = DDP(
                self.student,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
        else:
            self.ddp_student = self.student

        if self.is_main:
            n_tr = sum(p.numel() for p in self.trainable_params)
            n_te = sum(p.numel() for p in self.tag_encoder.parameters())
            print(f"[INIT] Student UNet body={n_tr/1e6:.2f}M (trainable) | Shared TagEncoder={n_te/1e6:.2f}M (1x frozen FP32)", flush=True)

        # ── 4. Dual EMA, Optimizer, Scheduler, Scaler ──
        self.dual_ema = DualEMA(self.student, mu_fast=scfg.mu_fast, mu_slow=scfg.mu_slow)
        if scfg.use_8bit_adam and HAS_BNB:
            self.opt = bnb.optim.AdamW8bit(
                self.trainable_params, lr=scfg.lr,
                betas=(scfg.adam_beta1, scfg.adam_beta2), weight_decay=scfg.weight_decay,
            )
        else:
            self.opt = torch.optim.AdamW(
                self.trainable_params, lr=scfg.lr,
                betas=(scfg.adam_beta1, scfg.adam_beta2), weight_decay=scfg.weight_decay,
            )
        self.lr_sched = self._build_lr_scheduler()
        self.scaler = GradScaler("cuda", enabled=scfg.use_amp)
        self.grid_sampler = SCFMGridSampler(
            n_grid=scfg.n_grid, max_skip=scfg.max_skip,
            shift_min=scfg.shift_min, shift_max=scfg.shift_max,
            teacher_ratio=scfg.teacher_ratio,
        )

        # ── 5. 5-Bucket Curated Data + Cursors + Static Val Sets ──
        prepare_5bucket_local_cache(scfg, self.active_buckets, self.is_main, self.is_ddp)
        self.train_ds, self.val_ds = build_5bucket_datasets(
            scfg, self.active_buckets, self.mean, self.std, self.vocab, self.is_main,
        )
        self.cursors: Dict[int, RankShardedBucketCursor] = {
            b: RankShardedBucketCursor(len(self.train_ds[b]), rank, world_size, seed=scfg.seed + b * 997)
            for b in self.active_buckets
        }

        # Prepare fixed per-bucket validation prompts & noise
        self.val_eval_ids: Dict[int, torch.Tensor] = {}
        self.val_eval_noise: Dict[int, torch.Tensor] = {}
        n_val_b = 4 if scfg.mode == "smoke_test" else scfg.val_eval_per_bucket
        for b in self.active_buckets:
            nv = min(n_val_b, len(self.val_ds[b]))
            tids = [self.val_ds[b].get_tag_ids(i) for i in range(nv)]
            self.val_eval_ids[b] = collate_tag_ids_aligned(tids)
            gen = torch.Generator(device="cpu").manual_seed(99001 + b * 101)
            self.val_eval_noise[b] = torch.randn((nv, *BUCKET_LATENT_SHAPES[b]), generator=gen, dtype=torch.float32)

        # Visual cross-bucket prompts & fixed noise (Rank 0)
        self.vis_prompt_ids = tokenize_tag_prompts(SHARED_VIS_PROMPTS, self.vocab, max_len=scfg.max_tags, device=self.device)
        self.vis_noise: Dict[int, torch.Tensor] = {}
        for b in self.active_buckets:
            gen_v = torch.Generator(device="cpu").manual_seed(202601 + b * 37)
            self.vis_noise[b] = torch.randn((len(SHARED_VIS_PROMPTS), *BUCKET_LATENT_SHAPES[b]), generator=gen_v, dtype=torch.float32)

        self.vae_decoder = SafeVAEDecoder(scfg, self.mean, self.std) if self.is_main else None

        # ── 6. Tracking State & Resume ──
        self.opt_step = 0
        self.micro_step = 0
        self.skipped_opt_steps = 0
        self.best_score4 = -1e9
        self.best_score8 = -1e9
        self.teacher_ref_latents: Dict[int, torch.Tensor] = {}
        self.teacher_trajs: Dict[int, Optional[Dict[str, Any]]] = {b: None for b in self.active_buckets}
        self._stop_requested = False

        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

        self._maybe_resume()

        v_alloc, v_peak = get_vram_gb()
        if self.is_main:
            print(f"[INIT] Ready | opt_step={self.opt_step} | VRAM={v_alloc:.2f}/{v_peak:.2f}GB | RAM={get_ram_gb():.2f}GB", flush=True)

    def _handle_signal(self, signum, frame):
        if self.is_main:
            print(f"\n[SIGNAL] Caught signal {signum}; saving cleanly after current opt step...", flush=True)
        self._stop_requested = True

    def _build_lr_scheduler(self):
        scfg = self.scfg
        warmup = max(1, scfg.warmup_opt_steps)
        total = max(warmup + 1, scfg.max_opt_steps)
        min_ratio = scfg.lr_min / max(scfg.lr, 1e-12)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            if scfg.lr_schedule == "constant":
                return 1.0
            progress = min(1.0, float(step - warmup) / float(total - warmup))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)

    def _maybe_resume(self):
        res = self.scfg.resume
        if res is None or str(res).lower() == "none":
            return

        ckpt_path = None
        if self.is_main:
            if str(res).lower() == "auto":
                local_latest = os.path.join(self.scfg.ckpt_dir, "scfm_latest.pt")
                if not os.path.exists(local_latest) and self.hf is not None:
                    self.hf.pull_if_exists("ckpts/scfm_latest.pt", local_latest)
                if os.path.exists(local_latest):
                    ckpt_path = local_latest
            elif os.path.exists(res):
                ckpt_path = res

        if self.is_ddp:
            obj = [ckpt_path]
            dist.broadcast_object_list(obj, src=0)
            ckpt_path = obj[0]
            dist.barrier()

        if ckpt_path is None:
            if self.is_main:
                print("[RESUME] Starting fresh from opt_step=0.", flush=True)
            return

        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        stu_sd = {k: v for k, v in clean_state_dict(sd["student_state_dict"]).items() if not k.startswith("tag_encoder.")}
        self.student.load_state_dict(stu_sd, strict=True)
        self.dual_ema.load_state_dict(sd["dual_ema"], device=self.device)
        self.dual_ema.sync_to(self.ema_fast_net, "fast")
        self.dual_ema.sync_to(self.ema_slow_net, "slow")
        self.opt.load_state_dict(sd["optimizer_state_dict"])
        self.lr_sched.load_state_dict(sd["lr_sched_state_dict"])
        if sd.get("scaler_state_dict") is not None and self.scfg.use_amp:
            self.scaler.load_state_dict(sd["scaler_state_dict"])
        self.opt_step = int(sd.get("opt_step", 0))
        self.micro_step = int(sd.get("micro_step", self.opt_step * self.scfg.accumulation_steps))
        self.skipped_opt_steps = int(sd.get("skipped_opt_steps", 0))
        self.best_score4 = float(sd.get("best_score4", -1e9))
        self.best_score8 = float(sd.get("best_score8", -1e9))

        # Re-seed per rank from resumed step so ranks remain decorrelated
        set_all_seeds(self.scfg.seed + self.opt_step * 17, rank=self.rank)
        if self.is_main:
            print(f"[RESUME] Loaded {ckpt_path} @ opt_step={self.opt_step} (best4={self.best_score4:.4f}, best8={self.best_score8:.4f})", flush=True)

    def _build_uncond_ids(self, tag_ids: torch.Tensor) -> torch.Tensor:
        B, L = tag_ids.shape
        uncond = torch.zeros((B, L), dtype=torch.long, device="cpu")
        uncond[:, 0] = 1
        if self.scfg.neg_prompt_prob > 0.0 and len(self.neg_tag_ids_pool) >= self.scfg.neg_tags_min:
            pos_cpu = tag_ids.detach().cpu()
            for b in range(B):
                if random.random() < self.scfg.neg_prompt_prob:
                    pos_set = set(pos_cpu[b].tolist())
                    avail = [tid for tid in self.neg_tag_ids_pool if tid not in pos_set]
                    max_k = min(self.scfg.neg_tags_max, L, len(avail))
                    min_k = min(self.scfg.neg_tags_min, max_k)
                    if max_k >= 1:
                        k_neg = random.randint(min_k, max_k)
                        uncond[b, :k_neg] = torch.tensor(random.sample(avail, k_neg), dtype=torch.long)
        return uncond.to(tag_ids.device, non_blocking=True)

    @torch.no_grad()
    def _ensure_teacher_golden_references(self):
        """Distributed 50-step Teacher reference generation across all 5 buckets + Step-0 visual sheet."""
        for b in self.active_buckets:
            n_v = self.val_eval_ids[b].shape[0]
            ref_path = os.path.join(self.scfg.cache_dir, f"teacher_ref_b{b}_{n_v}.pt")
            if not os.path.exists(ref_path):
                # Shard generation across ranks -> ~2x faster!
                t0 = time.time()
                my_idx = list(range(self.rank, n_v, self.world_size))
                if my_idx:
                    sub_ids = self.val_eval_ids[b][my_idx]
                    sub_noise = self.val_eval_noise[b][my_idx]
                    sub_lats = scfm_sample_euler(
                        self.teacher, self.tag_encoder, sub_ids, num_steps=50,
                        latent_shape=BUCKET_LATENT_SHAPES[b], device=self.device,
                        cfg_scale=self.scfg.infer_cfg_scale, time_shift=self.scfg.teacher_shift,
                        init_noise=sub_noise, use_amp=self.scfg.use_amp, batch_size=8,
                    )
                else:
                    sub_lats = torch.empty((0, *BUCKET_LATENT_SHAPES[b]), dtype=torch.float32)

                part_p = os.path.join(self.scfg.cache_dir, f"_ref_part_b{b}_r{self.rank}.pt")
                atomic_torch_save({"idx": my_idx, "lats": sub_lats}, part_p)
                if self.is_ddp:
                    dist.barrier()

                if self.is_main:
                    full_ref = torch.empty((n_v, *BUCKET_LATENT_SHAPES[b]), dtype=torch.float32)
                    for r in range(self.world_size):
                        pp = os.path.join(self.scfg.cache_dir, f"_ref_part_b{b}_r{r}.pt")
                        d = torch.load(pp, map_location="cpu", weights_only=False)
                        for pos, g_i in enumerate(d["idx"]):
                            full_ref[g_i] = d["lats"][pos]
                        try:
                            os.remove(pp)
                        except OSError:
                            pass
                    atomic_torch_save(full_ref, ref_path)
                    print(f"[REF] Generated 50-step Teacher ref b{b} ({n_v} imgs in {time.time() - t0:.1f}s)", flush=True)
                if self.is_ddp:
                    dist.barrier()

            self.teacher_ref_latents[b] = torch.load(ref_path, map_location="cpu", weights_only=False).float()

        # Render Step-0 5-bucket baseline sheet on Rank 0 once
        base50_png = os.path.join(self.scfg.output_dir, "samples", "baseline_teacher_50step_5b.png")
        if self.is_main and not os.path.exists(base50_png) and self.vae_decoder is not None:
            print("[REF] Rendering Step-0 5-bucket baseline sheets (Teacher @ 50, 8, 4 steps)...", flush=True)
            for st, sh in [(50, self.scfg.teacher_shift), (8, self.scfg.eval_shift_8), (4, self.scfg.eval_shift_4)]:
                rows = []
                for b in self.active_buckets:
                    lats = scfm_sample_euler(
                        self.teacher, self.tag_encoder, self.vis_prompt_ids, num_steps=st,
                        latent_shape=BUCKET_LATENT_SHAPES[b], device=self.device,
                        cfg_scale=self.scfg.infer_cfg_scale, time_shift=sh,
                        init_noise=self.vis_noise[b], use_amp=self.scfg.use_amp, batch_size=4,
                    )
                    imgs = self.vae_decoder.decode_to_pil(lats, self.device)
                    if imgs is not None:
                        rows.append((f"b{b} {BUCKET_NAMES[b]}", imgs))
                if rows:
                    out_png = os.path.join(self.scfg.output_dir, "samples", f"baseline_teacher_{st}step_5b.png")
                    build_5bucket_sheet(rows, f"TEACHER BASELINE — {st} steps | shift={sh:.2f} | CFG={self.scfg.infer_cfg_scale:.1f}").save(out_png)
                    if self.hf is not None:
                        self.hf.submit(out_png, f"samples/{os.path.basename(out_png)}", snapshot=True)
        if self.is_ddp:
            dist.barrier()

    @torch.no_grad()
    def _ensure_teacher_trajectories(self):
        """
        Optional distributed on-manifold CFG teacher-trajectory cache:
        Generates `n_per_b` coupled (noise, x1_cfg, tag_ids, cfg_w) pairs per bucket
        at `teacher_traj_steps` (default 25) so linear interpolants sit on the CFG ODE manifold!
        """
        n_per_b = min(self.scfg.teacher_traj_per_bucket, 8) if self.scfg.mode == "smoke_test" else self.scfg.teacher_traj_per_bucket
        if n_per_b <= 0 or self.scfg.teacher_traj_ratio <= 0.0:
            return

        for b in self.active_buckets:
            n_use = min(n_per_b, len(self.train_ds[b]))
            traj_path = os.path.join(self.scfg.cache_dir, f"teacher_traj_b{b}_{n_use}_s{self.scfg.teacher_traj_steps}.pt")
            if not os.path.exists(traj_path):
                t0 = time.time()
                gen_idx = np.random.default_rng(54321 + b * 17).choice(len(self.train_ds[b]), size=n_use, replace=False)
                my_pos = list(range(self.rank, n_use, self.world_size))
                if my_pos:
                    sub_tids_list = [self.train_ds[b].get_tag_ids(int(gen_idx[p])) for p in my_pos]
                    sub_tids = collate_tag_ids_aligned(sub_tids_list)
                    g_n = torch.Generator(device="cpu").manual_seed(88000 + b * 1000 + self.rank)
                    sub_noise = torch.randn((len(my_pos), *BUCKET_LATENT_SHAPES[b]), generator=g_n, dtype=torch.float32)
                    sub_w = torch.empty((len(my_pos),), dtype=torch.float32).uniform_(
                        self.scfg.cfg_train_min, self.scfg.cfg_train_max, generator=g_n
                    )
                    sub_x1 = scfm_sample_euler(
                        self.teacher, self.tag_encoder, sub_tids,
                        num_steps=self.scfg.teacher_traj_steps,
                        latent_shape=BUCKET_LATENT_SHAPES[b], device=self.device,
                        time_shift=self.scfg.teacher_shift, init_noise=sub_noise,
                        use_amp=self.scfg.use_amp, batch_size=8, per_sample_cfg=sub_w,
                    )
                    part_data = {
                        "pos": my_pos,
                        "noise": sub_noise.half(),
                        "x1": sub_x1.half(),
                        "w": sub_w,
                        "tids": [t.to(torch.int32) for t in sub_tids_list],
                    }
                else:
                    part_data = {"pos": [], "noise": torch.empty(0), "x1": torch.empty(0), "w": torch.empty(0), "tids": []}

                pp = os.path.join(self.scfg.cache_dir, f"_traj_part_b{b}_r{self.rank}.pt")
                atomic_torch_save(part_data, pp)
                if self.is_ddp:
                    dist.barrier()

                if self.is_main:
                    full_noise = torch.empty((n_use, *BUCKET_LATENT_SHAPES[b]), dtype=torch.float16)
                    full_x1 = torch.empty((n_use, *BUCKET_LATENT_SHAPES[b]), dtype=torch.float16)
                    full_w = torch.empty((n_use,), dtype=torch.float32)
                    full_tids: List[Any] = [None] * n_use
                    for r in range(self.world_size):
                        rp = os.path.join(self.scfg.cache_dir, f"_traj_part_b{b}_r{r}.pt")
                        d = torch.load(rp, map_location="cpu", weights_only=False)
                        for k_i, pos in enumerate(d["pos"]):
                            full_noise[pos] = d["noise"][k_i]
                            full_x1[pos] = d["x1"][k_i]
                            full_w[pos] = d["w"][k_i]
                            full_tids[pos] = d["tids"][k_i]
                        try:
                            os.remove(rp)
                        except OSError:
                            pass
                    atomic_torch_save({"noise": full_noise, "x1": full_x1, "w": full_w, "tids": full_tids}, traj_path)
                    print(f"[TRAJ] Cached {n_use} on-manifold CFG pairs for b{b} ({time.time() - t0:.1f}s)", flush=True)
                if self.is_ddp:
                    dist.barrier()

            self.teacher_trajs[b] = torch.load(traj_path, map_location="cpu", weights_only=False)

    @torch.no_grad()
    def run_preflight_checks(self):
        if self.is_main:
            print("[CHECK] Running 5-bucket pre-flight invariants...", flush=True)
        k, s, tau1, tau2, tau3, t1_int, t2_int, d1, d2, skips = self.grid_sampler.sample_batch_triplets(self.scfg.batch_size, self.device)
        assert bool((tau1 >= 0.0).all() and (tau1 < tau2).all() and (tau2 < tau3).all() and (tau3 <= 1.0 + 1e-6).all())
        assert bool((d1 > 0.0).all() and (d2 > 0.0).all())
        assert bool((t1_int >= 0).all() and (t2_int <= 999).all())

        if self.opt_step == 0:
            for b in self.active_buckets:
                x_test = torch.randn((2, *BUCKET_LATENT_SHAPES[b]), device=self.device, dtype=torch.float32)
                t_test = torch.tensor([250, 750], device=self.device, dtype=torch.long)
                with autocast("cuda", enabled=False):
                    emb, mask = self.tag_encoder(self.vis_prompt_ids[:2])
                with autocast("cuda", dtype=torch.float16, enabled=self.scfg.use_amp):
                    v_t = self.teacher(x_test, t_test, emb, mask).float()
                    v_s = self.student(x_test, t_test, emb, mask).float()
                    v_e = self.ema_slow_net(x_test, t_test, emb, mask).float()
                diff_st = (v_s - v_t).abs().max().item()
                diff_et = (v_e - v_t).abs().max().item()
                assert diff_st < 5e-2 and diff_et < 1e-3, f"Step-0 mismatch on b{b}: st={diff_st}, et={diff_et}"
            if self.is_main:
                print(f"[CHECK] All {len(self.active_buckets)} buckets passed Step-0 identity & shape checks!", flush=True)

    def _fetch_bucket_batch(self, bucket: int):
        """
        Fetches a batch of B samples for `bucket`, optionally mixing on-manifold
        teacher CFG trajectories (exact coupled noise + x1 + w).
        """
        B = self.scfg.batch_size
        ds = self.train_ds[bucket]
        traj = self.teacher_trajs.get(bucket)
        use_traj = (traj is not None) and (self.scfg.teacher_traj_ratio > 0.0)

        idxs = self.cursors[bucket].next_indices(B)
        lats, noises, tids_list = [], [], []
        fixed_w: List[Optional[float]] = []

        n_traj = len(traj["w"]) if use_traj else 0
        for bi in range(B):
            if use_traj and random.random() < self.scfg.teacher_traj_ratio:
                ti = random.randrange(n_traj)
                lats.append(traj["x1"][ti].float())
                noises.append(traj["noise"][ti].float())
                tids_list.append(traj["tids"][ti].long())
                fixed_w.append(float(traj["w"][ti].item()))
            else:
                z, tids = ds.get_item(idxs[bi])
                lats.append(z)
                noises.append(torch.randn_like(z))
                tids_list.append(tids)
                fixed_w.append(None)

        latents = torch.stack(lats, dim=0)
        noise = torch.stack(noises, dim=0)
        tag_ids = collate_tag_ids_aligned(tids_list)
        return latents, noise, tag_ids, fixed_w

    def scfm_micro_step(self, bucket: int) -> Dict[str, Any]:
        self.ddp_student.train()
        latents, noise, tag_ids, fixed_w = self._fetch_bucket_batch(bucket)
        B = latents.shape[0]
        latents = latents.to(self.device, non_blocking=True).float()
        noise = noise.to(self.device, non_blocking=True).float()
        tag_ids = tag_ids.to(self.device, non_blocking=True).long()

        # ── 1. Frozen TagEncoder & Target Construction (NO GRAD) ──
        with torch.no_grad():
            if self.scfg.tag_dropout_per_tag > 0.0:
                drop = torch.rand(tag_ids.shape, device=self.device) < self.scfg.tag_dropout_per_tag
                drop &= (tag_ids != 0) & (tag_ids != 1)
                tag_ids = tag_ids.clone()
                tag_ids[drop] = 0
                all_pad = tag_ids.eq(0).all(dim=1)
                if all_pad.any():
                    tag_ids[all_pad, 0] = 1

            with autocast("cuda", enabled=False):
                text_emb, text_mask = self.tag_encoder(tag_ids)
                uncond_ids = self._build_uncond_ids(tag_ids)
                uncond_emb, uncond_mask = self.tag_encoder(uncond_ids)

            k, _, tau1, _, _, t1_int, t2_int, d1, d2, _ = self.grid_sampler.sample_batch_triplets(B, self.device)

            cfg_scale = torch.empty(B, device=self.device, dtype=torch.float32).uniform_(
                self.scfg.cfg_train_min, self.scfg.cfg_train_max
            )
            for bi, fw in enumerate(fixed_w):
                if fw is not None:
                    cfg_scale[bi] = fw

            # Anchor v_u / v_c directly on anchor_w1_prob of teacher-grounded items (fixes kappa!)
            if self.scfg.anchor_w1_prob > 0.0:
                for bi in range(k):
                    if fixed_w[bi] is None and random.random() < self.scfg.anchor_w1_prob:
                        cfg_scale[bi] = 0.0 if (random.random() < 0.5) else 1.0

            t1_b = tau1.view(B, 1, 1, 1)
            x_t1 = (1.0 - t1_b) * noise + t1_b * latents
            v_target = torch.empty_like(x_t1)

            # (a) First k: Teacher-grounded (m = 1)
            v1_t = predict_cfg_velocity(
                self.teacher, x_t1[:k], t1_int[:k],
                text_emb[:k], text_mask[:k], uncond_emb[:k], uncond_mask[:k],
                cfg_scale[:k], use_amp=self.scfg.use_amp,
            )
            x_t2_t = x_t1[:k] + d1[:k] * v1_t
            v2_t = predict_cfg_velocity(
                self.teacher, x_t2_t, t2_int[:k],
                text_emb[:k], text_mask[:k], uncond_emb[:k], uncond_mask[:k],
                cfg_scale[:k], use_amp=self.scfg.use_amp,
            )
            denom_t = d1[:k] + d2[:k]
            v_target[:k] = (d1[:k] / denom_t) * v1_t + (d2[:k] / denom_t) * v2_t

            # (b) Remaining B - k: Fast-EMA -> Slow-EMA self-distillation
            v1_s = predict_cfg_velocity(
                self.ema_fast_net, x_t1[k:], t1_int[k:],
                text_emb[k:], text_mask[k:], uncond_emb[k:], uncond_mask[k:],
                cfg_scale[k:], use_amp=self.scfg.use_amp,
            )
            x_t2_s = x_t1[k:] + d1[k:] * v1_s
            v2_s = predict_cfg_velocity(
                self.ema_slow_net, x_t2_s, t2_int[k:],
                text_emb[k:], text_mask[k:], uncond_emb[k:], uncond_mask[k:],
                cfg_scale[k:], use_amp=self.scfg.use_amp,
            )
            denom_s = d1[k:] + d2[k:]
            v_target[k:] = (d1[k:] / denom_s) * v1_s + (d2[k:] / denom_s) * v2_s

        # ── 2. Student Forward + Variance-Normalized Pseudo-Huber Loss (WITH GRAD) ──
        is_sync_step = ((self.micro_step + 1) % self.scfg.accumulation_steps == 0)
        sync_ctx = nullcontext if (is_sync_step or not self.is_ddp) else self.ddp_student.no_sync

        with sync_ctx():
            v_pred = predict_cfg_velocity(
                self.ddp_student, x_t1, t1_int,
                text_emb, text_mask, uncond_emb, uncond_mask,
                cfg_scale, use_amp=self.scfg.use_amp,
            )
            with autocast("cuda", enabled=False):
                raw_mse = F.mse_loss(v_pred.float(), v_target.float(), reduction="none").mean(dim=(1, 2, 3))
                if self.scfg.loss_cfg_norm:
                    # Exact theoretical variance scaling of (1-w)*v_u + w*v_c normalized to ref_w = 4.5
                    ref_var = 1.0 - 2.0 * 4.5 + 2.0 * (4.5 ** 2)  # 32.5
                    w_var = (1.0 - 2.0 * cfg_scale + 2.0 * (cfg_scale ** 2)).clamp(min=1.0)
                    norm_mse = raw_mse * (ref_var / w_var)
                else:
                    norm_mse = raw_mse

                if self.scfg.use_pseudo_huber:
                    # Exact MSE slope near 0; linear L1 clipping above huber_c!
                    c2 = self.scfg.huber_c ** 2
                    per_sample_loss = 2.0 * c2 * (torch.sqrt(1.0 + norm_mse / c2) - 1.0)
                else:
                    per_sample_loss = norm_mse

                loss_teacher = per_sample_loss[:k].mean()
                loss_self = per_sample_loss[k:].mean()
                loss = per_sample_loss.mean()

            scaled_loss = loss / float(self.scfg.accumulation_steps)
            if self.scfg.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        self.micro_step += 1

        out = {
            "loss": float(loss.item()),
            "loss_teacher": float(loss_teacher.item()),
            "loss_self": float(loss_self.item()),
            "stepped": False,
            "overflow": False,
            "gnorm": None,
        }

        # ── 3. Lockstep DDP Optimizer Step + Dual-EMA Update ──
        if is_sync_step:
            if self.scfg.use_amp:
                self.scaler.unscale_(self.opt)

            gnorm = float(torch.nn.utils.clip_grad_norm_(self.trainable_params, self.scfg.gradient_clip).item())
            out["gnorm"] = gnorm

            # Sync finiteness across ALL ranks BEFORE stepping so weights & Dual-EMA NEVER diverge!
            local_ok = 1 if math.isfinite(gnorm) else 0
            if self.is_ddp:
                ok_t = torch.tensor([local_ok], device=self.device, dtype=torch.int32)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                all_ok = int(ok_t.item()) == 1
            else:
                all_ok = (local_ok == 1)

            if all_ok:
                if self.scfg.use_amp:
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.lr_sched.step()
                self.dual_ema.update(self.student)
                self.dual_ema.sync_to(self.ema_fast_net, "fast")
                self.dual_ema.sync_to(self.ema_slow_net, "slow")
                self.opt_step += 1
                out["stepped"] = True
            else:
                if self.scfg.use_amp:
                    new_scale = max(1.0, self.scaler.get_scale() * self.scaler.get_backoff_factor())
                    self.scaler.update(new_scale)
                self.opt.zero_grad(set_to_none=True)
                self.skipped_opt_steps += 1
                out["overflow"] = True

        return out

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        Distributed 5-bucket quantitative + visual evaluation using Slow-EMA:
          - Logs per-bucket & macro cos, mse, std_ratio, AND 2D Laplacian hf_ratio
          - Sharpness-aware best checkpoint tracking
          - Renders 5-row cross-AR comparison sheets on Rank 0
        """
        t0 = time.time()
        if self.is_main:
            print(f"\n[EVAL @ step {self.opt_step}] Distributed 5-bucket evaluation (Slow-EMA)...", flush=True)

        eval_cfgs = [
            (8, self.scfg.eval_shift_8, None),
            (4, self.scfg.eval_shift_4, self.scfg.eval_last_step_cfg if self.scfg.eval_last_step_cfg > 0 else None),
            (3, self.scfg.eval_shift_3, self.scfg.eval_last_step_cfg if self.scfg.eval_last_step_cfg > 0 else None),
        ]
        metrics: Dict[str, float] = {}

        for steps, shift, last_cfg in eval_cfgs:
            cos_list, mse_list, std_list, hf_list = [], [], [], []
            for b in self.active_buckets:
                n_v = self.val_eval_ids[b].shape[0]
                my_idx = list(range(self.rank, n_v, self.world_size))
                ref_b = self.teacher_ref_latents[b]

                local_vec = torch.zeros(7, device=self.device, dtype=torch.float64)
                if my_idx:
                    stu = scfm_sample_euler(
                        self.ema_slow_net, self.tag_encoder, self.val_eval_ids[b][my_idx],
                        num_steps=steps, latent_shape=BUCKET_LATENT_SHAPES[b], device=self.device,
                        cfg_scale=self.scfg.infer_cfg_scale, time_shift=shift,
                        last_step_cfg=last_cfg, init_noise=self.val_eval_noise[b][my_idx],
                        use_amp=self.scfg.use_amp, batch_size=8,
                    ).float()
                    ref_s = ref_b[my_idx].float()
                    n_m = float(len(my_idx))
                    mse_sum = float(F.mse_loss(stu, ref_s, reduction="none").mean(dim=(1, 2, 3)).sum().item())
                    cos_sum = float(F.cosine_similarity(stu.reshape(len(my_idx), -1), ref_s.reshape(len(my_idx), -1), dim=1).sum().item())
                    stu_hf = compute_latent_hf_energy(stu)
                    ref_hf = compute_latent_hf_energy(ref_s)
                    local_vec[0] = n_m
                    local_vec[1] = mse_sum
                    local_vec[2] = cos_sum
                    local_vec[3] = float(stu.pow(2).mean().item()) * n_m
                    local_vec[4] = float(ref_s.pow(2).mean().item()) * n_m
                    local_vec[5] = (stu_hf ** 2) * n_m
                    local_vec[6] = (ref_hf ** 2) * n_m

                if self.is_ddp:
                    dist.all_reduce(local_vec, op=dist.ReduceOp.SUM)

                cnt = max(float(local_vec[0].item()), 1.0)
                b_mse = float(local_vec[1].item()) / cnt
                b_cos = float(local_vec[2].item()) / cnt
                b_std = math.sqrt(max(float(local_vec[3].item()), 1e-12) / max(float(local_vec[4].item()), 1e-12))
                b_hf = math.sqrt(max(float(local_vec[5].item()), 1e-12) / max(float(local_vec[6].item()), 1e-12))

                metrics[f"val_cos_{steps}s_b{b}"] = b_cos
                metrics[f"val_hf_{steps}s_b{b}"] = b_hf
                cos_list.append(b_cos); mse_list.append(b_mse); std_list.append(b_std); hf_list.append(b_hf)

            m_cos = float(np.mean(cos_list))
            m_mse = float(np.mean(mse_list))
            m_std = float(np.mean(std_list))
            m_hf = float(np.mean(hf_list))
            # Sharpness-aware composite: rewards cosine fidelity without rewarding L2 blur!
            m_score = m_cos - 0.15 * max(0.0, 0.85 - m_hf)
            metrics[f"val_cos_{steps}step"] = m_cos
            metrics[f"val_mse_{steps}step"] = m_mse
            metrics[f"val_std_{steps}step"] = m_std
            metrics[f"val_hf_{steps}step"] = m_hf
            metrics[f"val_score_{steps}step"] = m_score

        drift = self.dual_ema.relative_drift_from(self.teacher, "slow")
        metrics["weight_drift_slow"] = drift

        # Visual 5-bucket sheets (Rank 0 only)
        if self.is_main and self.vae_decoder is not None:
            for st, sh, lcfg in [(8, self.scfg.eval_shift_8, None), (4, self.scfg.eval_shift_4, self.scfg.eval_last_step_cfg if self.scfg.eval_last_step_cfg > 0 else None)]:
                rows = []
                for b in self.active_buckets:
                    vis_lats = scfm_sample_euler(
                        self.ema_slow_net, self.tag_encoder, self.vis_prompt_ids, num_steps=st,
                        latent_shape=BUCKET_LATENT_SHAPES[b], device=self.device,
                        cfg_scale=self.scfg.infer_cfg_scale, time_shift=sh, last_step_cfg=lcfg,
                        init_noise=self.vis_noise[b], use_amp=self.scfg.use_amp, batch_size=4,
                    )
                    imgs = self.vae_decoder.decode_to_pil(vis_lats, self.device)
                    if imgs is not None:
                        lbl = f"b{b} {BUCKET_NAMES[b]} | cos={metrics[f'val_cos_{st}s_b{b}']:.4f} hf={metrics[f'val_hf_{st}s_b{b}']:.3f}"
                        rows.append((lbl, imgs))
                if rows:
                    fname = f"scfm_step_{self.opt_step:06d}_{st}step_5b.png"
                    out_png = os.path.join(self.scfg.output_dir, "samples", fname)
                    ttl = f"SCFM step {self.opt_step} | {st} steps | shift={sh:.2f} | CFG={self.scfg.infer_cfg_scale:.1f} (last={lcfg}) | cos={metrics[f'val_cos_{st}step']:.4f} hf={metrics[f'val_hf_{st}step']:.3f}"
                    build_5bucket_sheet(rows, ttl).save(out_png)
                    if self.hf is not None:
                        self.hf.submit(out_png, f"samples/{fname}", snapshot=True)

            print(
                f"[EVAL @ step {self.opt_step}] "
                f"8s: cos={metrics['val_cos_8step']:.4f} hf={metrics['val_hf_8step']:.3f} std={metrics['val_std_8step']:.3f} | "
                f"4s: cos={metrics['val_cos_4step']:.4f} hf={metrics['val_hf_4step']:.3f} std={metrics['val_std_4step']:.3f} | "
                f"3s: cos={metrics['val_cos_3step']:.4f} hf={metrics['val_hf_3step']:.3f} | drift={drift:.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            b4_str = "  ".join(f"b{b}={metrics[f'val_cos_4s_b{b}']:.4f}(hf {metrics[f'val_hf_4s_b{b}']:.2f})" for b in self.active_buckets)
            print(f"    4-step per-bucket: {b4_str}", flush=True)

            if metrics["val_score_8step"] > self.best_score8:
                self.best_score8 = metrics["val_score_8step"]
                self.save_infer_export(os.path.join(self.scfg.output_dir, "ckpts", "scfm_best_8step_infer.pt"))
            if metrics["val_score_4step"] > self.best_score4:
                self.best_score4 = metrics["val_score_4step"]
                self.save_infer_export(os.path.join(self.scfg.output_dir, "ckpts", "scfm_best_4step_infer.pt"))

        if self.is_ddp:
            dist.barrier()
        torch.cuda.empty_cache()
        return metrics

    def _build_full_slow_ema_export_sd(self) -> Dict[str, torch.Tensor]:
        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        out_dt = dtype_map.get(self.scfg.export_dtype.lower(), torch.float32)

        # Start from exact FP32 Dual-EMA slow shadow + any buffers (e.g. none in UNet, safe anyway)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.ema_slow_net.state_dict().items():
            if k in self.dual_ema.slow_shadow:
                sd[k] = self.dual_ema.slow_shadow[k].detach().to(dtype=out_dt, device="cpu")
            else:
                sd[k] = v.detach().to(dtype=out_dt, device="cpu")

        # Re-attach intact frozen FP32 TagEncoder for 100% drop-in UNet compatibility!
        for k, v in self.tag_encoder.state_dict().items():
            sd[f"tag_encoder.{k}"] = v.detach().float().cpu()
        return sd

    def save_infer_export(self, path: str):
        if not self.is_main:
            return
        sd_export = self._build_full_slow_ema_export_sd()
        export = {
            "opt_step": self.opt_step,
            "model_state_dict": sd_export,
            "ema_state_dict": sd_export,
            "scfm_config": {**asdict(self.scfg), "hf_token": None},
            "export_dtype": self.scfg.export_dtype,
        }
        atomic_torch_save(export, path)
        print(f"[EXPORT] Saved drop-in {self.scfg.export_dtype.upper()} checkpoint -> {path}", flush=True)
        if self.hf is not None:
            self.hf.submit(path, f"ckpts/{os.path.basename(path)}", snapshot=True)

    def save_checkpoint(self, is_final: bool = False):
        if not self.is_main:
            return
        latest_path = os.path.join(self.scfg.ckpt_dir, "scfm_latest.pt")
        infer_name = "scfm_final_infer.pt" if is_final else f"scfm_infer_step_{self.opt_step:06d}.pt"
        infer_path = os.path.join(self.scfg.output_dir, "ckpts", infer_name)

        payload = {
            "opt_step": self.opt_step,
            "micro_step": self.micro_step,
            "skipped_opt_steps": self.skipped_opt_steps,
            "best_score4": self.best_score4,
            "best_score8": self.best_score8,
            "student_state_dict": {k: v.detach().cpu() for k, v in self.student.state_dict().items()},
            "dual_ema": self.dual_ema.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "lr_sched_state_dict": self.lr_sched.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scfg.use_amp else None,
            "scfm_config": {**asdict(self.scfg), "hf_token": None},
        }
        atomic_torch_save(payload, latest_path)
        self.save_infer_export(infer_path)
        print(f"[CKPT] Saved rolling resumable ckpt -> {latest_path}", flush=True)

        if self.hf is not None:
            sys.stdout.flush()
            self.hf.submit(self.metrics_path, "scfm_metrics.jsonl", snapshot=True)
            self.hf.submit(self.log_path, "scfm_train.log", snapshot=True)
            if self.scfg.upload_resumable_ckpt:
                self.hf.submit(latest_path, "ckpts/scfm_latest.pt", snapshot=True)

        # Prune old step infer exports so /kaggle/working never fills up!
        all_inf = sorted(glob.glob(os.path.join(self.scfg.output_dir, "ckpts", "scfm_infer_step_*.pt")))
        if len(all_inf) > self.scfg.keep_last_k:
            for old in all_inf[: -self.scfg.keep_last_k]:
                try:
                    os.remove(old)
                    print(f"[CKPT] Pruned old infer ckpt: {os.path.basename(old)}", flush=True)
                except OSError:
                    pass

    def _log_jsonl(self, record: Dict[str, Any]):
        if not self.is_main:
            return
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def train(self):
        self.run_preflight_checks()
        self._ensure_teacher_golden_references()
        self._ensure_teacher_trajectories()

        if self.opt_step == 0:
            base_m = self.evaluate()
            self._log_jsonl({"type": "eval", "opt_step": 0, **base_m})

        max_steps = 15 if self.scfg.mode == "smoke_test" else self.scfg.max_opt_steps
        log_every = 5 if self.scfg.mode == "smoke_test" else self.scfg.log_every
        eval_every = 15 if self.scfg.mode == "smoke_test" else self.scfg.eval_every
        save_every = 15 if self.scfg.mode == "smoke_test" else self.scfg.save_every

        if self.is_main:
            print(
                f"\n[TRAIN] Starting 5-Bucket DDP SCFM ({self.scfg.mode}) | opt_step {self.opt_step} -> {max_steps} | "
                f"n_grid={self.scfg.n_grid} skips={self.grid_sampler.self_skips} shift=[{self.scfg.shift_min},{self.scfg.shift_max}]",
                flush=True,
            )

        win_loss, win_lt, win_ls, win_gnorm = [], [], [], []
        t_log = time.time()
        steps_in_win = 0
        self.opt.zero_grad(set_to_none=True)

        while self.opt_step < max_steps:
            bucket = self.active_buckets[self.micro_step % len(self.active_buckets)]
            res = self.scfm_micro_step(bucket)
            win_loss.append(res["loss"])
            win_lt.append(res["loss_teacher"])
            win_ls.append(res["loss_self"])

            if res["overflow"]:
                if self.is_main:
                    print(f"[WARN] FP16 overflow skipped opt step (total={self.skipped_opt_steps}, scale={self.scaler.get_scale():.1f})", flush=True)
                continue
            if not res["stepped"]:
                continue

            if res["gnorm"] is not None:
                win_gnorm.append(res["gnorm"])
            steps_in_win += 1

            if self.is_main and (self.opt_step % log_every == 0 or self.opt_step == 1):
                dt = max(time.time() - t_log, 1e-6)
                sec_per_step = dt / max(steps_in_win, 1)
                eta_min = (max_steps - self.opt_step) * sec_per_step / 60.0
                lr_now = self.opt.param_groups[0]["lr"]
                drift = self.dual_ema.relative_drift_from(self.teacher, "slow")
                v_alloc, v_peak = get_vram_gb()
                rec = {
                    "type": "train", "opt_step": self.opt_step,
                    "loss": float(np.mean(win_loss)), "loss_teacher": float(np.mean(win_lt)),
                    "loss_self": float(np.mean(win_ls)),
                    "gnorm": float(np.mean(win_gnorm)) if win_gnorm else 0.0,
                    "lr": lr_now, "scaler": float(self.scaler.get_scale()) if self.scfg.use_amp else 1.0,
                    "drift_slow": drift, "skipped": self.skipped_opt_steps,
                    "sec_per_opt_step": sec_per_step, "vram_gb": v_alloc,
                }
                self._log_jsonl(rec)
                print(
                    f"step {self.opt_step:5d}/{max_steps} | loss={rec['loss']:.4f} (T={rec['loss_teacher']:.4f} S={rec['loss_self']:.4f}) | "
                    f"gnorm={rec['gnorm']:.2f} | lr={lr_now:.2e} | drift={drift:.4f} | scale={rec['scaler']:.0f} | "
                    f"{sec_per_step:.2f}s/step | ETA={eta_min:.1f}m | VRAM={v_alloc:.1f}/{v_peak:.1f}G",
                    flush=True,
                )
                win_loss.clear(); win_lt.clear(); win_ls.clear(); win_gnorm.clear()
                steps_in_win = 0
                t_log = time.time()

            if self.opt_step % eval_every == 0:
                em = self.evaluate()
                self._log_jsonl({"type": "eval", "opt_step": self.opt_step, **em})

            if self.opt_step % save_every == 0:
                self.save_checkpoint(is_final=False)
                if self.is_ddp:
                    dist.barrier()

            # Sync stop signal across ranks cleanly
            stop_flag = 1 if self._stop_requested else 0
            if self.is_ddp:
                st_t = torch.tensor([stop_flag], device=self.device, dtype=torch.int32)
                dist.all_reduce(st_t, op=dist.ReduceOp.MAX)
                stop_flag = int(st_t.item())
            if stop_flag:
                if self.is_main:
                    print(f"[STOP] Saving interrupt checkpoint at opt_step={self.opt_step}...", flush=True)
                self.save_checkpoint(is_final=False)
                if self.hf is not None:
                    self.hf.wait_and_close()
                return

        if self.is_main:
            print(f"\n[DONE] Reached opt_step={self.opt_step}. Running final eval & export...", flush=True)
        em = self.evaluate()
        self._log_jsonl({"type": "eval_final", "opt_step": self.opt_step, **em})
        self.save_checkpoint(is_final=True)
        if self.hf is not None:
            self.hf.wait_and_close()
        for ds in list(self.train_ds.values()) + list(self.val_ds.values()):
            ds.close()
        if self.is_main:
            print(f"[DONE] 5-Bucket SCFM complete! Output: {self.scfg.output_dir}", flush=True)


# ==============================================================================
# 8. 5-Bucket Sharpness-Aware Task-Vector Alpha + Shift + Last-Step-CFG Sweep
# ==============================================================================

@torch.no_grad()
def run_alpha_sweep(scfg: SCFMConfig, device: torch.device, is_main: bool, is_ddp: bool):
    if not is_main:
        if is_ddp:
            dist.barrier()
        return

    active_buckets = parse_bucket_list(scfg.buckets)
    if not scfg.scfm_ckpt or not os.path.exists(scfg.scfm_ckpt):
        cands = [
            os.path.join(scfg.output_dir, "ckpts", "scfm_final_infer.pt"),
            os.path.join(scfg.output_dir, "ckpts", "scfm_best_4step_infer.pt"),
            os.path.join(scfg.output_dir, "ckpts", "scfm_best_8step_infer.pt"),
        ] + sorted(glob.glob(os.path.join(scfg.output_dir, "ckpts", "scfm_infer_step_*.pt")), reverse=True)
        scfg.scfm_ckpt = next((c for c in cands if os.path.exists(c)), None)
        if not scfg.scfm_ckpt:
            raise FileNotFoundError("Pass --scfm_ckpt /path/to/scfm_final_infer.pt for alpha_sweep")

    sweep_dir = os.path.join(scfg.output_dir, "alpha_sweep")
    os.makedirs(sweep_dir, exist_ok=True)
    print(f"[SWEEP] 5-Bucket FP32 Task-Vector Sweep\n  Teacher: {scfg.teacher_ckpt}\n  SCFM:    {scfg.scfm_ckpt}", flush=True)

    mean, std = load_latent_stats(scfg.latent_stats_path)
    with open(scfg.tag_vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    prepare_5bucket_local_cache(scfg, active_buckets, is_main=True, is_ddp=False)
    _, val_ds = build_5bucket_datasets(scfg, active_buckets, mean, std, vocab, is_main=True)

    teacher_ckpt = torch.load(scfg.teacher_ckpt, map_location="cpu", weights_only=False)
    scfm_ckpt = torch.load(scfg.scfm_ckpt, map_location="cpu", weights_only=False)
    tcfg = build_unet_config(scfg, teacher_ckpt, len(vocab))

    teacher, shared_te = instantiate_unet_from_ckpt(tcfg, teacher_ckpt, len(vocab), device, strip_tag_encoder=True, label="Teacher")
    scfm_net, _ = instantiate_unet_from_ckpt(tcfg, scfm_ckpt, len(vocab), device, strip_tag_encoder=True, label="SCFM")
    work_net, _ = instantiate_unet_from_ckpt(tcfg, teacher_ckpt, len(vocab), device, strip_tag_encoder=True, label="WorkNet", is_main=False)
    tag_encoder = shared_te.to(device=device, dtype=torch.float32).eval().requires_grad_(False)

    # Exact FP32 task vector BEFORE casting work_net to FP16 -> zero quantization noise!
    teacher_fp32 = {n: p.detach().float().cpu().clone() for n, p in teacher.named_parameters()}
    delta_fp32 = {n: (p.detach().float().cpu() - teacher_fp32[n]) for n, p in scfm_net.named_parameters() if n in teacher_fp32}
    teacher = cast_body_for_eval(teacher, scfg.use_amp)
    work_net = cast_body_for_eval(work_net, scfg.use_amp)
    del scfm_net
    gc.collect(); torch.cuda.empty_cache()

    def apply_alpha(alpha: float):
        for n, p in work_net.named_parameters():
            if n in teacher_fp32:
                p.data.copy_((teacher_fp32[n] + float(alpha) * delta_fp32[n]).to(device=p.device, dtype=p.dtype))

    # Build/load 50-step teacher refs across all 5 buckets
    val_ids, val_noise, refs = {}, {}, {}
    for b in active_buckets:
        nv = min(scfg.val_eval_per_bucket, len(val_ds[b]))
        val_ids[b] = collate_tag_ids_aligned([val_ds[b].get_tag_ids(i) for i in range(nv)])
        val_noise[b] = torch.randn((nv, *BUCKET_LATENT_SHAPES[b]), generator=torch.Generator("cpu").manual_seed(99001 + b * 101))
        rp = os.path.join(scfg.cache_dir, f"teacher_ref_b{b}_{nv}.pt")
        if os.path.exists(rp):
            refs[b] = torch.load(rp, map_location="cpu", weights_only=False).float()
        else:
            refs[b] = scfm_sample_euler(
                teacher, tag_encoder, val_ids[b], 50, BUCKET_LATENT_SHAPES[b], device,
                cfg_scale=scfg.infer_cfg_scale, time_shift=scfg.teacher_shift, init_noise=val_noise[b], use_amp=scfg.use_amp,
            ).float()
            atomic_torch_save(refs[b], rp)

    vae_dec = SafeVAEDecoder(scfg, mean, std)
    vis_ids = tokenize_tag_prompts(SHARED_VIS_PROMPTS, vocab, max_len=scfg.max_tags, device=device)
    vis_noise = {
        b: torch.randn((len(SHARED_VIS_PROMPTS), *BUCKET_LATENT_SHAPES[b]), generator=torch.Generator("cpu").manual_seed(202601 + b * 37))
        for b in active_buckets
    }

    sweep_plan = {
        8: {"alphas": [0.50, 0.70, 0.85, 1.00], "shifts": [1.50, 1.75, 2.00], "last_cfgs": [None]},
        4: {"alphas": [0.85, 1.00, 1.10],       "shifts": [1.75, 2.00, 2.50], "last_cfgs": [None, 2.5]},
        3: {"alphas": [1.00, 1.15],             "shifts": [2.00, 2.50],       "last_cfgs": [None, 2.5]},
    }

    results = []
    for steps, plan in sweep_plan.items():
        print(f"\n── 5-Bucket Sweep: {steps}-step ──", flush=True)
        best = None
        for alpha in plan["alphas"]:
            apply_alpha(alpha)
            for shift in plan["shifts"]:
                for lcfg in plan["last_cfgs"]:
                    b_cos, b_mse, b_std, b_hf = [], [], [], []
                    for b in active_buckets:
                        lats = scfm_sample_euler(
                            work_net, tag_encoder, val_ids[b], steps, BUCKET_LATENT_SHAPES[b], device,
                            cfg_scale=scfg.infer_cfg_scale, time_shift=shift, last_step_cfg=lcfg,
                            init_noise=val_noise[b], use_amp=scfg.use_amp,
                        ).float()
                        r = refs[b]
                        b_mse.append(float(F.mse_loss(lats, r).item()))
                        b_cos.append(float(F.cosine_similarity(lats.reshape(len(r), -1), r.reshape(len(r), -1), dim=1).mean().item()))
                        b_std.append(float(lats.std().item()) / max(float(r.std().item()), 1e-6))
                        b_hf.append(compute_latent_hf_energy(lats) / max(compute_latent_hf_energy(r), 1e-6))
                    m_cos, m_mse, m_std, m_hf = float(np.mean(b_cos)), float(np.mean(b_mse)), float(np.mean(b_std)), float(np.mean(b_hf))
                    score = m_cos - 0.15 * max(0.0, 0.85 - m_hf)
                    row = {"steps": steps, "alpha": alpha, "shift": shift, "last_cfg": lcfg, "cos": m_cos, "mse": m_mse, "std": m_std, "hf": m_hf, "score": score}
                    results.append(row)
                    print(f"  {steps}s | a={alpha:.2f} s={shift:.2f} lcfg={str(lcfg):4s} -> cos={m_cos:.4f} hf={m_hf:.3f} std={m_std:.3f} score={score:.4f}", flush=True)
                    if best is None or score > best["score"]:
                        best = row

        print(f"  * Best {steps}-step: a={best['alpha']:.2f} s={best['shift']:.2f} lcfg={best['last_cfg']} (cos={best['cos']:.4f}, hf={best['hf']:.3f})", flush=True)
        apply_alpha(best["alpha"])
        rows = []
        for b in active_buckets:
            vl = scfm_sample_euler(
                work_net, tag_encoder, vis_ids, steps, BUCKET_LATENT_SHAPES[b], device,
                cfg_scale=scfg.infer_cfg_scale, time_shift=best["shift"], last_step_cfg=best["last_cfg"],
                init_noise=vis_noise[b], use_amp=scfg.use_amp, batch_size=4,
            )
            imgs = vae_dec.decode_to_pil(vl, device)
            if imgs is not None:
                rows.append((f"b{b} {BUCKET_NAMES[b]}", imgs))
        if rows:
            out_png = os.path.join(sweep_dir, f"best_{steps}step_a{best['alpha']:.2f}_s{best['shift']:.2f}_5b.png")
            build_5bucket_sheet(rows, f"BEST {steps}-STEP | a={best['alpha']:.2f} s={best['shift']:.2f} lcfg={best['last_cfg']} | cos={best['cos']:.4f} hf={best['hf']:.3f}").save(out_png)
            print(f"  [SAVED] {out_png}", flush=True)

    res_json = os.path.join(sweep_dir, "alpha_sweep_5b_results.json")
    with open(res_json, "w") as f:
        json.dump(results, f, indent=2)

    hf_sweep = AsyncHFUploader(
        scfg.hf_repo_id,
        scfg.hf_token,
        scfg.hf_subdir,
        snap_dir=os.path.join(scfg.ckpt_dir, "_hf_snaps"),
    )
    for fname in sorted(os.listdir(sweep_dir)):
        fpath = os.path.join(sweep_dir, fname)
        if os.path.isfile(fpath):
            hf_sweep.submit(fpath, f"alpha_sweep/{fname}", snapshot=False)
    hf_sweep.wait_and_close()

    for ds in val_ds.values():
        ds.close()

    print(f"\n[SWEEP] Done! Results saved to {sweep_dir}", flush=True)
    if is_ddp:
        dist.barrier()


# ==============================================================================
# 9. CLI Entry Point
# ==============================================================================

def parse_args() -> SCFMConfig:
    defaults = SCFMConfig()
    parser = argparse.ArgumentParser(description="SCFM v2 — 5-Bucket Aesthetic DDP Post-Training (Path A)")
    for f in fields(SCFMConfig):
        val = getattr(defaults, f.name)
        arg_name = f"--{f.name}"
        if isinstance(val, bool):
            parser.add_argument(arg_name, type=lambda x: str(x).lower() in ("1", "true", "yes"), default=val)
        elif val is None:
            parser.add_argument(arg_name, type=str, default=None)
        else:
            parser.add_argument(arg_name, type=type(val), default=val)
    return SCFMConfig(**vars(parser.parse_args()))


def main():
    scfg = parse_args()
    rank, world_size, local_rank, is_ddp, is_main, device = setup_distributed()
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for SCFM.")

    if is_main:
        os.makedirs(scfg.output_dir, exist_ok=True)
        sys.stdout = TeeLogger(sys.stdout, os.path.join(scfg.output_dir, "scfm_train.log"))
    set_all_seeds(scfg.seed, rank=rank)

    try:
        if scfg.mode == "alpha_sweep":
            run_alpha_sweep(scfg, device, is_main, is_ddp)
        elif scfg.mode in ("train", "smoke_test"):
            trainer = SCFMTrainer(scfg, rank, world_size, local_rank, is_ddp, is_main, device)
            trainer.train()
        else:
            raise ValueError(f"Unknown --mode: {scfg.mode}")
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
