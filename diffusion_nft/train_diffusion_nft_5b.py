
"""
train_flow_grpo_5b.py
===============================================================================
Phase 4: Frontier-Grade 5-Bucket DiffusionNFT (Forward-Process Online RL)
for the 221M Conditional Flow-Matching UNet on FLUX VAE Latents.

Built strictly for:
  - YOUR train.py / train_finetune.py convention:
        x_t = t * x_data + (1 - t) * eps   (t=0 noise -> t=1 data, dt > 0)
        v_theta = x_data - eps,  time_shift = 1.5,  cfg_scale = 4.5
  - Kaggle 2x Tesla T4 (15 GiB VRAM each, FP16 Tensor Cores, NO BF16,
    ~30 GiB shared host RAM).

Dependencies on Kaggle (install once at top of notebook):
    pip install -q timm open_clip_torch diffusers transformers huggingface_hub

Recommended 3-Step Usage:
  1. PREFLIGHT VERIFICATION (~3 min — NEVER SKIP!):
     python train_flow_grpo_5b.py --verify_preflight \
         --init_from /kaggle/working/unet_ft_step_0064000.pt \
         --stats_path /kaggle/working/latent_stats.pt \
         --tag_vocab /kaggle/working/tag_vocab.json

  2. FULL 2x T4 DDP FLOW-GRPO RUN (~4.5-5.5 hrs for 300 steps):
     torchrun --standalone --nproc_per_node=2 train_flow_grpo_5b.py \
         --init_from /kaggle/working/unet_ft_step_0064000.pt \
         --soup_base /kaggle/working/unet_final.pt --soup_alpha 0.80 \
         --stats_path /kaggle/working/latent_stats.pt \
         --tag_vocab /kaggle/working/tag_vocab.json \
         --dataset_repo dheeren-tejani/dit_latents_aesthetic_5b \
         --hf_repo dheeren-tejani/unet-conditional-5b-grpo \
         --grad_ckpt

  3. EXPORT MERGED CHECKPOINT AT ANY LORA ALPHA (e.g. 0.75, 0.85, 1.0):
     python train_flow_grpo_5b.py --export_merged \
         --init_from /kaggle/working/unet_ft_step_0064000.pt \
         --soup_base /kaggle/working/unet_final.pt --soup_alpha 0.80 \
         --lora_ckpt /kaggle/working/grpo_output/checkpoints/lora_grpo_step_000250.pt \
         --merge_alpha 0.85 \
         --tag_vocab /kaggle/working/tag_vocab.json \
         --export_out /kaggle/working/unet_grpo_merged_a085.pt
===============================================================================
"""
from __future__ import annotations

import os
import sys
import gc
import ctypes
def _trim_host_ram():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
import csv
import math
import json
import glob
import time
import queue
import random
import shutil
import argparse
import threading
import contextlib
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler
from torchvision.utils import save_image
from tqdm.auto import tqdm
from huggingface_hub import HfApi, hf_hub_download
from diffusers import AutoencoderKL, AutoencoderTiny
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    AutoProcessor,
)
import timm
import open_clip


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS (Exact match to train.py & train_finetune.py)
# ═══════════════════════════════════════════════════════════════════════════
FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8

BUCKET_DIMS = {
    0: (384, 704),   # 9:16  -> latent (16, 88, 48)
    1: (448, 576),   # 3:4   -> latent (16, 72, 56)
    2: (512, 512),   # 1:1   -> latent (16, 64, 64)
    3: (576, 448),   # 4:3   -> latent (16, 56, 72)
    4: (704, 384),   # 16:9  -> latent (16, 48, 88)
}
BUCKET_LATENT_SHAPES = {
    b: (LATENT_CHANNELS, h // SPATIAL_COMPRESSION, w // SPATIAL_COMPRESSION)
    for b, (w, h) in BUCKET_DIMS.items()
}

DEFAULT_LOCAL_ROOT   = "/kaggle/working/grpo_output"
DEFAULT_DATASET_REPO = "dheeren-tejani/dit_latents_aesthetic_5b"
DEFAULT_HF_REPO      = "dheeren-tejani/unet-conditional-5b-grpo"

# Danbooru structural tags for WD-v3 count & multi-AR anti-duplication guard
COUNT_TAGS = {
    "1girl", "2girls", "3girls", "4girls", "5girls", "6+girls",
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys", "no_humans",
}
MULTI_AR_ARTIFACT_TAGS = {
    "split_screen", "multiple_views", "comic", "2koma", "3koma",
    "4koma", "character_sheet", "reference_sheet", "border", "letterboxed",
    "bad_anatomy", "watermark", "signature", "jpeg_artifacts", "pixelated",
}
BOKEH_EXEMPT_TAGS = {"blurry", "blurry_background", "blurry_foreground", "depth_of_field", "bokeh"}
FRAMING_SPECIFIC_TAGS = {
    "wide_shot", "panoramic", "landscape", "full_body", "tall_image",
    "wide_image", "close-up", "portrait", "3girls", "4girls", "5girls",
    "6+girls", "multiple_girls", "multiple_boys", "crowd", "lying",
}
CLIP_DROP_META_TAGS = {
    "highres", "absurdres", "commentary_request", "translated", "translation_request",
    "check_translation", "bad_id", "bad_pixiv_id", "revision", "tagme",
    ":d", ":o", ":p", ":3", ";d", "o_o", ">_<", "^_^",
}


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
class NFTConfig:
    # Paths / Repos
    dataset_repo   = DEFAULT_DATASET_REPO
    hf_repo_id     = "dheeren-tejani/unet-conditional-5b-nft"
    hf_subdir      = ""
    local_root     = "/kaggle/working/nft_output"
    stats_path     = "/kaggle/working/latent_stats.pt"
    tag_vocab_path = "/kaggle/working/tag_vocab.json"

    # Model architecture (IDENTICAL to train.py / train_finetune.py 221M UNet)
    in_channels       = LATENT_CHANNELS
    out_channels      = LATENT_CHANNELS
    model_channels    = 192
    channel_mult      = (1, 2, 2, 4)
    num_res_blocks    = 2
    attention_levels  = (1, 2, 3)
    num_heads         = 8
    context_dim       = 768
    dropout           = 0.0
    use_checkpoint    = False           # Verified ~6.5-9.5 GB VRAM on 15GB T4 without ckpt!
    tag_max_len       = 96
    tag_dim           = 768
    tag_tf_layers     = 2
    tag_tf_heads      = 8

    # Diffusion & Forward Flow Matching (Exact match to Phase 1/2!)
    num_train_timesteps = 1000
    time_shift          = 1.5
    logit_normal_mean   = 0.0
    logit_normal_std    = 1.0
    cfg_scale           = 4.5
    rollout_steps       = 20            # Crisp deterministic Euler ODE rollouts (zero SDE haze!)
    eval_steps          = 50            # Deterministic 50-step ODE Gold Eval

    # DiffusionNFT Core Hyperparameters
    nft_num_t           = 4             # Stratified shifted logit-normal timesteps per rollout
    nft_beta            = 1.0           # Implicit +/- velocity split (1.0 = exact FM / reflection)
    nft_adv_scale       = 2.0           # Maps combined group adv -> optimality prob r in [0, 1]
    nft_norm_eps        = 0.05          # Shared detached anchor RMS floor (strictly convex!)
    train_cfg           = True          # Train exact CFG velocity + dual-branch KL (zero mismatch!)
    old_ema_decay       = 0.50          # Soft-updated old_policy for smooth on-policy ODE rollouts

    # LoRA (UNet only; TagEncoder is 100% FROZEN!)
    lora_rank           = 32
    lora_alpha          = 32.0
    lora_resblocks      = True          # Target attention + ResBlock conv1/conv2

    # Rollout & Group Sizing (per GPU -> x2 GPUs = 48 trajectories/step!)
    prompts_per_gpu     = 2
    group_size          = 12            # 12 seeds/prompt -> crisp contrastive group baseline
    rollout_chunk_size  = 8             # UNet rollout chunk (fast on T4!)
    train_micro_batch   = 2             # Evenly divides B=24; CFG batch=4 (low T4 VRAM)

    # Optimization (FP32 AdamW on LoRA params)
    max_steps           = 200           # ~5.3 hrs on 2x T4 (fits cleanly in 1 Kaggle session!)
    learning_rate       = 1.0e-4        # First-order MSE gradient -> clean LoRA convergence
    min_lr_ratio        = 0.20          # Decays smoothly to 2.0e-5
    warmup_steps        = 10
    weight_decay        = 1e-4
    betas               = (0.9, 0.999)
    gradient_clip       = 1.0
    use_amp             = True
    adv_clip            = 5.0
    zero_std_eps        = 1e-4

    # Dual-Branch Reference KL Regularization (Protects Phase-2 prior & kills CFG null space!)
    beta_kl             = 0.04          # Gentle anchor on 0.5*(kl_c + kl_u); targets kl_c in 0.002-0.025
    early_t_thresh      = 0.35          # Steps t < 0.35 govern layout/pose diversity
    early_kl_mult       = 1.25          # Lightly anchor early pose diversity
    extreme_ar_kl_mult  = 1.00          # Keep 9:16 (b0) and 16:9 (b4) unlocked to fix cnt_err

    # Eval LoRA EMA (for Gold Eval & final merged export)
    use_ema             = True
    ema_decay           = 0.95

    # Multi-Bucket Mixing (Exact Phase-2 proportions via shuffled deck!)
    buckets             = (0, 1, 2, 3, 4)
    bucket_weights      = {0: 0.22, 1: 0.16, 2: 0.16, 3: 0.22, 4: 0.24}
    cross_bucket_p      = 0.15          # 85% bucket-matched prompts, 15% neutral cross-AR

    # Reward Ensemble (Verified calibrated weights!)
    wd_repo             = "SmilingWolf/wd-eva02-large-tagger-v3"
    aes_repo            = "NeoChen1024/aesthetic-shadow-v2-backup"
    hps_repo            = "xswu/HPSv2"
    hps_filename        = "HPS_v2.1_compressed.pt"
    w_wd                = 0.55          # Exact Danbooru tags + counts + anti-split-screen
    w_hps               = 0.30          # Orthogonal human preference (2-view AR-aware)
    w_aes               = 0.15          # Light polish only (avoid Phase-2 aesthetic double-dip!)
    wd_count_pen        = 0.50
    wd_artifact_pen     = 0.50
    aes_logit_clip      = 6.0
    aes_micro_bs        = 2             # Safe for 1.1B 1024px ViT on 15GB T4!
    wd_micro_bs         = 8
    hps_micro_bs        = 8

    # VAE for Reward Decoding & Evaluation (Full FLUX AutoencoderKL in FP32!)
    flux_vae_repo       = "black-forest-labs/FLUX.1-schnell"
    vae_decode_bs       = 1
    vae_shift_mode      = "divide_only" # Verified exact vs TAEF1 in preflight!
    use_taef1_for_rollout = False

    # Held-Out Gold Evaluation (NEVER trained on! Rank 0 only)
    pickscore_repo      = "yuvalkirstain/PickScore_v1"
    pickscore_proc_repo = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    dinov2_repo         = "facebook/dinov2-base"
    eval_every          = 40            # Full 5-bucket grids + Gold PickScore + Diversity
    save_every          = 40
    max_checkpoints     = 6
    eval_div_prompts    = 3
    eval_div_seeds      = 3

    # 5 Shared Cross-Bucket + 4 Bucket-Tailored Eval Prompts (Exact Phase 2/3 Suite!)
    shared_sample_prompts = [
        "1girl, solo, looking at viewer, smile, blush, long hair, pink hair, blue eyes, school uniform, serafuku, cherry blossoms, petals, outdoors, blue sky, sunlight, lens flare, depth of field",
        "1girl, solo, looking at viewer, long hair, black hair, red eyes, gothic lolita, black dress, frills, moon, night sky, starry sky, glowing, light particles",
        "1boy, solo, male focus, looking at viewer, smile, messy hair, blonde hair, blue eyes, hoodie, headphones, city, street, sunset, orange sky, outdoors, backlighting, depth of field",
        "2girls, multiple girls, beach, swimsuit, bikini, summer, ocean, water, blue sky, cloud, sunlight, smile, outdoors",
        "no humans, scenery, cityscape, skyscraper, street, rain, puddle, reflection, neon lights, glowing, night, cloudy sky, depth of field",
    ]
    bucket_sample_prompts = {
        0: [
            "1girl, solo, full body, standing, looking at viewer, very long hair, white hair, purple eyes, dress, ribbon, hair ornament, bare legs, heels, sky, cloud, floating hair, wind, outdoors",
            "1girl, solo, full body, standing, armor, breastplate, cape, red cape, holding sword, sword, ruins, stairs, mountain, cloudy sky, sunset, from below, depth of field",
            "1boy, solo, male focus, full body, standing, military uniform, peaked cap, black cape, gloves, boots, sword, castle, pillar, dark background",
            "1girl, solo, full body, kimono, red kimono, floral print, obi, paper lantern, torii, stairs, festival, night, fireworks, glowing",
        ],
        1: [
            "1girl, solo, looking at viewer, smile, blush, long hair, black hair, blue eyes, breasts, shirt, jewelry, upper body, simple background, white background",
            "1girl, solo, looking at viewer, closed mouth, head tilt, long hair, grey hair, red eyes, maid, maid headdress, black dress, white apron, holding tray, teacup, indoors, window, light rays",
            "1boy, solo, male focus, looking at viewer, smile, short hair, brown hair, brown eyes, shirt, upper body, simple background, white background",
            "1girl, solo, looking at viewer, smile, blush, wavy hair, blonde hair, blue eyes, sun hat, straw hat, white dress, sundress, flower field, sunflower, sunlight, upper body",
        ],
        2: [
            "1girl, solo, looking at viewer, parted lips, head tilt, short hair, blue hair, yellow eyes, glasses, hoodie, sitting, on bed, stuffed toy, indoors, window, night, moon",
            "no humans, animal, cat, black cat, sitting, looking at viewer, yellow eyes, whiskers, collar, bell, window, curtains, windowsill, sunlight, potted plant, close-up",
            "1girl, solo, looking at viewer, open mouth, blush, ponytail, orange hair, green eyes, fox ears, fox tail, hair flower, kimono, candy apple, festival, night, upper body",
            "1girl, solo, closed eyes, smile, long hair, brown hair, witch hat, black dress, glowing, magic, sparkle, night sky, full moon, upper body",
        ],
        3: [
            "1girl, 1boy, hetero, couple, looking at another, holding hands, smile, blush, school uniform, blazer, autumn, autumn leaves, falling leaves, park, sunset, orange sky, outdoors",
            "2girls, multiple girls, looking at viewer, smile, blush, hug, school uniform, white shirt, plaid skirt, classroom, school desk, chalkboard, window, sunlight, indoors",
            "2boys, multiple boys, male focus, looking at another, smile, black hair, red hair, coat, scarf, gloves, winter clothes, snow, snowing, street, lamppost, night, outdoors",
            "1girl, solo, looking back, smile, twintails, aqua hair, aqua eyes, headphones, microphone, stage, crowd, confetti, glowing, sparkle, night, backlighting",
        ],
        4: [
            "3girls, multiple girls, smile, wading, bikini, swimsuit, beach, ocean, sand, palm tree, horizon, water, splashing, sunlight, blue sky, cloud, wide shot, outdoors",
            "no humans, scenery, fantasy, castle, mountain, river, bridge, clouds, golden hour, sunset, light rays, dramatic sky, wide shot, landscape",
            "1girl, solo, sitting, hill, grass, wind, floating hair, white dress, looking away, horizon, vast sky, cumulus clouds, ocean, sunlight, wide shot, outdoors",
            "1girl, solo, riding broom, flying, witch hat, black dress, cape, starry sky, full moon, clouds, cityscape below, magic, glowing, light particles, wide shot, night",
        ],
    }

    seed = 67


# Alias kept so untouched helper type hints (UNet, FluxVAEDecoder, Rewards, etc.) stay valid
GRPOConfig = NFTConfig


# ═══════════════════════════════════════════════════════════════════════════
# DDP, LOGGING, CHECKPOINT & HF SYNC UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def setup_distributed():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, False, True, device
    rank       = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device     = torch.device(f"cuda:{local_rank}")
    try:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45), device_id=device)
    except TypeError:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    return rank, world_size, local_rank, True, (rank == 0), device


def cleanup_distributed(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def set_seed(seed: int, rank: int = 0):
    s = seed + rank * 1009
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark     = True


class Logger:
    def __init__(self, log_dir: str, name: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file    = self.log_dir / f"{name}_{ts}.log"
        self.metric_file = self.log_dir / f"{name}_{ts}.jsonl"

    def log(self, msg: str):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        try:
            tqdm.write(line)
        except Exception:
            print(line, flush=True)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def log_metrics(self, step: int, metrics: dict):
        rec = {"step": int(step), "ts": time.time()}
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                rec[k] = float(v)
        with open(self.metric_file, "a") as f:
            f.write(json.dumps(rec) + "\n")


class HFSync:
    def __init__(self, repo_id: str, repo_type: str = "model", max_queue: int = 32):
        self.repo_id, self.repo_type = repo_id, repo_type
        self.api = HfApi()
        try:
            self.api.create_repo(repo_id=repo_id, repo_type=repo_type,
                                 private=True, exist_ok=True)
        except Exception as e:
            print(f"  ⚠️ create_repo: {e}", flush=True)
        self.q = queue.Queue(maxsize=max_queue)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self.errors, self._uploaded = [], 0

    def _worker(self):
        while not self.stop.is_set() or not self.q.empty():
            try:
                local_path, path_in_repo = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if not os.path.exists(local_path):
                    continue
                self.api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=path_in_repo,
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    commit_message=f"sync {os.path.basename(local_path)}",
                )
                self._uploaded += 1
                print(f"  ☁️  HF synced: {path_in_repo}", flush=True)
            except Exception as e:
                self.errors.append((local_path, str(e)))
                print(f"  ⚠️ HF sync failed ({path_in_repo}): {e}", flush=True)
            finally:
                self.q.task_done()

    def submit(self, local_path: str, path_in_repo: str):
        try:
            self.q.put_nowait((local_path, path_in_repo))
        except queue.Full:
            print(f"  ⚠️ HF queue full: {os.path.basename(local_path)}", flush=True)

    def wait(self):
        self.stop.set()
        self.q.join()
        print(f"  ☁️  Uploaded {self._uploaded} file(s) ({len(self.errors)} errors)", flush=True)


def _ckpt_looks_valid(path: str, min_bytes: int = 1_000_000) -> bool:
    try:
        size = os.path.getsize(path)
        if size < min_bytes:
            return False
        with open(path, "rb") as f:
            if f.read(2) != b"PK":
                return False
            f.seek(max(0, size - 2048))
            return b"PK\x05\x06" in f.read()
    except Exception:
        return False


def find_latest_lora_ckpt(ckpt_dir: str, prefix: str = "lora_nft") -> Optional[str]:
    cands = []
    for p in glob.glob(os.path.join(ckpt_dir, f"{prefix}_step_*.pt")):
        try:
            step = int(p.split("_step_")[-1].split(".")[0])
        except ValueError:
            continue
        if _ckpt_looks_valid(p):
            cands.append((step, p))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    return cands[0][1]


def manage_lora_checkpoints(ckpt_dir: str, max_keep: int, prefix: str = "lora_nft"):
    all_ck = []
    for p in glob.glob(os.path.join(ckpt_dir, f"{prefix}_step_*.pt")):
        try:
            all_ck.append((int(p.split("_step_")[-1].split(".")[0]), p))
        except ValueError:
            pass
    all_ck.sort()
    for _, path in all_ck[:-max_keep]:
        try:
            os.remove(path)
            print(f"🗑  removed {os.path.basename(path)}", flush=True)
        except OSError:
            pass


def collate_tag_ids(ids_list: List[torch.Tensor], pad_id: int = 0) -> torch.Tensor:
    """Cutlass/SDPA 8-aligned padding matching train.py & train_finetune.py."""
    maxn = max(int(t.numel()) for t in ids_list)
    maxn = ((maxn + 7) // 8) * 8
    out = torch.full((len(ids_list), maxn), pad_id, dtype=torch.long)
    for i, t in enumerate(ids_list):
        n = min(int(t.numel()), maxn)
        out[i, :n] = t[:n]
    return out


# ═══════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE (100% Exact Weight-Compatible Match to train_finetune.py)
# ═══════════════════════════════════════════════════════════════════════════
class SelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        assert channels % num_heads == 0
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm   = nn.GroupNorm(32, channels)
        self.qkv    = nn.Conv2d(channels, channels * 3, 1)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.proj   = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.n_heads, self.hd, H * W).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.rms_norm(q, (self.hd,), self.q_norm.weight.to(q.dtype), 1e-6)
        k = F.rms_norm(k, (self.hd,), self.k_norm.weight.to(k.dtype), 1e-6)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        assert channels % num_heads == 0
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm   = nn.GroupNorm(32, channels)
        self.to_q   = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_k   = nn.Linear(context_dim, channels, bias=False)
        self.to_v   = nn.Linear(context_dim, channels, bias=False)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x, context, attn_mask=None):
        B, C, H, W = x.shape
        h = self.norm(x)
        q = self.to_q(h).view(B, self.n_heads, self.hd, H * W).permute(0, 1, 3, 2)
        k = self.to_k(context).view(B, -1, self.n_heads, self.hd).permute(0, 2, 1, 3)
        v = self.to_v(context).view(B, -1, self.n_heads, self.hd).permute(0, 2, 1, 3)
        q = F.rms_norm(q, (self.hd,), self.q_norm.weight.to(q.dtype), 1e-6)
        k = F.rms_norm(k, (self.hd,), self.k_norm.weight.to(k.dtype), 1e-6)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.to_out(out)


class SpatialTransformer(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt   = use_ckpt
        self.self_attn  = SelfAttention(channels, num_heads)
        self.cross_attn = CrossAttention(channels, context_dim, num_heads)

    def _fwd(self, x, context=None, attn_mask=None):
        x = self.self_attn(x)
        if context is not None:
            x = self.cross_attn(x, context, attn_mask)
        return x

    def forward(self, x, context=None, attn_mask=None):
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                self._fwd, x, context, attn_mask, use_reentrant=False
            )
        return self._fwd(x, context, attn_mask)


class TagEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 768, layers: int = 2, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids):
        pad = ids.eq(0)
        x = self.emb(ids)
        x = self.tf(x, src_key_padding_mask=pad)
        x = self.norm(x)
        mask = (~pad)[:, None, None, :]
        return x, mask


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim, self.max_period = dim, max_period

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, dropout: float = 0.0, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.norm1   = nn.GroupNorm(32, in_ch)
        self.conv1   = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_mlp   = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.norm2   = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2   = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip    = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def _fwd(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_mlp(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return (h + self.skip(x)).contiguous()

    def forward(self, x, t_emb):
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._fwd, x, t_emb, use_reentrant=False)
        return self._fwd(x, t_emb)


class UNet(nn.Module):
    def __init__(self, cfg: GRPOConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        t_dim = cfg.model_channels * 4

        self.time_embed = nn.Sequential(
            TimestepEmbedding(cfg.model_channels),
            nn.Linear(cfg.model_channels, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.conv_in = nn.Conv2d(cfg.in_channels, cfg.model_channels, 3, padding=1)
        self.tag_encoder = TagEncoder(
            vocab_size, dim=cfg.tag_dim,
            layers=cfg.tag_tf_layers, heads=cfg.tag_tf_heads, dropout=0.0,
        )

        self.down_blocks = nn.ModuleList()
        chs, now_ch = [cfg.model_channels], cfg.model_channels
        for level, mult in enumerate(cfg.channel_mult):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks):
                blk = nn.ModuleList([
                    ResBlock(now_ch, out_ch, t_dim, cfg.dropout, cfg.use_checkpoint),
                    SpatialTransformer(out_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
                    if level in cfg.attention_levels else None,
                ])
                self.down_blocks.append(blk)
                now_ch = out_ch
                chs.append(now_ch)
            if level != len(cfg.channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([
                    nn.Conv2d(now_ch, now_ch, 3, stride=2, padding=1), None]))
                chs.append(now_ch)

        self.mid1     = ResBlock(now_ch, now_ch, t_dim, cfg.dropout, cfg.use_checkpoint)
        self.mid_attn = SpatialTransformer(now_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
        self.mid2     = ResBlock(now_ch, now_ch, t_dim, cfg.dropout, cfg.use_checkpoint)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mult))):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks + 1):
                blk = nn.ModuleList([
                    ResBlock(now_ch + chs.pop(), out_ch, t_dim, cfg.dropout, cfg.use_checkpoint),
                    SpatialTransformer(out_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
                    if level in cfg.attention_levels else None,
                ])
                self.up_blocks.append(blk)
                now_ch = out_ch
            if level != 0:
                self.up_blocks.append(nn.ModuleList([
                    nn.ConvTranspose2d(now_ch, now_ch, 4, stride=2, padding=1), None]))

        self.out = nn.Sequential(
            nn.GroupNorm(32, now_ch), nn.SiLU(),
            nn.Conv2d(now_ch, cfg.out_channels, 3, padding=1),
        )

    def forward(self, x, t, context=None, attn_mask=None):
        t_emb = self.time_embed(t)
        h = self.conv_in(x)
        skips = [h]

        for blk, attn in self.down_blocks:
            if isinstance(blk, nn.Conv2d):
                h = blk(h)
            else:
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, context, attn_mask)
            skips.append(h)

        h = self.mid1(h, t_emb)
        h = self.mid_attn(h, context, attn_mask)
        h = self.mid2(h, t_emb)

        for blk, attn in self.up_blocks:
            if isinstance(blk, nn.ConvTranspose2d):
                h = blk(h)
            else:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, context, attn_mask)
        return self.out(h)


def _strip_orig_mod(sd: dict) -> dict:
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd


def load_ema_weights_into_unet(
    unet: UNet,
    init_path: str,
    soup_base_path: Optional[str] = None,
    soup_alpha: float = 1.0,
    verbose: bool = True,
):
    """
    Loads EMA weights from `init_path` (e.g. unet_ft_step_0064000.pt).
    Optionally performs Model Soup linear merge with `soup_base_path` (e.g. unet_final.pt):
        W = soup_alpha * W_init + (1 - soup_alpha) * W_soup_base
    """
    def _extract_full_ema_sd(path: str) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = _strip_orig_mod(ckpt["model_state_dict"])
        if ckpt.get("ema_state_dict"):
            ema_sd = _strip_orig_mod(ckpt["ema_state_dict"])
            for k, v in ema_sd.items():
                if k in sd:
                    sd[k] = v
        return sd

    sd = _extract_full_ema_sd(init_path)
    if soup_base_path is not None and soup_alpha < 1.0:
        base_sd = _extract_full_ema_sd(soup_base_path)
        blended = {}
        for k in sd:
            if k in base_sd and sd[k].is_floating_point():
                blended[k] = (
                    soup_alpha * sd[k].float() + (1.0 - soup_alpha) * base_sd[k].float()
                ).to(sd[k].dtype)
            else:
                blended[k] = sd[k]
        sd = blended
        if verbose:
            print(
                f"✓ Model Soup initialized: {soup_alpha:.2f}*{os.path.basename(init_path)} "
                f"+ {1.0 - soup_alpha:.2f}*{os.path.basename(soup_base_path)}",
                flush=True,
            )
    else:
        if verbose:
            print(f"✓ Loaded base EMA weights from {init_path}", flush=True)

    unet.load_state_dict(sd, strict=True)


# ═══════════════════════════════════════════════════════════════════════════
# SELF-CONTAINED LORA (Linear + Conv2d) + ZERO-VRAM π_ref + LORA EMA
# ═══════════════════════════════════════════════════════════════════════════
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scale = alpha / float(r)
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + self.scale * delta

    @torch.no_grad()
    def merge_to_base(self, merge_alpha: float = 1.0) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features, self.base.out_features,
            bias=(self.base.bias is not None),
        )
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * (self.scale * merge_alpha)
        merged.weight.copy_((self.base.weight.float() + delta_w).to(self.base.weight.dtype))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, r: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scale = alpha / float(r)
        self.enabled = True
        self.lora_A = nn.Conv2d(
            base.in_channels, r,
            kernel_size=base.kernel_size, stride=base.stride,
            padding=base.padding, dilation=base.dilation, bias=False,
        )
        self.lora_B = nn.Conv2d(r, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        h = F.conv2d(
            x, self.lora_A.weight.to(x.dtype),
            stride=self.lora_A.stride, padding=self.lora_A.padding,
            dilation=self.lora_A.dilation,
        )
        delta = F.conv2d(h, self.lora_B.weight.to(x.dtype))
        return out + self.scale * delta

    @torch.no_grad()
    def merge_to_base(self, merge_alpha: float = 1.0) -> nn.Conv2d:
        merged = nn.Conv2d(
            self.base.in_channels, self.base.out_channels,
            kernel_size=self.base.kernel_size, stride=self.base.stride,
            padding=self.base.padding, dilation=self.base.dilation,
            bias=(self.base.bias is not None),
        )
        # lora_B: (out_c, r, 1, 1), lora_A: (r, in_c, kh, kw)
        wB = self.lora_B.weight.float().flatten(1)  # (out_c, r)
        wA = self.lora_A.weight.float().flatten(1)  # (r, in_c*kh*kw)
        delta_w = (wB @ wA).view_as(self.base.weight) * (self.scale * merge_alpha)
        merged.weight.copy_((self.base.weight.float() + delta_w).to(self.base.weight.dtype))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_unet_lora(
    unet: nn.Module,
    r: int = 32,
    alpha: float = 32.0,
    include_resblocks: bool = True,
) -> int:
    """Freezes EVERYTHING (including TagEncoder), injects LoRA into UNet attention (+ ResBlocks)."""
    for p in unet.parameters():
        p.requires_grad_(False)

    target_names = {"qkv", "proj", "to_q", "to_k", "to_v", "to_out"}
    if include_resblocks:
        target_names |= {"conv1", "conv2"}

    replaced = 0
    for full_name, module in list(unet.named_modules()):
        if full_name.startswith("tag_encoder"):
            continue  # NEVER adapt TagEncoder during RL!
        for child_name, child in list(module.named_children()):
            if child_name not in target_names:
                continue
            if isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
            elif isinstance(child, nn.Conv2d):
                setattr(module, child_name, LoRAConv2d(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


def merge_unet_lora_inplace(unet: nn.Module, merge_alpha: float = 1.0) -> int:
    """Bakes LoRA adapters back into standard UNet nn.Linear / nn.Conv2d modules."""
    merged_cnt = 0
    for _, module in list(unet.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv2d)):
                setattr(module, child_name, child.merge_to_base(merge_alpha=merge_alpha))
                merged_cnt += 1
    return merged_cnt


@contextlib.contextmanager
def disable_lora(model: nn.Module):
    """Zero-VRAM switch from policy π_θ -> frozen reference π_ref."""
    loras = [m for m in model.modules() if isinstance(m, (LoRALinear, LoRAConv2d))]
    for m in loras:
        m.enabled = False
    try:
        yield
    finally:
        for m in loras:
            m.enabled = True


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]):
    params = dict(model.named_parameters())
    missing = []
    with torch.no_grad():
        for n, v in sd.items():
            if n in params:
                params[n].copy_(v.to(params[n].device, dtype=params[n].dtype))
            else:
                missing.append(n)
    if missing:
        raise KeyError(f"Missing LoRA keys when loading checkpoint: {missing[:5]}")


class LoRAEMA:
    def __init__(self, model: nn.Module, decay: float = 0.99):
        self.decay = decay
        self.shadow = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @contextlib.contextmanager
    def applied(self, model: nn.Module):
        self.backup = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.backup[n] = p.detach().clone()
                    p.data.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad and n in self.backup:
                        p.data.copy_(self.backup[n])
            self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: Dict[str, torch.Tensor]):
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device, dtype=self.shadow[k].dtype))


class CosineSchedule:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.25):
        self.optimizer  = optimizer
        self.warmup     = max(1, warmup_steps)
        self.total      = max(self.warmup + 1, total_steps)
        self.min_ratio  = min_lr_ratio
        self.base_lrs   = [g["lr"] for g in optimizer.param_groups]
        self.step_count = 0
        self._set_lr(0)

    def _set_lr(self, step: int):
        if step < self.warmup:
            ratio = float(step + 1) / float(self.warmup)
        else:
            p = min(1.0, max(0.0, (step - self.warmup) / float(self.total - self.warmup)))
            ratio = self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base * ratio

    def step(self):
        self.step_count += 1
        self._set_lr(self.step_count)

    def state_dict(self):
        return {
            "step_count": self.step_count, "base_lrs": self.base_lrs,
            "warmup": self.warmup, "total": self.total, "min_ratio": self.min_ratio,
        }

    def load_state_dict(self, sd):
        self.step_count = sd["step_count"]
        self.base_lrs   = sd["base_lrs"]
        self.warmup     = sd["warmup"]
        self.total      = sd["total"]
        self.min_ratio  = sd["min_ratio"]
        self._set_lr(self.step_count)


# ═══════════════════════════════════════════════════════════════════════════
# EXACT CONVENTION-B (t: 0 -> 1) FLOW-GRPO SDE SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════
class FlowNFTScheduler:
    """
    Forward-process flow matching + deterministic ODE sampler for Convention B:
        x_t = t * x_data + (1 - t) * eps    (t=0 noise -> t=1 data, dt > 0)
        v_target = x_data - eps, time_shift = 1.5
    """
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        time_shift: float = 1.5,
        logit_normal_mean: float = 0.0,
        logit_normal_std: float = 1.0,
    ):
        self.T = num_train_timesteps
        self.time_shift = time_shift
        self.logit_mean = logit_normal_mean
        self.logit_std  = logit_normal_std

    def build_schedule(self, num_steps: int, device: torch.device) -> torch.Tensor:
        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
        if self.time_shift != 1.0:
            s = self.time_shift
            u = u / (s - (s - 1.0) * u)
        return u  # shape (num_steps + 1,), u[0]=0.0, u[-1]=1.0

    def sample_stratified_timesteps(self, K: int, B: int, device: torch.device) -> torch.Tensor:
        """
        Stratified shifted logit-normal timestep grid of shape (K, B) in [1, T-1].
        Exact marginal match to train.py/train_finetune.py with K-bin stratification
        covering early layout, mid-structure, and fine detail on every rollout!
        """
        edges = torch.arange(K, device=device, dtype=torch.float32)[:, None]
        p = (edges + torch.rand(K, B, device=device, dtype=torch.float32)) / float(K)
        p = p.clamp(0.005, 0.995)
        u = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0) * self.logit_std + self.logit_mean
        t_norm = torch.sigmoid(u)
        if self.time_shift != 1.0:
            s = self.time_shift
            t_norm = t_norm / (s - (s - 1.0) * t_norm)
        return (t_norm * self.T).long().clamp(1, self.T - 1)

    def add_noise_and_target(
        self, x_data: torch.Tensor, noise: torch.Tensor, t_int: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tn = (t_int.float() / float(self.T)).view(-1, 1, 1, 1)
        x_t = (1.0 - tn) * noise.float() + tn * x_data.float()
        v_target = x_data.float() - noise.float()
        return x_t, v_target, tn.view(-1)

    @torch.no_grad()
    def sample_ode(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        num_steps: int,
        device: torch.device,
        text_emb: torch.Tensor,
        uncond_emb: torch.Tensor,
        text_mask: torch.Tensor,
        uncond_mask: torch.Tensor,
        guidance_scale: float = 4.5,
        use_amp: bool = True,
    ) -> torch.Tensor:
        """Exact deterministic Euler ODE sampler matching train_finetune.py."""
        x = torch.randn(shape, device=device, dtype=torch.float32)
        u = self.build_schedule(num_steps, device)
        ts_float = u * float(self.T)

        combined_ctx = torch.cat([uncond_emb, text_emb], dim=0)
        combined_mask = torch.cat([uncond_mask, text_mask], dim=0)

        for k in range(num_steps):
            t_int = int(ts_float[k].item())
            dt = float((u[k + 1] - u[k]).item())
            t_batch = torch.full((shape[0],), t_int, device=device, dtype=torch.long)

            if guidance_scale > 1.0:
                x_in = torch.cat([x, x], dim=0)
                t_in = torch.cat([t_batch, t_batch], dim=0)
                with autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    v = model(x_in, t_in, combined_ctx, combined_mask)
                v_u, v_c = v.float().chunk(2)
                v_cfg = v_u + guidance_scale * (v_c - v_u)
            else:
                with autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    v_cfg = model(x, t_batch, text_emb, text_mask).float()
            x = x + v_cfg * dt
        return x


FlowGRPOScheduler = FlowNFTScheduler


# ═══════════════════════════════════════════════════════════════════════════
# FULL FLUX VAE DECODER (FP32, Decoder-Only -> ~196 MB, Zero NaNs on T4!)
# ═══════════════════════════════════════════════════════════════════════════
class FluxVAEDecoder:
    """
    Wraps full FLUX.1-schnell AutoencoderKL (decoder-only, FP32) or TAEF1.
    Why full FLUX VAE for Flow-GRPO? Prevents VAE-mismatch reward hacking!
    """
    def __init__(self, cfg: GRPOConfig, stats: dict, device: torch.device, use_taef1: bool = False):
        self.cfg = cfg
        self.device = device
        self.use_taef1 = use_taef1
        self.mean = stats["mean"].float().view(1, -1, 1, 1)
        self.std  = stats["std"].float().view(1, -1, 1, 1)

        if use_taef1:
            self.vae = AutoencoderTiny.from_pretrained(
                "madebyollin/taef1", torch_dtype=torch.float16
            ).eval()
        else:
            vae = AutoencoderKL.from_pretrained(
                cfg.flux_vae_repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
            ).eval()
            # Drop encoder weights -> cuts VRAM/RAM in half (~196 MB decoder-only!)
            if hasattr(vae, "encoder"):
                vae.encoder = None
            if hasattr(vae, "quant_conv"):
                vae.quant_conv = None
            self.vae = vae
        self.vae.requires_grad_(False)
        self.vae.to(self.device)

    def to(self, device):
        self.vae.to(device)
        return self

    @torch.no_grad()
    def decode(self, latents_norm: torch.Tensor, chunk_size: int = 4) -> torch.Tensor:
        """Returns float32 RGB images on CPU in [0, 1], shape (B, 3, H, W)."""
        self.vae.to(self.device)
        mean = self.mean.to(self.device)
        std  = self.std.to(self.device)
        outs = []
        for i in range(0, latents_norm.shape[0], chunk_size):
            z = latents_norm[i:i + chunk_size].to(self.device, dtype=torch.float32)
            z = z * std + mean
            if self.use_taef1:
                z = z - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR
                imgs = self.vae.decode(z.to(torch.float16)).sample.float()
            else:
                if self.cfg.vae_shift_mode == "divide_only":
                    # Matches train.py where z_stored = raw * scale (taef1 got z_stored - shift*scale)
                    z_raw = z / FLUX_SCALING_FACTOR
                elif self.cfg.vae_shift_mode == "diffusers_standard":
                    # Use if z_stored = (raw - shift) * scale
                    z_raw = (z / FLUX_SCALING_FACTOR) + FLUX_SHIFT_FACTOR
                else:
                    raise ValueError(f"Unknown vae_shift_mode: {self.cfg.vae_shift_mode}")
                imgs = self.vae.decode(z_raw).sample.float()
            outs.append((imgs / 2.0 + 0.5).clamp(0.0, 1.0).cpu())
        return torch.cat(outs, dim=0)


# ═══════════════════════════════════════════════════════════════════════════
# MULTI-AR FAITHFUL REWARD ENSEMBLE (WD-v3 + HPSv2.1 + Aesthetic-Shadow-v2)
# ═══════════════════════════════════════════════════════════════════════════
def _pad_to_square(imgs_01: torch.Tensor, pad_val: float) -> torch.Tensor:
    _, _, H, W = imgs_01.shape
    if H == W:
        return imgs_01
    S = max(H, W)
    pt = (S - H) // 2
    pb = S - H - pt
    pl = (S - W) // 2
    pr = S - W - pl
    return F.pad(imgs_01, (pl, pr, pt, pb), mode="constant", value=pad_val)


def danbooru_tags_to_clip_prompt(caption: str, max_tags: int = 30) -> str:
    """Converts Danbooru tags into clean CLIP/HPSv2.1 natural-ish prompt inside 77 tokens."""
    parts = []
    for raw in caption.split(","):
        t = raw.strip().lower().replace(" ", "_")
        if not t or t in CLIP_DROP_META_TAGS:
            continue
        parts.append(t.replace("_", " "))
        if len(parts) >= max_tags:
            break
    return "anime illustration, " + ", ".join(parts) if parts else "anime illustration"


class WDTaggerV3Reward:
    """
    SmilingWolf/wd-eva02-large-tagger-v3 (~0.6 GB FP16).
    Exact WD-v3 preprocessing: white square pad -> bicubic 448 -> [-1,1] -> BGR.
    Scores: exact prompt tag recall - 0.50*wrong_count - 0.50*split_screen/artifact.
    """
    def __init__(self, cfg: GRPOConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        csv_path = hf_hub_download(repo_id=cfg.wd_repo, filename="selected_tags.csv")
        self.tag_to_idx: Dict[str, int] = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader):
                name = row["name"].strip().lower().replace(" ", "_")
                self.tag_to_idx[name] = row_idx

        self.count_tag_ids = {t: self.tag_to_idx[t] for t in COUNT_TAGS if t in self.tag_to_idx}
        self.artifact_tag_ids = {
            t: self.tag_to_idx[t] for t in MULTI_AR_ARTIFACT_TAGS if t in self.tag_to_idx
        }

        self.model = timm.create_model(f"hf-hub:{cfg.wd_repo}", pretrained=True)
        self.model.eval().half()
        self.model.requires_grad_(False)
        self.model.to(self.device)

    def _preprocess(self, imgs_01: torch.Tensor) -> torch.Tensor:
        sq = _pad_to_square(imgs_01, pad_val=1.0)  # Solid WHITE pad (WD-v3 spec!)
        x = F.interpolate(sq, size=(448, 448), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = (x - 0.5) / 0.5
        x = x[:, [2, 1, 0], :, :]  # RGB -> BGR (WD-v3 spec!)
        return x

    @torch.no_grad()
    def score(
        self,
        imgs_01: torch.Tensor,
        captions: List[str],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """imgs_01: (N, 3, H, W) CPU float32 [0,1]. Returns (N,) FP32 scores + diagnostics."""
        self.model.to(self.device)
        all_probs = []
        bs = self.cfg.wd_micro_bs
        for i in range(0, imgs_01.shape[0], bs):
            x = self._preprocess(imgs_01[i:i + bs].to(self.device)).half()
            with autocast("cuda", dtype=torch.float16):
                logits = self.model(x).float()
            all_probs.append(torch.sigmoid(logits).cpu())
        probs = torch.cat(all_probs, dim=0)  # (N, V_wd)

        scores = torch.zeros(len(captions), dtype=torch.float32)
        pos_list, cnt_pen_list, art_pen_list = [], [], []

        for i, cap in enumerate(captions):
            p_row = probs[i]
            raw_tags = {
                t.strip().lower().replace(" ", "_").replace("\\(", "(").replace("\\)", ")")
                for t in cap.split(",") if t.strip()
            }
            matched_ids = [self.tag_to_idx[t] for t in raw_tags if t in self.tag_to_idx]
            r_pos = float(p_row[matched_ids].mean().item()) if matched_ids else 0.0

            # Mutually-exclusive character count consistency penalty
            prompt_counts = raw_tags & set(self.count_tag_ids.keys())
            if prompt_counts:
                wrong_c_ids = [idx for t, idx in self.count_tag_ids.items() if t not in prompt_counts]
                p_wrong_c = float(p_row[wrong_c_ids].max().item()) if wrong_c_ids else 0.0
            else:
                p_wrong_c = 0.0

            # Multi-AR split-screen / multiple_views / comic panel artifact penalty
            allow_blur = bool(raw_tags & BOKEH_EXEMPT_TAGS)
            unwanted_a_ids = [
                idx for t, idx in self.artifact_tag_ids.items()
                if (t not in raw_tags) and not (t == "blurry" and allow_blur)
            ]
            p_art = float(p_row[unwanted_a_ids].max().item()) if unwanted_a_ids else 0.0

            scores[i] = r_pos - self.cfg.wd_count_pen * p_wrong_c - self.cfg.wd_artifact_pen * p_art
            pos_list.append(r_pos)
            cnt_pen_list.append(p_wrong_c)
            art_pen_list.append(p_art)

        diag = {
            "wd_pos": float(np.mean(pos_list)),
            "wd_wrong_count": float(np.mean(cnt_pen_list)),
            "wd_artifact": float(np.mean(art_pen_list)),
        }
        return scores, diag


class AestheticShadowV2Reward:
    """
    RE-N-Y/aesthetic-shadow-v2 (1.1B ViT, ~2.2 GB FP16).
    Pad-to-square (never squashes 9:16/16:9!), micro_bs=2 for T4 VRAM safety,
    returns smooth clamped log-odds (logit_hq - logit_lq) instead of saturated probs!
    """
    def __init__(self, cfg: GRPOConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(cfg.aes_repo)
        self.model = AutoModelForImageClassification.from_pretrained(
            cfg.aes_repo, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).eval()
        self.model.requires_grad_(False)
        self.model.to(self.device)

        # Dynamically read target size & normalization from processor config
        sz = getattr(self.processor, "size", 1024)
        if hasattr(sz, "get"):
            h = sz.get("height") or sz.get("shortest_edge") or 1024
            w = sz.get("width")  or sz.get("shortest_edge") or 1024
            self.target_h, self.target_w = int(h), int(w)
        elif hasattr(sz, "height") or hasattr(sz, "shortest_edge"):
            h = getattr(sz, "height", None) or getattr(sz, "shortest_edge", None) or 1024
            w = getattr(sz, "width",  None) or getattr(sz, "shortest_edge", None) or 1024
            self.target_h, self.target_w = int(h), int(w)
        else:
            self.target_h = self.target_w = int(sz)

        mean = getattr(self.processor, "image_mean", [0.5, 0.5, 0.5])
        std  = getattr(self.processor, "image_std",  [0.5, 0.5, 0.5])
        self.img_mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.img_std  = torch.tensor(std,  dtype=torch.float32).view(1, 3, 1, 1)

        # Dynamically resolve hq / lq indices from id2label
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.hq_idx, self.lq_idx = None, None
        for idx, lbl in id2label.items():
            if "hq" in lbl or "high" in lbl or lbl == "aesthetic":
                self.hq_idx = idx
            elif "lq" in lbl or "low" in lbl:
                self.lq_idx = idx
        if self.hq_idx is None:
            raise ValueError(f"Could not find 'hq' label in {cfg.aes_repo} id2label={id2label}")

    def _preprocess(self, imgs_01: torch.Tensor) -> torch.Tensor:
        sq = _pad_to_square(imgs_01, pad_val=0.5)
        x = F.interpolate(
            sq, size=(self.target_h, self.target_w),
            mode="bicubic", align_corners=False, antialias=True,
        ).clamp(0.0, 1.0)
        return (x - self.img_mean.to(x.device)) / self.img_std.to(x.device)

    @torch.no_grad()
    def score(self, imgs_01: torch.Tensor) -> torch.Tensor:
        self.model.to(self.device)
        outs = []
        bs = self.cfg.aes_micro_bs
        for i in range(0, imgs_01.shape[0], bs):
            x = self._preprocess(imgs_01[i:i + bs].to(self.device)).half()
            with autocast("cuda", dtype=torch.float16):
                logits = self.model(pixel_values=x).logits.float()
            if self.lq_idx is not None:
                log_odds = logits[:, self.hq_idx] - logits[:, self.lq_idx]
            else:
                log_odds = logits[:, self.hq_idx]
            outs.append(log_odds.clamp(-self.cfg.aes_logit_clip, self.cfg.aes_logit_clip).cpu())
        return torch.cat(outs, dim=0)


class HPSv21Reward:
    """
    HPSv2.1 (OpenCLIP ViT-H/14, ~2.0 GB FP16) loaded directly via open_clip + HF Hub
    (zero broken hpsv2 pip package!). Uses Multi-AR weighted views so 9:16 & 16:9
    never lose 45.5% of the canvas to CLIP CenterCrop!
    """
    def __init__(self, cfg: GRPOConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        ckpt_path = hf_hub_download(repo_id=cfg.hps_repo, filename=cfg.hps_filename)
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=None, precision="fp16", device="cpu"
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if any(k.startswith("module.") for k in sd):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        miss, unexp = model.load_state_dict(sd, strict=False)
        if miss:
            print(f"  ⚠ HPSv2.1 missing keys ({len(miss)}): {miss[:4]}", flush=True)
        del ckpt, sd
        gc.collect()
        self.model = model.eval().half()
        for _m in self.model.modules():
            if isinstance(_m, nn.LayerNorm):
                _m.float()
        self.model.requires_grad_(False)
        self.model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        self.clip_std  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    def _multi_ar_views(self, imgs_01: torch.Tensor, bucket_id: int) -> List[Tuple[float, torch.Tensor]]:
        # 2-view AR-aware scoring: 0.65 full letterbox (global composition) +
        # 0.35 single primary-subject crop (upper-center for tall portraits, center for wide).
        _, _, H, W = imgs_01.shape
        sq = _pad_to_square(imgs_01, pad_val=0.5)
        full_224 = F.interpolate(sq, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        if bucket_id == 2 or H == W:
            return [(1.0, full_224)]
        S = min(H, W)
        top = int((H - S) * 0.20) if H > W else 0
        left = (W - S) // 2 if W > H else 0
        crop = imgs_01[:, :, top:top + S, left:left + S]
        crop_224 = F.interpolate(crop, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        return [(0.65, full_224), (0.35, crop_224)]

    @torch.no_grad()
    def score(self, imgs_01: torch.Tensor, captions: List[str], bucket_id: int) -> torch.Tensor:
        self.model.to(self.device)
        mean = self.clip_mean.to(self.device)
        std  = self.clip_std.to(self.device)

        clip_prompts = [danbooru_tags_to_clip_prompt(c) for c in captions]
        tokens = self.tokenizer(clip_prompts).to(self.device)
        txt_feats = []
        bs = self.cfg.hps_micro_bs
        for i in range(0, len(clip_prompts), bs):
            tf = self.model.encode_text(tokens[i:i + bs]).float()
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            txt_feats.append(tf)
        txt_feat = torch.cat(txt_feats, dim=0)  # (N, D)

        total_scores = torch.zeros(imgs_01.shape[0], device=self.device, dtype=torch.float32)
        views = self._multi_ar_views(imgs_01, bucket_id)
        for weight, view_imgs in views:
            img_feats = []
            for i in range(0, view_imgs.shape[0], bs):
                x = ((view_imgs[i:i + bs].to(self.device) - mean) / std).half()
                vf = self.model.encode_image(x).float()
                vf = vf / vf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                img_feats.append(vf)
            img_feat = torch.cat(img_feats, dim=0)
            total_scores += weight * (100.0 * (img_feat * txt_feat).sum(dim=-1))

        return total_scores.cpu()


class MultiRewardEnsemble:
    """
    Coordinates WD-v3 + HPSv2.1 + Aesthetic-Shadow-v2 with strict CPU offloading
    and Per-Reward Group Normalization (preventing scale dominance!).
    """
    def __init__(self, cfg: GRPOConfig, device: torch.device, is_main: bool = True):
        self.cfg = cfg
        self.device = device
        if is_main:
            print("Loading 3-Model Multi-AR Reward Ensemble (FP16, CPU-resident)...", flush=True)
        self.wd  = WDTaggerV3Reward(cfg, device) if cfg.w_wd > 0 else None
        self.hps = HPSv21Reward(cfg, device)     if cfg.w_hps > 0 else None
        self.aes = AestheticShadowV2Reward(cfg, device) if cfg.w_aes > 0 else None
        if is_main:
            print("  ✓ Reward ensemble loaded cleanly.", flush=True)

    @torch.no_grad()
    def score_and_compute_advantages(
        self,
        imgs_01: torch.Tensor,
        captions: List[str],
        bucket_id: int,
        num_prompts: int,
        group_size: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        assert imgs_01.shape[0] == num_prompts * group_size
        metrics: Dict[str, float] = {}
        raw_rewards: Dict[str, Tuple[float, torch.Tensor]] = {}

        if self.wd is not None:
            r_wd, wd_diag = self.wd.score(imgs_01, captions)
            raw_rewards["wd"] = (self.cfg.w_wd, r_wd)
            metrics["r_wd"] = float(r_wd.mean().item())
            metrics.update(wd_diag)
            torch.cuda.empty_cache()

        if self.hps is not None:
            r_hps = self.hps.score(imgs_01, captions, bucket_id)
            raw_rewards["hps"] = (self.cfg.w_hps, r_hps)
            metrics["r_hps"] = float(r_hps.mean().item())
            torch.cuda.empty_cache()

        if self.aes is not None:
            r_aes = self.aes.score(imgs_01)
            raw_rewards["aes"] = (self.cfg.w_aes, r_aes)
            metrics["r_aes"] = float(r_aes.mean().item())
            torch.cuda.empty_cache()

        # Per-Reward Group Normalization -> combine -> clip [-5, +5]
        combined_adv = torch.zeros(num_prompts, group_size, dtype=torch.float32)
        total_w = sum(w for w, _ in raw_rewards.values())
        zero_var_groups = 0
        total_groups = 0

        std_floors = {"wd": 0.05, "hps": 0.50, "aes": 0.50}
        for name, (w, r_vec) in raw_rewards.items():
            r_grp = r_vec.view(num_prompts, group_size)
            mu = r_grp.mean(dim=1, keepdim=True)
            sd = r_grp.std(dim=1, unbiased=False, keepdim=True)
            valid = sd > self.cfg.zero_std_eps
            denom = sd.clamp(min=std_floors.get(name, 1e-4))
            norm_adv = torch.where(valid, (r_grp - mu) / denom, torch.zeros_like(r_grp))
            combined_adv += (w / max(total_w, 1e-8)) * norm_adv
            metrics[f"r_{name}_grp_std"] = float(sd.mean().item())
            zero_var_groups += int((~valid).sum().item())
            total_groups += num_prompts

        combined_adv = combined_adv.clamp(-self.cfg.adv_clip, self.cfg.adv_clip).view(-1)
        metrics["zero_var_group_frac"] = float(zero_var_groups) / max(1, total_groups)
        metrics["adv_abs_mean"] = float(combined_adv.abs().mean().item())
        return combined_adv, metrics


# ═══════════════════════════════════════════════════════════════════════════
# HELD-OUT GOLD EVALUATOR (PickScore_v1 + DINOv2 Diversity — Rank 0 Only!)
# ═══════════════════════════════════════════════════════════════════════════
class HeldOutGoldEvaluator:
    """
    Lazy-loaded ONLY on Rank 0 during eval steps so Kaggle's 30 GB host RAM
    is never doubled across DDP processes. NEVER used for RL gradients!
    """
    def __init__(self, cfg: GRPOConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.pick_proc = None
        self.pick_model = None
        self.dino_model = None
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        self.clip_std  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        self.imgnet_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.imgnet_std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _ensure_loaded(self):
        if self.pick_model is None:
            print("  [Gold Eval] Loading PickScore_v1 + DINOv2-base (Rank 0 only)...", flush=True)
            self.pick_proc = AutoProcessor.from_pretrained(self.cfg.pickscore_proc_repo)
            self.pick_model = AutoModel.from_pretrained(
                self.cfg.pickscore_repo, torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).eval()
            self.pick_model.requires_grad_(False)
            self.dino_model = AutoModel.from_pretrained(
                self.cfg.dinov2_repo, torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).eval()
            self.dino_model.requires_grad_(False)

    @torch.no_grad()
    def score_pickscore(self, imgs_01: torch.Tensor, captions: List[str]) -> float:
        self._ensure_loaded()
        self.pick_model.to(self.device)
        mean = self.clip_mean.to(self.device)
        std  = self.clip_std.to(self.device)

        sq = _pad_to_square(imgs_01, pad_val=0.5)
        x_224 = F.interpolate(sq, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        prompts = [danbooru_tags_to_clip_prompt(c) for c in captions]

        scores = []
        bs = 8
        for i in range(0, len(prompts), bs):
            pv = ((x_224[i:i + bs].to(self.device) - mean) / std).half()
            ti = self.pick_proc(
                text=prompts[i:i + bs], padding=True, truncation=True,
                max_length=77, return_tensors="pt",
            ).to(self.device)
            im_out = self.pick_model.get_image_features(pixel_values=pv)
            im_e = (im_out.pooler_output if hasattr(im_out, "pooler_output") else im_out).float()
            tx_out = self.pick_model.get_text_features(
                input_ids=ti.input_ids, attention_mask=ti.attention_mask
            )
            tx_e = (tx_out.pooler_output if hasattr(tx_out, "pooler_output") else tx_out).float()
            im_e = im_e / im_e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            tx_e = tx_e / tx_e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sc = self.pick_model.logit_scale.exp().float() * (im_e * tx_e).sum(dim=-1)
            scores.append(sc.cpu())
        self.pick_model.to("cpu")
        torch.cuda.empty_cache()
        return float(torch.cat(scores).mean().item())

    @torch.no_grad()
    def score_dinov2_diversity(self, imgs_01: torch.Tensor, n_prompts: int, n_seeds: int) -> float:
        """Mean intra-prompt pairwise cosine distance (1 - cos) across seeds. Drops => mode collapse!"""
        self._ensure_loaded()
        self.dino_model.to(self.device)
        mean = self.imgnet_mean.to(self.device)
        std  = self.imgnet_std.to(self.device)

        sq = _pad_to_square(imgs_01, pad_val=0.5)
        x_224 = F.interpolate(sq, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)

        embs = []
        for i in range(0, x_224.shape[0], 8):
            pv = ((x_224[i:i + 8].to(self.device) - mean) / std).half()
            out = self.dino_model(pixel_values=pv).last_hidden_state[:, 0, :].float()
            out = out / out.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            embs.append(out.cpu())
        self.dino_model.to("cpu")
        torch.cuda.empty_cache()

        E = torch.cat(embs, dim=0).view(n_prompts, n_seeds, -1)
        dists = []
        for p in range(n_prompts):
            sim = E[p] @ E[p].T  # (S, S)
            mask = ~torch.eye(n_seeds, dtype=torch.bool)
            dists.append(float((1.0 - sim[mask]).mean().item()))
        return float(np.mean(dists))

    def unload(self):
        self.pick_model = None
        self.pick_proc  = None
        self.dino_model = None
        _trim_host_ram()
        torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════
# BUCKET-STRATIFIED PROMPT MANAGER + WEIGHTED MULTI-BUCKET DECK
# ═══════════════════════════════════════════════════════════════════════════
def _norm_caption_key(cap: str) -> frozenset:
    return frozenset(t.strip().lower().replace(" ", "_") for t in cap.split(",") if t.strip())


def build_bucket_prompt_pools(
    cfg: GRPOConfig,
    cache_dir: str,
    is_main: bool,
    is_ddp: bool,
) -> Tuple[Dict[int, List[str]], List[str], Dict[int, List[str]]]:
    """
    Downloads tags_aesthetic.jsonl + val_tags.jsonl from dataset_repo and builds:
      - train_by_bucket[0..4]: 10-60 tag captions matched to each bucket's natural AR
      - neutral_pool: framing-neutral captions for 15% cross-bucket robustness
      - eval_by_bucket[0..4]: held-out prompts from val_tags.jsonl (strictly excluded from train!)
    """
    os.makedirs(cache_dir, exist_ok=True)
    train_tags_path = os.path.join(cache_dir, "tags_aesthetic.jsonl")
    val_tags_path   = os.path.join(cache_dir, "val_tags.jsonl")

    if is_main:
        for fn, lp in (("tags_aesthetic.jsonl", train_tags_path), ("val_tags.jsonl", val_tags_path)):
            if not os.path.exists(lp):
                hf_hub_download(repo_id=cfg.dataset_repo, repo_type="dataset",
                                filename=fn, local_dir=cache_dir)
    if is_ddp:
        dist.barrier()

    # Build strict exclusion set (eval grids + val_tags.jsonl)
    excluded = set()
    for p in cfg.shared_sample_prompts:
        excluded.add(_norm_caption_key(p))
    for b_list in cfg.bucket_sample_prompts.values():
        for p in b_list:
            excluded.add(_norm_caption_key(p))

    eval_by_bucket: Dict[int, List[str]] = {b: [] for b in cfg.buckets}
    if os.path.exists(val_tags_path):
        with open(val_tags_path, "r") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    cap = r["caption"]
                    shard = str(r["shard"])
                    excluded.add(_norm_caption_key(cap))
                    for b in cfg.buckets:
                        if f"bucket_{b}" in shard:
                            eval_by_bucket[b].append(cap)
                            break
                except Exception:
                    continue

    train_by_bucket: Dict[int, List[str]] = {b: [] for b in cfg.buckets}
    neutral_pool: List[str] = []
    seen_train = set()

    with open(train_tags_path, "r") as f:
        for line in f:
            try:
                r = json.loads(line)
                cap = r["caption"]
                shard = str(r["shard"])
            except Exception:
                continue
            tags = [t.strip().lower().replace(" ", "_") for t in cap.split(",") if t.strip()]
            if not (10 <= len(tags) <= 60):
                continue
            key = frozenset(tags)
            if key in excluded or key in seen_train:
                continue
            seen_train.add(key)

            b_hit = None
            for b in cfg.buckets:
                if f"bucket_{b}_" in shard:
                    b_hit = b
                    break
            if b_hit is None:
                continue
            train_by_bucket[b_hit].append(cap)
            if not (key & FRAMING_SPECIFIC_TAGS) and len(neutral_pool) < 40_000:
                neutral_pool.append(cap)

    # Deterministic global shuffle
    rng = random.Random(cfg.seed)
    for b in cfg.buckets:
        rng.shuffle(train_by_bucket[b])
        rng.shuffle(eval_by_bucket[b])
    rng.shuffle(neutral_pool)

    if is_main:
        counts = "  ".join(f"b{b}={len(train_by_bucket[b]):,}" for b in cfg.buckets)
        print(f"✓ Prompt pools built (strictly excluding val/eval): {counts} | neutral={len(neutral_pool):,}", flush=True)
    return train_by_bucket, neutral_pool, eval_by_bucket


class BucketDeck:
    """Weighted 50-step shuffled deck with no back-to-back identical bucket streaks."""
    def __init__(self, weights: Dict[int, float], seed: int = 67):
        self.weights = weights
        self.seed = seed
        self.step_idx = 0
        self.deck: List[int] = []
        self._refill(0)

    def _refill(self, cycle: int):
        rng = random.Random(self.seed + cycle * 1337)
        counts = {b: max(1, int(round(w * 50))) for b, w in sorted(self.weights.items())}
        total = sum(counts.values())
        deck, prev = [], None
        for _ in range(total):
            cands = [b for b, c in counts.items() if c > 0 and b != prev]
            if not cands:
                cands = [b for b, c in counts.items() if c > 0]
            max_c = max(counts[b] for b in cands)
            top = [b for b in cands if counts[b] == max_c]
            chosen = rng.choice(top)
            deck.append(chosen)
            counts[chosen] -= 1
            prev = chosen
        self.deck = deck

    def next_bucket(self) -> int:
        cycle = self.step_idx // len(self.deck)
        pos   = self.step_idx % len(self.deck)
        if pos == 0 and self.step_idx > 0:
            self._refill(cycle)
        b = self.deck[pos]
        self.step_idx += 1
        return b

    def set_step(self, step_idx: int):
        self.step_idx = step_idx
        self._refill(step_idx // len(self.deck))


# ═══════════════════════════════════════════════════════════════════════════
# FLOW-GRPO TRAINER
# ═══════════════════════════════════════════════════════════════════════════
class DiffusionNFTTrainer:
    """
    Forward-process online DiffusionNFT trainer (ICLR 2026 Oral, Convention B):
      1. Soft-EMA old_policy generates crisp deterministic ODE latents x_1.
      2. Full FLUX FP32 VAE decodes x_1 -> 3-model orthogonal reward ensemble ->
         centered optimality probabilities r in [0, 1].
      3. Stratified shifted logit-normal forward flow matching optimizes:
             v_pos = (1 - beta) * v_old + beta * v_theta
             v_neg = (1 + beta) * v_old - beta * v_theta
             L_NFT = adapt_w * [r * MSE(v_pos, v) + (1 - r) * MSE(v_neg, v)]
         + dual-branch KL anchor 0.5 * beta_kl * (MSE(v_c, v_ref_c) + MSE(v_u, v_ref_u)).
    """
    def __init__(
        self,
        raw_unet: UNet,
        ddp_model: nn.Module,
        cfg: NFTConfig,
        vocab: Dict[str, int],
        stats: dict,
        vae_dec: FluxVAEDecoder,
        rewards: MultiRewardEnsemble,
        gold_eval: Optional[HeldOutGoldEvaluator],
        device: torch.device,
        rank: int,
        world_size: int,
        is_main: bool,
        is_ddp: bool,
        logger: Optional[Logger],
        local_ckpt_dir: str,
        local_sample_dir: str,
        hf_sync: Optional[HFSync],
    ):
        self.raw_unet   = raw_unet
        self.ddp_model  = ddp_model
        self.cfg        = cfg
        self.vocab      = vocab
        self.stats      = stats
        self.vae_dec    = vae_dec
        self.rewards    = rewards
        self.gold_eval  = gold_eval
        self.device     = device
        self.rank       = rank
        self.world_size = world_size
        self.is_main    = is_main
        self.is_ddp     = is_ddp
        self.logger     = logger
        self.local_ckpt_dir   = local_ckpt_dir
        self.local_sample_dir = local_sample_dir
        self.hf_sync    = hf_sync

        self.sched = FlowNFTScheduler(
            cfg.num_train_timesteps, cfg.time_shift,
            cfg.logit_normal_mean, cfg.logit_normal_std,
        )

        lora_params = [p for p in raw_unet.parameters() if p.requires_grad]
        assert len(lora_params) > 0, "No trainable LoRA parameters found!"
        self.opt = torch.optim.AdamW(
            lora_params,
            lr=cfg.learning_rate,
            betas=cfg.betas,
            eps=1e-8,
            weight_decay=cfg.weight_decay,
        )
        self.lr_sched = CosineSchedule(
            self.opt, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio
        )
        self.scaler = GradScaler("cuda") if cfg.use_amp else None

        # Dual LoRA EMAs: fast old_policy for smooth on-policy rollouts, slower eval_ema for Gold Eval/export
        self.old_ema = LoRAEMA(raw_unet, cfg.old_ema_decay)
        self.ema     = LoRAEMA(raw_unet, cfg.ema_decay) if cfg.use_ema else None

        self.global_step     = 0
        self.best_gold_score = -float("inf")
        self.step0_div_ref: Dict[int, float] = {}

    def _parse_prompt_to_ids(self, prompt: str) -> torch.Tensor:
        raw = [t.strip().lower().replace(" ", "_") for t in prompt.split(",") if t.strip()]
        seen, ids = set(), []
        for t in raw:
            if t not in seen:
                seen.add(t)
                if t in self.vocab:
                    ids.append(self.vocab[t])
        if not ids:
            return torch.tensor([1], dtype=torch.long)
        return torch.tensor(ids[:self.cfg.tag_max_len], dtype=torch.long)

    @torch.no_grad()
    def _encode_prompts_frozen(
        self, prompts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """TagEncoder is 100% frozen -> encode once per prompt and reuse across all G rollouts & K timesteps."""
        self.raw_unet.tag_encoder.eval()
        tag_ids = collate_tag_ids([self._parse_prompt_to_ids(p) for p in prompts]).to(self.device)
        uncond_ids = torch.zeros_like(tag_ids)
        uncond_ids[:, 0] = 1
        with autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
            text_emb, text_mask     = self.raw_unet.tag_encoder(tag_ids)
            uncond_emb, uncond_mask = self.raw_unet.tag_encoder(uncond_ids)
        return text_emb, text_mask, uncond_emb, uncond_mask

    @torch.no_grad()
    def _predict_v_cfg_eval(
        self,
        x: torch.Tensor,
        t_int: int,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        uncond_emb: torch.Tensor,
        uncond_mask: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """Chunked CFG forward (no grad, FP16 UNet -> FP32 velocity)."""
        B = x.shape[0]
        g = self.cfg.cfg_scale
        outs = []
        for i in range(0, B, chunk_size):
            xb = x[i:i + chunk_size]
            tb = torch.full((xb.shape[0],), t_int, device=self.device, dtype=torch.long)
            if g > 1.0:
                x_in = torch.cat([xb, xb], dim=0)
                t_in = torch.cat([tb, tb], dim=0)
                ctx_in = torch.cat([uncond_emb[i:i + chunk_size], text_emb[i:i + chunk_size]], dim=0)
                msk_in = torch.cat([uncond_mask[i:i + chunk_size], text_mask[i:i + chunk_size]], dim=0)
                with autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
                    v = self.raw_unet(x_in, t_in, ctx_in, msk_in)
                v_u, v_c = v.float().chunk(2)
                outs.append(v_u + g * (v_c - v_u))
            else:
                with autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
                    v_c = self.raw_unet(xb, tb, text_emb[i:i + chunk_size], text_mask[i:i + chunk_size])
                outs.append(v_c.float())
        return torch.cat(outs, dim=0)

    def _fwd_branches(
        self,
        xk_b: torch.Tensor,
        tb_b: torch.Tensor,
        t_emb_b: torch.Tensor,
        t_msk_b: torch.Tensor,
        u_emb_b: torch.Tensor,
        u_msk_b: torch.Tensor,
        with_grad: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Unified FP16 UNet -> FP32 velocity forward for pi_old, pi_ref, and pi_theta.
        Returns (v_main, v_c, v_u):
          - If train_cfg and cfg_scale > 1.0: v_main = v_u + g * (v_c - v_u), v_c, v_u
          - Else: v_main = v_c, v_c, None
        """
        net = self.ddp_model if with_grad else self.raw_unet
        grad_ctx = contextlib.nullcontext() if with_grad else torch.no_grad()
        g = self.cfg.cfg_scale

        with grad_ctx:
            if self.cfg.train_cfg and g > 1.0:
                x_in = torch.cat([xk_b, xk_b], dim=0)
                t_in = torch.cat([tb_b, tb_b], dim=0)
                ctx_in = torch.cat([u_emb_b, t_emb_b], dim=0)
                msk_in = torch.cat([u_msk_b, t_msk_b], dim=0)
                with autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
                    v_both = net(x_in, t_in, ctx_in, msk_in)
                v_u, v_c = v_both.float().chunk(2)
                return v_u + g * (v_c - v_u), v_c, v_u
            with autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
                v_c = net(xk_b, tb_b, t_emb_b, t_msk_b).float()
            return v_c, v_c, None

    @staticmethod
    def advantages_to_optimality_r(
        advantages: torch.Tensor,
        num_prompts: int,
        group_size: int,
        adv_scale: float,
    ) -> torch.Tensor:
        """
        Maps per-reward-normalized group advantages -> centered optimality probs r in [0, 1].
        Re-centers clamped advantages within each prompt group so sum_j (2*r_ij - 1) ~ 0
        even when a single outlier rollout is clipped.
        """
        a_grp = advantages.view(num_prompts, group_size).float()
        a_scaled = (a_grp / max(float(adv_scale), 1e-4)).clamp(-1.0, 1.0)
        a_centered = (a_scaled - a_scaled.mean(dim=1, keepdim=True)).clamp(-1.0, 1.0)
        return (0.5 + 0.5 * a_centered).clamp(0.0, 1.0).view(-1)

    @torch.no_grad()
    def rollout_ode_group(self, prompts: List[str], bucket_id: int) -> dict:
        """
        Generates clean deterministic Euler ODE latents x_1 using soft-EMA old_policy.
        Stores ONLY final_latents on CPU (zero multi-step trajectory RAM bloat!).
        """
        self.raw_unet.eval()
        P = len(prompts)
        G = self.cfg.group_size
        B = P * G
        C, H, W = BUCKET_LATENT_SHAPES[bucket_id]
        T_steps = self.cfg.rollout_steps

        t_emb_p, t_msk_p, u_emb_p, u_msk_p = self._encode_prompts_frozen(prompts)
        text_emb    = t_emb_p.repeat_interleave(G, dim=0)
        text_mask   = t_msk_p.repeat_interleave(G, dim=0)
        uncond_emb  = u_emb_p.repeat_interleave(G, dim=0)
        uncond_mask = u_msk_p.repeat_interleave(G, dim=0)
        captions_rep = [p for p in prompts for _ in range(G)]

        u = self.sched.build_schedule(T_steps, self.device)
        ts_float = u * float(self.sched.T)
        x = torch.randn((B, C, H, W), device=self.device, dtype=torch.float32)

        with self.old_ema.applied(self.raw_unet):
            for k in range(T_steps):
                t_int = int(ts_float[k].item())
                dt = float((u[k + 1] - u[k]).item())
                v_cfg = self._predict_v_cfg_eval(
                    x, t_int, text_emb, text_mask, uncond_emb, uncond_mask,
                    chunk_size=self.cfg.rollout_chunk_size,
                )
                x = x + v_cfg * dt

        return {
            "final_latents": x.cpu(),
            "text_emb": text_emb,
            "text_mask": text_mask,
            "uncond_emb": uncond_emb,
            "uncond_mask": uncond_mask,
            "captions_rep": captions_rep,
            "num_prompts": P,
            "group_size": G,
            "bucket_id": bucket_id,
        }

    def nft_step(
        self,
        prompts: List[str],
        bucket_id: int,
        override_r_prob: Optional[torch.Tensor] = None,
        do_optim_step: bool = True,
    ) -> Dict[str, float]:
        """Full DiffusionNFT iteration: ODE Rollout -> FP32 VAE -> Multi-Reward -> Forward NFT Update."""
        t0 = time.time()

        # ── 1. Clean Deterministic ODE Rollout (under old_ema) ──
        t_roll = time.time()
        roll = self.rollout_ode_group(prompts, bucket_id)
        dt_roll = time.time() - t_roll

        # ── 2. Full FLUX VAE Decode (FP32) + 3. Orthogonal Rewards ──
        if override_r_prob is None:
            t_vae = time.time()
            imgs_01 = self.vae_dec.decode(roll["final_latents"], chunk_size=self.cfg.vae_decode_bs)
            torch.cuda.empty_cache()
            dt_vae = time.time() - t_vae

            t_rew = time.time()
            advantages, r_metrics = self.rewards.score_and_compute_advantages(
                imgs_01, roll["captions_rep"], bucket_id, roll["num_prompts"], roll["group_size"]
            )
            del imgs_01
            torch.cuda.empty_cache()
            dt_rew = time.time() - t_rew

            r_prob = self.advantages_to_optimality_r(
                advantages, roll["num_prompts"], roll["group_size"], self.cfg.nft_adv_scale
            )
        else:
            dt_vae, dt_rew = 0.0, 0.0
            r_metrics = {}
            r_prob = override_r_prob.float().cpu()

        # ── 4. Forward-Process DiffusionNFT Optimization ──
        t_opt = time.time()
        B = roll["num_prompts"] * roll["group_size"]
        K = self.cfg.nft_num_t
        mb = self.cfg.train_micro_batch if (self.cfg.train_cfg and self.cfg.cfg_scale > 1.0) else (self.cfg.train_micro_batch * 2)
        n_mb = math.ceil(B / mb)
        total_microsteps = K * n_mb

        x1_all = roll["final_latents"]
        r_gpu  = r_prob.to(self.device)
        t_grid = self.sched.sample_stratified_timesteps(K, B, self.device)  # (K, B)

        ar_kl_mult = self.cfg.extreme_ar_kl_mult if bucket_id in (0, 4) else 1.0
        beta = float(self.cfg.nft_beta)

        # Build exact shared (x_t, v_target, tn) per (k, mb_i) so pi_old, pi_ref, pi_theta see identical inputs!
        xt_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        vt_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        tn_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        for k in range(K):
            for mb_i, start in enumerate(range(0, B, mb)):
                end = min(start + mb, B)
                x1_b = x1_all[start:end].to(self.device, non_blocking=True)
                eps_b = torch.randn_like(x1_b, dtype=torch.float32)
                tb = t_grid[k, start:end]
                xt_b, vt_b, tn_b = self.sched.add_noise_and_target(x1_b, eps_b, tb)
                xt_cache[(k, mb_i)] = xt_b.cpu()
                vt_cache[(k, mb_i)] = vt_b.cpu()
                tn_cache[(k, mb_i)] = tn_b.cpu()

        # Precompute v_old (under old_ema) and v_ref (under disable_lora) on identical micro-batch split
        old_v_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        ref_c_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        ref_u_cache: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}
        ref_main_cache: Dict[Tuple[int, int], torch.Tensor] = {}

        self.raw_unet.eval()
        with torch.no_grad():
            with self.old_ema.applied(self.raw_unet):
                for k in range(K):
                    for mb_i, start in enumerate(range(0, B, mb)):
                        end = min(start + mb, B)
                        xk = xt_cache[(k, mb_i)].to(self.device, non_blocking=True)
                        tb = t_grid[k, start:end]
                        v_old_m, _, _ = self._fwd_branches(
                            xk, tb,
                            roll["text_emb"][start:end], roll["text_mask"][start:end],
                            roll["uncond_emb"][start:end], roll["uncond_mask"][start:end],
                            with_grad=False,
                        )
                        old_v_cache[(k, mb_i)] = v_old_m.cpu()

            with disable_lora(self.raw_unet):
                for k in range(K):
                    for mb_i, start in enumerate(range(0, B, mb)):
                        end = min(start + mb, B)
                        xk = xt_cache[(k, mb_i)].to(self.device, non_blocking=True)
                        tb = t_grid[k, start:end]
                        v_ref_m, v_ref_c, v_ref_u = self._fwd_branches(
                            xk, tb,
                            roll["text_emb"][start:end], roll["text_mask"][start:end],
                            roll["uncond_emb"][start:end], roll["uncond_mask"][start:end],
                            with_grad=False,
                        )
                        ref_main_cache[(k, mb_i)] = v_ref_m.cpu()
                        ref_c_cache[(k, mb_i)] = v_ref_c.cpu()
                        ref_u_cache[(k, mb_i)] = v_ref_u.cpu() if v_ref_u is not None else None

        # Forward NFT + Dual-Branch KL backward pass across all K * n_mb micro-batches
        self.ddp_model.train()
        self.raw_unet.tag_encoder.eval()
        lora_params = [p for p in self.raw_unet.parameters() if p.requires_grad]
        self.opt.zero_grad(set_to_none=True)

        finite_ok = True
        micro_idx = 0
        nft_sum, mse_old_sum, d_old_sum = 0.0, 0.0, 0.0
        kl_c_sum, kl_u_sum, kl_cfg_sum = 0.0, 0.0, 0.0

        for k in range(K):
            for mb_i, start in enumerate(range(0, B, mb)):
                end = min(start + mb, B)
                micro_idx += 1
                is_last_micro = (micro_idx == total_microsteps)
                sync_ctx = (
                    contextlib.nullcontext()
                    if (is_last_micro or not hasattr(self.ddp_model, "no_sync"))
                    else self.ddp_model.no_sync()
                )

                xk      = xt_cache[(k, mb_i)].to(self.device, non_blocking=True)
                vt      = vt_cache[(k, mb_i)].to(self.device, non_blocking=True)
                tn_b    = tn_cache[(k, mb_i)].to(self.device, non_blocking=True)
                v_old_b = old_v_cache[(k, mb_i)].to(self.device, non_blocking=True)
                v_ref_m = ref_main_cache[(k, mb_i)].to(self.device, non_blocking=True)
                v_ref_c = ref_c_cache[(k, mb_i)].to(self.device, non_blocking=True)
                v_ref_u = ref_u_cache[(k, mb_i)]
                if v_ref_u is not None:
                    v_ref_u = v_ref_u.to(self.device, non_blocking=True)
                r_b     = r_gpu[start:end]
                tb      = t_grid[k, start:end]

                mb_weight = float(end - start) / float(B * K)

                with sync_ctx:
                    v_th_m, v_th_c, v_th_u = self._fwd_branches(
                        xk, tb,
                        roll["text_emb"][start:end], roll["text_mask"][start:end],
                        roll["uncond_emb"][start:end], roll["uncond_mask"][start:end],
                        with_grad=True,
                    )

                    with autocast("cuda", enabled=False):
                        v_pos = (1.0 - beta) * v_old_b + beta * v_th_m
                        v_neg = (1.0 + beta) * v_old_b - beta * v_th_m

                        err_pos = ((v_pos - vt) ** 2).mean(dim=(1, 2, 3))
                        err_neg = ((v_neg - vt) ** 2).mean(dim=(1, 2, 3))
                        mse_old = ((v_old_b - vt) ** 2).mean(dim=(1, 2, 3)).detach()

                        # Shared detached anchor weight -> strictly convex for all r in [0, 1]!
                        adapt_w = mse_old.clamp(min=self.cfg.nft_norm_eps).rsqrt()
                        nft_loss = (adapt_w * (r_b * err_pos + (1.0 - r_b) * err_neg)).mean()

                        early_w_b = torch.where(
                            tn_b < self.cfg.early_t_thresh,
                            torch.full_like(tn_b, self.cfg.early_kl_mult),
                            torch.ones_like(tn_b),
                        )
                        kl_c_per = ((v_th_c - v_ref_c) ** 2).mean(dim=(1, 2, 3))
                        if v_th_u is not None and v_ref_u is not None:
                            kl_u_per = ((v_th_u - v_ref_u) ** 2).mean(dim=(1, 2, 3))
                            kl_branch = 0.5 * (kl_c_per + kl_u_per)
                        else:
                            kl_u_per = torch.zeros_like(kl_c_per)
                            kl_branch = kl_c_per

                        kl_loss = (ar_kl_mult * early_w_b * self.cfg.beta_kl * kl_branch).mean()
                        loss = (nft_loss + kl_loss) * mb_weight

                    is_fin = bool(torch.isfinite(loss).item())
                    if not is_fin:
                        finite_ok = False
                        del v_th_m, v_th_c, v_th_u, loss
                        dummy = sum(p.sum() for p in lora_params) * 0.0
                        dummy.backward()
                    else:
                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()

                if is_fin:
                    with torch.no_grad():
                        nft_sum     += float(nft_loss.item()) * mb_weight
                        mse_old_sum += float(mse_old.mean().item()) * mb_weight
                        d_old_sum   += float(((v_th_m.detach() - v_old_b) ** 2).mean().item()) * mb_weight
                        kl_c_sum    += float(kl_c_per.mean().item()) * mb_weight
                        kl_u_sum    += float(kl_u_per.mean().item()) * mb_weight
                        kl_cfg_sum  += float(((v_th_m.detach() - v_ref_m) ** 2).mean().item()) * mb_weight

        # Cross-rank finite guard
        if self.is_ddp:
            ft = torch.tensor([1 if finite_ok else 0], device=self.device, dtype=torch.int32)
            dist.all_reduce(ft, op=dist.ReduceOp.MIN)
            finite_ok = bool(ft.item() == 1)

        gnorm = 0.0
        skipped = 0
        if finite_ok:
            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, self.cfg.gradient_clip))
            if do_optim_step:
                if math.isfinite(gnorm):
                    if self.scaler is not None:
                        self.scaler.step(self.opt)
                        self.scaler.update()
                    else:
                        self.opt.step()
                    self.lr_sched.step()
                    self.old_ema.update(self.raw_unet, self.global_step + 1)
                    if self.ema is not None:
                        self.ema.update(self.raw_unet, self.global_step + 1)
                else:
                    skipped = 1
                    if self.scaler is not None:
                        self.scaler.update()
        else:
            skipped = 1
            if self.scaler is not None and self.scaler._scale is not None:
                self.scaler._scale.fill_(max(1.0, self.scaler.get_scale() * 0.5))

        self.opt.zero_grad(set_to_none=True)
        if do_optim_step:
            self.global_step += 1
        dt_opt = time.time() - t_opt

        out = {
            "bucket": float(bucket_id),
            "nft_loss": nft_sum,
            "mse_old": mse_old_sum,
            "d_old": d_old_sum,
            "kl_vel_c": kl_c_sum,
            "kl_vel_u": kl_u_sum,
            "kl_vel_cfg": kl_cfg_sum,
            "r_prob_std": float(r_prob.std(unbiased=False).item()),
            "gnorm": gnorm if math.isfinite(gnorm) else -1.0,
            "skipped": float(skipped),
            "lr": float(self.opt.param_groups[0]["lr"]),
            "t_roll_s": dt_roll,
            "t_vae_s": dt_vae,
            "t_rew_s": dt_rew,
            "t_opt_s": dt_opt,
            "t_total_s": time.time() - t0,
            **r_metrics,
        }

        if self.is_ddp:
            keys = sorted(out.keys())
            vec = torch.tensor([out[k] for k in keys], device=self.device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.AVG)
            out = {k: float(vec[i].item()) for i, k in enumerate(keys)}
            out["bucket"] = float(bucket_id)
        return out

    @torch.no_grad()
    def evaluate_5buckets_gold(
        self,
        step: int,
        eval_by_bucket: Dict[int, List[str]],
    ) -> Optional[Dict[str, float]]:
        """
        Rank-0 Held-Out Gold Evaluation (50-step deterministic ODE, full FLUX VAE):
          Exact apples-to-apples suite vs Phase 2 & Flow-GRPO baselines!
        """
        if not self.is_main:
            return None

        self.raw_unet.eval()
        cpu_st  = torch.get_rng_state()
        cuda_st = torch.cuda.get_rng_state_all()

        ema_ctx = self.ema.applied(self.raw_unet) if (self.ema is not None and step > 0) else contextlib.nullcontext()
        metrics: Dict[str, float] = {}
        pick_all, div_all, cnt_err_all, art_all = [], [], [], []

        try:
            if self.rewards.aes is not None:
                self.rewards.aes.model.to("cpu")
            if self.rewards.hps is not None:
                self.rewards.hps.model.to("cpu")
            torch.cuda.empty_cache()

            with ema_ctx:
                for b in self.cfg.buckets:
                    shape = BUCKET_LATENT_SHAPES[b]
                    grid_prompts = self.cfg.shared_sample_prompts + self.cfg.bucket_sample_prompts[b]
                    torch.manual_seed(42 + b * 101)
                    torch.cuda.manual_seed_all(42 + b * 101)

                    grid_lats = []
                    for s0 in range(0, len(grid_prompts), 3):
                        ch = grid_prompts[s0:s0 + 3]
                        te, tm, ue, um = self._encode_prompts_frozen(ch)
                        lat = self.sched.sample_ode(
                            self.raw_unet, (len(ch), *shape),
                            self.cfg.eval_steps, self.device,
                            te, ue, tm, um,
                            guidance_scale=self.cfg.cfg_scale, use_amp=self.cfg.use_amp,
                        )
                        grid_lats.append(lat.cpu())
                    grid_imgs = self.vae_dec.decode(torch.cat(grid_lats, dim=0), chunk_size=self.cfg.vae_decode_bs)
                    png = os.path.join(self.local_sample_dir, f"nft_step_{step:06d}_b{b}.png")
                    save_image(grid_imgs, png, nrow=3)
                    if self.hf_sync is not None:
                        self.hf_sync.submit(png, self._hf_path(f"samples/{os.path.basename(png)}"))

                    if self.gold_eval is not None:
                        pk = self.gold_eval.score_pickscore(grid_imgs, grid_prompts)
                        metrics[f"gold_pick_b{b}"] = pk
                        pick_all.append(pk)

                    if self.rewards.wd is not None:
                        _, wd_d = self.rewards.wd.score(grid_imgs, grid_prompts)
                        metrics[f"eval_wd_pos_b{b}"] = wd_d["wd_pos"]
                        metrics[f"eval_wd_cnt_err_b{b}"] = wd_d["wd_wrong_count"]
                        metrics[f"eval_wd_art_b{b}"] = wd_d["wd_artifact"]
                        cnt_err_all.append(wd_d["wd_wrong_count"])
                        art_all.append(wd_d["wd_artifact"])

                    div_src = eval_by_bucket.get(b, [])[:self.cfg.eval_div_prompts]
                    if len(div_src) < self.cfg.eval_div_prompts:
                        div_src = grid_prompts[:self.cfg.eval_div_prompts]
                    n_p = len(div_src)
                    n_s = self.cfg.eval_div_seeds
                    torch.manual_seed(777 + b * 31)
                    torch.cuda.manual_seed_all(777 + b * 31)

                    div_lats = []
                    for p_str in div_src:
                        te, tm, ue, um = self._encode_prompts_frozen([p_str])
                        lat = self.sched.sample_ode(
                            self.raw_unet, (n_s, *shape),
                            self.cfg.eval_steps, self.device,
                            te.repeat(n_s, 1, 1), ue.repeat(n_s, 1, 1),
                            tm.repeat(n_s, 1, 1, 1), um.repeat(n_s, 1, 1, 1),
                            guidance_scale=self.cfg.cfg_scale, use_amp=self.cfg.use_amp,
                        )
                        div_lats.append(lat.cpu())
                    div_imgs = self.vae_dec.decode(torch.cat(div_lats, dim=0), chunk_size=self.cfg.vae_decode_bs)

                    if self.gold_eval is not None:
                        dv = self.gold_eval.score_dinov2_diversity(div_imgs, n_p, n_s)
                        metrics[f"gold_div_b{b}"] = dv
                        div_all.append(dv)
                        if step == 0:
                            self.step0_div_ref[b] = dv

                    print(
                        f"  [Gold Eval] b{b} done | pick={metrics.get(f'gold_pick_b{b}', 0):.3f} | "
                        f"div={metrics.get(f'gold_div_b{b}', 0):.3f}",
                        flush=True,
                    )
                    del grid_imgs, div_imgs
                    torch.cuda.empty_cache()

            torch.cuda.empty_cache()
        finally:
            if self.gold_eval is not None:
                self.gold_eval.unload()
            torch.set_rng_state(cpu_st)
            torch.cuda.set_rng_state_all(cuda_st)

        if pick_all:
            metrics["gold_pick_macro"] = float(np.mean(pick_all))
        if div_all:
            metrics["gold_div_macro"] = float(np.mean(div_all))
        if cnt_err_all:
            metrics["eval_wd_cnt_err_macro"] = float(np.mean(cnt_err_all))
        if art_all:
            metrics["eval_wd_art_macro"] = float(np.mean(art_all))
        return metrics

    def _hf_path(self, rel_path: str) -> str:
        pref = self.cfg.hf_subdir.strip("/")
        return f"{pref}/{rel_path}" if pref else rel_path

    def _push_logs(self):
        if self.hf_sync is None or self.logger is None:
            return
        for fp in (self.logger.metric_file, self.logger.log_file):
            if os.path.exists(fp):
                self.hf_sync.submit(str(fp), self._hf_path(f"logs/{os.path.basename(fp)}"))

    def save(self, step_tag: str, deck_step: int, is_best: bool = False):
        path = os.path.join(self.local_ckpt_dir, f"lora_nft_step_{step_tag}.pt")
        tmp_path = path + ".tmp"
        ckpt = {
            "lora_state_dict":      get_lora_state_dict(self.raw_unet),
            "lora_ema_state_dict":  self.ema.state_dict() if self.ema is not None else None,
            "old_ema_state_dict":   self.old_ema.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "scheduler_state_dict": self.lr_sched.state_dict(),
            "scaler_state_dict":    self.scaler.state_dict() if self.scaler else None,
            "step":                 self.global_step,
            "deck_step":            deck_step,
            "best_gold_score":      self.best_gold_score,
            "step0_div_ref":        self.step0_div_ref,
            "lora_meta": {
                "r": self.cfg.lora_rank,
                "alpha": self.cfg.lora_alpha,
                "resblocks": self.cfg.lora_resblocks,
            },
            "cpu_rng":  torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, path)
        print(f"✓ saved LoRA NFT checkpoint {path} ({os.path.getsize(path)/1e6:.1f} MB)", flush=True)

        if self.hf_sync is not None:
            self.hf_sync.submit(path, self._hf_path(f"checkpoints/{os.path.basename(path)}"))
        if is_best:
            best = os.path.join(self.local_ckpt_dir, "lora_nft_best.pt")
            tmp_b = best + ".tmp"
            shutil.copyfile(path, tmp_b)
            os.replace(tmp_b, best)
            if self.hf_sync is not None:
                self.hf_sync.submit(best, self._hf_path("checkpoints/lora_nft_best.pt"))
        self._push_logs()

    def load(self, path: str) -> int:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        load_lora_state_dict(self.raw_unet, ckpt["lora_state_dict"])
        if self.ema is not None and ckpt.get("lora_ema_state_dict"):
            self.ema.load_state_dict(ckpt["lora_ema_state_dict"])
        if ckpt.get("old_ema_state_dict"):
            self.old_ema.load_state_dict(ckpt["old_ema_state_dict"])
        else:
            self.old_ema.load_state_dict(ckpt["lora_state_dict"])
        try:
            self.opt.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception as e:
            print(f"⚠ opt state skipped: {e}", flush=True)
        try:
            self.lr_sched.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception as e:
            print(f"⚠ sched state skipped: {e}", flush=True)
        if self.scaler and ckpt.get("scaler_state_dict"):
            try:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception as e:
                print(f"⚠ scaler skipped: {e}", flush=True)

        self.global_step     = int(ckpt.get("step", 0))
        self.best_gold_score = float(ckpt.get("best_gold_score", -float("inf")))
        self.step0_div_ref   = ckpt.get("step0_div_ref", {})

        if "cpu_rng" in ckpt:
            torch.set_rng_state(ckpt["cpu_rng"].cpu())
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        if self.rank > 0:
            set_seed(self.cfg.seed + self.global_step, rank=self.rank)

        if self.lr_sched.total != self.cfg.max_steps:
            self.lr_sched.total = self.cfg.max_steps
            self.lr_sched._set_lr(self.lr_sched.step_count)

        deck_step = int(ckpt.get("deck_step", self.global_step))
        print(f"✓ Resumed DiffusionNFT from {path} (step={self.global_step}, deck={deck_step})", flush=True)
        return deck_step


# ═══════════════════════════════════════════════════════════════════════════
# PHASE-0 PREFLIGHT VERIFICATION & POST-HOC LORA MERGE EXPORTER
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_preflight_verification(args, cfg: NFTConfig, vocab: dict, stats: dict, device: torch.device):
    """
    Phase-0 DiffusionNFT Preflight Verification (~3 min on 1x T4):
      1. ODE(50) vs ODE(20) visual parity across ALL 5 buckets (verifies zero SDE haze!)
      2. Exact Step-0 DiffusionNFT stationary-point identity:
         when r=0.5 and theta==theta_old==theta_ref, gnorm MUST == 0.0000!
      3. Real 1-step end-to-end T4 VRAM & timing benchmark (b4 16:9 worst-case)
         confirming healthy first-order gradient norm & reward calibration!
    """
    out_dir = os.path.join(cfg.local_root, "preflight")
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 76)
    print("PHASE-0 DIFFUSION-NFT PREFLIGHT (5-AR ODE50 vs ODE20 + r=0.5 Zero-Grad + Bench)")
    print("=" * 76, flush=True)

    unet = UNet(cfg, vocab_size=len(vocab)).to(device)
    load_ema_weights_into_unet(unet, args.init_from, args.soup_base, args.soup_alpha)
    n_lora = inject_unet_lora(unet, r=cfg.lora_rank, alpha=cfg.lora_alpha, include_resblocks=cfg.lora_resblocks)
    unet.to(device).eval()
    print(f"✓ Injected LoRA into {n_lora} UNet layers (TagEncoder frozen!)", flush=True)

    vae_flux = FluxVAEDecoder(cfg, stats, device, use_taef1=False)
    sched = FlowNFTScheduler(cfg.num_train_timesteps, cfg.time_shift, cfg.logit_normal_mean, cfg.logit_normal_std)

    def _enc(prompts):
        ids = []
        for p in prompts:
            toks = [t.strip().lower().replace(" ", "_") for t in p.split(",") if t.strip()]
            v = [vocab[t] for t in dict.fromkeys(toks) if t in vocab]
            ids.append(torch.tensor(v[:cfg.tag_max_len] or [1], dtype=torch.long))
        tid = collate_tag_ids(ids).to(device)
        uid = torch.zeros_like(tid); uid[:, 0] = 1
        with autocast("cuda", dtype=torch.float16, enabled=cfg.use_amp):
            te, tm = unet.tag_encoder(tid)
            ue, um = unet.tag_encoder(uid)
        return te, tm, ue, um

    # 1. 5-Bucket ODE(50) vs ODE(rollout_steps) Visual Parity
    te, tm, ue, um = _enc([cfg.shared_sample_prompts[0]])
    for b in cfg.buckets:
        shape = BUCKET_LATENT_SHAPES[b]
        torch.manual_seed(67 + b); torch.cuda.manual_seed_all(67 + b)
        lat_50 = sched.sample_ode(
            unet, (1, *shape), cfg.eval_steps, device, te, ue, tm, um,
            guidance_scale=cfg.cfg_scale, use_amp=cfg.use_amp,
        )
        torch.manual_seed(67 + b); torch.cuda.manual_seed_all(67 + b)
        lat_r = sched.sample_ode(
            unet, (1, *shape), cfg.rollout_steps, device, te, ue, tm, um,
            guidance_scale=cfg.cfg_scale, use_amp=cfg.use_amp,
        )
        im_50 = vae_flux.decode(lat_50, chunk_size=1)
        im_r  = vae_flux.decode(lat_r, chunk_size=1)
        pair_path = os.path.join(out_dir, f"preflight_ode50_vs_ode{cfg.rollout_steps}_b{b}.png")
        save_image(torch.cat([im_50, im_r], dim=0), pair_path, nrow=2)
        print(f"  ✓ Saved ODE({cfg.eval_steps}) vs ODE({cfg.rollout_steps}) -> {pair_path}", flush=True)

    # 2. Exact Stationary-Point Identity Check (r == 0.5 => gnorm == 0.0!)
    print("\nRunning exact DiffusionNFT stationary-point assertion (r=0.5 => gnorm==0)...", flush=True)
    rewards = MultiRewardEnsemble(cfg, device, is_main=True)
    trainer = DiffusionNFTTrainer(
        unet, unet, cfg, vocab, stats, vae_flux, rewards, None,
        device, 0, 1, True, False, None, out_dir, out_dir, None,
    )
    cfg_bak_g = cfg.group_size
    cfg.group_size = 4
    with torch.enable_grad():
        m0 = trainer.nft_step(
            [cfg.shared_sample_prompts[0]], bucket_id=1,
            override_r_prob=torch.full((4,), 0.5),
            do_optim_step=False,
        )
    print(
        f"  r=0.5 check: gnorm={m0['gnorm']:.2e} | kl_c={m0['kl_vel_c']:.2e} | "
        f"kl_u={m0['kl_vel_u']:.2e} | mse_old={m0['mse_old']:.4f}",
        flush=True,
    )
    assert m0["gnorm"] < 1e-4, f"Stationary-point check FAILED: gnorm={m0['gnorm']}"
    assert m0["kl_vel_c"] < 1e-6 and m0["kl_vel_u"] < 1e-6, "KL identity check FAILED!"
    print("  ✓ PASSED: Exact DiffusionNFT zero-gradient & KL==0 identities verified!", flush=True)

    # 3. Single End-to-End Step Benchmark on b4 (16:9 worst-case)
    print("\nRunning 1-step end-to-end T4 VRAM & timing benchmark (b4 16:9 worst-case)...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.enable_grad():
        m = trainer.nft_step([cfg.shared_sample_prompts[0]], bucket_id=4, do_optim_step=True)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    cfg.group_size = cfg_bak_g
    print(
        f"  ✓ Benchmark (4 rollouts @ b4 16:9, K={cfg.nft_num_t}): total={m['t_total_s']:.1f}s "
        f"(roll={m['t_roll_s']:.1f}s, vae={m['t_vae_s']:.1f}s, rew={m['t_rew_s']:.1f}s, opt={m['t_opt_s']:.1f}s) | "
        f"peak_VRAM={peak_gb:.2f} GB | gnorm={m['gnorm']:.4f} | nft_l={m['nft_loss']:.3f} | "
        f"mse_old={m['mse_old']:.3f} | r_wd={m.get('r_wd', 0):.3f} r_hps={m.get('r_hps', 0):.2f} r_aes={m.get('r_aes', 0):.2f}",
        flush=True,
    )
    assert m["gnorm"] > 1e-4 and m["skipped"] == 0.0, f"Unexpected gradient on real NFT step: {m['gnorm']}"
    print("\n✓ PREFLIGHT COMPLETE! Inspect PNGs in:", out_dir, flush=True)


def run_export_merged(args, cfg: NFTConfig, vocab: dict):
    """Bakes DiffusionNFT LoRA EMA weights into base (or soup) UNet at any merge_alpha -> standard .pt!"""
    assert args.lora_ckpt and os.path.exists(args.lora_ckpt), f"Missing --lora_ckpt: {args.lora_ckpt}"
    assert args.export_out, "Provide --export_out path!"

    unet = UNet(cfg, vocab_size=len(vocab))
    load_ema_weights_into_unet(unet, args.init_from, args.soup_base, args.soup_alpha)

    l_ckpt = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    meta = l_ckpt.get("lora_meta", {"r": cfg.lora_rank, "alpha": cfg.lora_alpha, "resblocks": cfg.lora_resblocks})
    inject_unet_lora(unet, r=meta["r"], alpha=meta["alpha"], include_resblocks=meta["resblocks"])

    use_ema = (not args.export_raw_lora) and (l_ckpt.get("lora_ema_state_dict") is not None)
    sd = l_ckpt["lora_ema_state_dict"] if use_ema else l_ckpt["lora_state_dict"]
    load_lora_state_dict(unet, sd)
    n_merged = merge_unet_lora_inplace(unet, merge_alpha=args.merge_alpha)

    final_sd = unet.state_dict()
    out_ckpt = {
        "model_state_dict": final_sd,
        "ema_state_dict":   final_sd,
        "step":             l_ckpt.get("step", 0),
        "nft_merge_meta": {
            "init_from":   args.init_from,
            "soup_base":   args.soup_base,
            "soup_alpha":  args.soup_alpha,
            "lora_ckpt":   args.lora_ckpt,
            "lora_ema":    use_ema,
            "merge_alpha": args.merge_alpha,
        },
    }
    tmp = args.export_out + ".tmp"
    torch.save(out_ckpt, tmp)
    os.replace(tmp, args.export_out)
    print(
        f"✓ Exported merged DiffusionNFT checkpoint ({n_merged} layers merged, alpha={args.merge_alpha:.2f}, "
        f"ema={use_ema}) -> {args.export_out}",
        flush=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# CLI & MAIN
# ═══════════════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser(description="5-Bucket Forward-Process DiffusionNFT (221M UNet on 2x T4)")
    ap.add_argument("--init_from",    required=True, help="Phase-2 checkpoint (.pt) — loads ema_state_dict")
    ap.add_argument("--soup_base",    default=None,  help="Optional checkpoint (.pt) for Model Soup")
    ap.add_argument("--soup_alpha",   type=float, default=1.0)
    ap.add_argument("--stats_path",   default="/kaggle/working/latent_stats.pt")
    ap.add_argument("--tag_vocab",    default="/kaggle/working/tag_vocab.json")
    ap.add_argument("--dataset_repo", default=DEFAULT_DATASET_REPO)
    ap.add_argument("--hf_repo",      default="dheeren-tejani/unet-conditional-5b-nft")
    ap.add_argument("--hf_subdir",    default="")
    ap.add_argument("--local_root",   default="/kaggle/working/nft_output")
    ap.add_argument("--resume",       default=None, help="Explicit lora_nft_step_*.pt to resume")

    # Modes
    ap.add_argument("--verify_preflight", action="store_true", help="Run ~3-min Phase-0 checks & exit")
    ap.add_argument("--export_merged",    action="store_true", help="Bake LoRA into base UNet .pt & exit")
    ap.add_argument("--lora_ckpt",        default=None)
    ap.add_argument("--merge_alpha",      type=float, default=0.85)
    ap.add_argument("--export_raw_lora",  action="store_true")
    ap.add_argument("--export_out",       default=None)

    # DiffusionNFT & Training Overrides
    ap.add_argument("--max_steps",       type=int,   default=None)
    ap.add_argument("--lr",              type=float, default=None)
    ap.add_argument("--lora_rank",       type=int,   default=None)
    ap.add_argument("--group_size",      type=int,   default=None)
    ap.add_argument("--prompts_per_gpu", type=int,   default=None)
    ap.add_argument("--rollout_steps",   type=int,   default=None, help="Deterministic ODE rollout steps (default 20)")
    ap.add_argument("--nft_num_t",       type=int,   default=None, help="Stratified forward timesteps/rollout (default 4)")
    ap.add_argument("--nft_beta",        type=float, default=None, help="Implicit +/- split beta (default 1.0)")
    ap.add_argument("--nft_adv_scale",   type=float, default=None, help="Adv scale -> optimality prob r (default 2.0)")
    ap.add_argument("--old_ema_decay",   type=float, default=None, help="Soft-EMA decay for old_policy (default 0.5)")
    ap.add_argument("--beta_kl",         type=float, default=None, help="Dual-branch KL weight to pi_ref (default 0.04)")
    ap.add_argument("--cfg_scale",       type=float, default=None)
    ap.add_argument("--time_shift",      type=float, default=None)
    ap.add_argument("--w_wd",            type=float, default=None)
    ap.add_argument("--w_hps",           type=float, default=None)
    ap.add_argument("--w_aes",           type=float, default=None)
    ap.add_argument("--aes_repo",        default=None)
    ap.add_argument("--vae_shift_mode",  default="divide_only", choices=["divide_only", "diffusers_standard"])
    ap.add_argument("--use_taef1",       action="store_true", help="Debug only — prefer full FLUX VAE!")
    ap.add_argument("--no_train_cfg",    action="store_true", help="Train pure conditional v_c only (1x forward, faster)")
    ap.add_argument("--eval_every",      type=int,   default=None)
    ap.add_argument("--save_every",      type=int,   default=None)
    ap.add_argument("--grad_ckpt",       action="store_true")
    ap.add_argument("--no_grad_ckpt",    action="store_true")
    ap.add_argument("--no_hf_sync",      action="store_true")
    ap.add_argument("--no_step0_eval",   action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = NFTConfig()
    cfg.dataset_repo   = args.dataset_repo
    cfg.hf_repo_id     = args.hf_repo
    cfg.hf_subdir      = args.hf_subdir
    cfg.local_root     = args.local_root
    cfg.stats_path     = args.stats_path
    cfg.tag_vocab_path = args.tag_vocab
    cfg.vae_shift_mode = args.vae_shift_mode
    cfg.use_taef1_for_rollout = args.use_taef1

    if args.no_train_cfg:               cfg.train_cfg       = False
    if args.grad_ckpt:                  cfg.use_checkpoint  = True
    if args.no_grad_ckpt:               cfg.use_checkpoint  = False
    if args.max_steps is not None:      cfg.max_steps       = args.max_steps
    if args.lr is not None:             cfg.learning_rate   = args.lr
    if args.lora_rank is not None:
        cfg.lora_rank = args.lora_rank
        cfg.lora_alpha = float(args.lora_rank)
    if args.group_size is not None:      cfg.group_size      = args.group_size
    if args.prompts_per_gpu is not None: cfg.prompts_per_gpu = args.prompts_per_gpu
    if args.rollout_steps is not None:   cfg.rollout_steps   = args.rollout_steps
    if args.nft_num_t is not None:       cfg.nft_num_t       = args.nft_num_t
    if args.nft_beta is not None:        cfg.nft_beta        = args.nft_beta
    if args.nft_adv_scale is not None:   cfg.nft_adv_scale   = args.nft_adv_scale
    if args.old_ema_decay is not None:   cfg.old_ema_decay   = args.old_ema_decay
    if args.beta_kl is not None:         cfg.beta_kl         = args.beta_kl
    if args.cfg_scale is not None:       cfg.cfg_scale       = args.cfg_scale
    if args.time_shift is not None:      cfg.time_shift      = args.time_shift
    if args.w_wd is not None:            cfg.w_wd            = args.w_wd
    if args.w_hps is not None:           cfg.w_hps           = args.w_hps
    if args.w_aes is not None:           cfg.w_aes           = args.w_aes
    if args.aes_repo is not None:        cfg.aes_repo        = args.aes_repo
    if args.eval_every is not None:      cfg.eval_every      = args.eval_every
    if args.save_every is not None:      cfg.save_every      = args.save_every

    assert os.path.exists(cfg.tag_vocab_path), f"Missing tag_vocab: {cfg.tag_vocab_path}"
    vocab = json.load(open(cfg.tag_vocab_path))

    # Mode 1: Post-hoc LoRA Merge Exporter (CPU, instant)
    if args.export_merged:
        run_export_merged(args, cfg, vocab)
        return

    assert os.path.exists(cfg.stats_path), f"Missing latent_stats.pt: {cfg.stats_path}"
    assert os.path.exists(args.init_from), f"Missing --init_from: {args.init_from}"
    stats = torch.load(cfg.stats_path, map_location="cpu", weights_only=False)

    # Mode 2: Phase-0 Preflight Verification (Single GPU, ~3 mins)
    if args.verify_preflight:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(cfg.seed, rank=0)
        run_preflight_verification(args, cfg, vocab, stats, device)
        return

    # Mode 3: Full 2x T4 DDP 5-Bucket DiffusionNFT Training
    rank, world_size, local_rank, is_ddp, is_main, device = setup_distributed()

    def log(msg: str):
        if is_main:
            print(msg, flush=True)

    set_seed(cfg.seed, rank=rank)
    total_rollouts = cfg.prompts_per_gpu * cfg.group_size * world_size

    log("\n" + "=" * 78)
    log(f"5-BUCKET DIFFUSION-NFT (FORWARD RL) | rank={rank}/{world_size} | {torch.cuda.get_device_name(local_rank)}")
    log(f"  rollouts/step = {cfg.prompts_per_gpu} prompts/GPU x {cfg.group_size} seeds x {world_size} GPUs = {total_rollouts}")
    log(f"  rollout ODE   = {cfg.rollout_steps} Euler steps (shift={cfg.time_shift}, cfg={cfg.cfg_scale}, old_ema={cfg.old_ema_decay})")
    log(f"  NFT forward   = K={cfg.nft_num_t} stratified logit-normal t | beta={cfg.nft_beta} | adv_scale={cfg.nft_adv_scale} | train_cfg={cfg.train_cfg}")
    log(f"  LoRA          = r={cfg.lora_rank}, alpha={cfg.lora_alpha}, resblocks={cfg.lora_resblocks} (TagEncoder FROZEN)")
    log(f"  optim         = lr={cfg.learning_rate:.1e} -> {cfg.learning_rate*cfg.min_lr_ratio:.1e} | beta_kl={cfg.beta_kl} | early_mult={cfg.early_kl_mult}")
    log(f"  rewards       = WD-v3({cfg.w_wd}) + HPSv2.1({cfg.w_hps}) + AestheticShadowV2({cfg.w_aes})")
    log(f"  VAE           = {'TAEF1 (debug)' if cfg.use_taef1_for_rollout else cfg.flux_vae_repo + ' FP32 decoder-only'}")
    log("=" * 78 + "\n")

    local_ckpt   = os.path.join(cfg.local_root, "checkpoints")
    local_sample = os.path.join(cfg.local_root, "samples")
    local_log    = os.path.join(cfg.local_root, "logs")
    prompt_cache = os.path.join(cfg.local_root, "prompt_cache")
    for d in (local_ckpt, local_sample, local_log, prompt_cache):
        os.makedirs(d, exist_ok=True)

    logger  = Logger(local_log, "diffusion_nft_5b") if is_main else None
    hf_sync = HFSync(cfg.hf_repo_id, repo_type="model") if (is_main and not args.no_hf_sync) else None

    # 1. Bucket-stratified prompt pools (strictly excludes val_tags.jsonl & eval grids!)
    train_by_bucket, neutral_pool, eval_by_bucket = build_bucket_prompt_pools(
        cfg, prompt_cache, is_main, is_ddp
    )

    # 2. Load base EMA (or Model Soup) UNet + inject LoRA + wrap DDP
    raw_unet = UNet(cfg, vocab_size=len(vocab))
    load_ema_weights_into_unet(raw_unet, args.init_from, args.soup_base, args.soup_alpha, verbose=is_main)
    n_lora_layers = inject_unet_lora(
        raw_unet, r=cfg.lora_rank, alpha=cfg.lora_alpha, include_resblocks=cfg.lora_resblocks
    )
    raw_unet.to(device)

    n_train = sum(p.numel() for p in raw_unet.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in raw_unet.parameters())
    log(f"✓ LoRA injected into {n_lora_layers} layers | trainable={n_train/1e6:.2f}M / {n_total/1e6:.2f}M ({100*n_train/n_total:.1f}%)")

    ddp_model = (
        DDP(raw_unet, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if is_ddp else raw_unet
    )

    # 3. Pre-download reward/VAE weights cleanly on Rank 0 first so ranks don't race on HF cache!
    if is_main:
        log("Initializing VAE & Reward Models on Rank 0 (populating local HF cache)...")
        vae_dec = FluxVAEDecoder(cfg, stats, device, use_taef1=cfg.use_taef1_for_rollout)
        rewards = MultiRewardEnsemble(cfg, device, is_main=True)
    if is_ddp:
        dist.barrier()
    if not is_main:
        vae_dec = FluxVAEDecoder(cfg, stats, device, use_taef1=cfg.use_taef1_for_rollout)
        rewards = MultiRewardEnsemble(cfg, device, is_main=False)
    if is_ddp:
        dist.barrier()

    gold_eval = HeldOutGoldEvaluator(cfg, device) if is_main else None
    _trim_host_ram()
    torch.cuda.empty_cache()

    trainer = DiffusionNFTTrainer(
        raw_unet, ddp_model, cfg, vocab, stats, vae_dec, rewards, gold_eval,
        device, rank, world_size, is_main, is_ddp, logger,
        local_ckpt, local_sample, hf_sync,
    )

    # 4. Auto-pull latest NFT LoRA checkpoint from HF across Kaggle sessions
    if is_main and not args.no_hf_sync:
        try:
            files = HfApi().list_repo_files(cfg.hf_repo_id, repo_type="model")
            pref = trainer._hf_path("checkpoints/lora_nft_step_")
            hf_cks = []
            for f in files:
                if f.startswith(pref) and f.endswith(".pt"):
                    try:
                        hf_cks.append((int(f.split("_step_")[-1].split(".")[0]), f))
                    except ValueError:
                        pass
            if hf_cks:
                hf_cks.sort()
                hf_step, hf_path = hf_cks[-1]
                local_step = 0
                for lp in glob.glob(os.path.join(local_ckpt, "lora_nft_step_*.pt")):
                    try:
                        local_step = max(local_step, int(lp.split("_step_")[-1].split(".")[0]))
                    except ValueError:
                        pass
                if hf_step > local_step:
                    log(f"☁️ Pulling NFT LoRA checkpoint step {hf_step} from HF...")
                    cached = hf_hub_download(repo_id=cfg.hf_repo_id, filename=hf_path, repo_type="model")
                    shutil.copyfile(cached, os.path.join(local_ckpt, os.path.basename(hf_path)))
        except Exception as e:
            log(f"⚠️ HF LoRA pull check skipped: {e}")

    resume_path = args.resume or (find_latest_lora_ckpt(local_ckpt, prefix="lora_nft") if is_main else None)
    if is_ddp:
        rl = [resume_path] if is_main else [None]
        dist.broadcast_object_list(rl, src=0)
        resume_path = rl[0]
        dist.barrier()

    deck = BucketDeck(cfg.bucket_weights, seed=cfg.seed)
    if resume_path:
        deck_step = trainer.load(resume_path)
        deck.set_step(deck_step)
    else:
        log("Starting fresh 5-Bucket DiffusionNFT run from base EMA checkpoint.")

    # 5. Step-0 Held-Out Gold Baseline Evaluation (Exact Apples-to-Apples Reference!)
    if trainer.global_step == 0 and not args.no_step0_eval:
        log("\nRunning Step-0 Held-Out Gold Baseline across all 5 buckets (50-step ODE, Full FLUX VAE)...")
        em0 = trainer.evaluate_5buckets_gold(0, eval_by_bucket)
        if is_main and em0 is not None:
            pk_str = " ".join(f"b{b}={em0.get(f'gold_pick_b{b}', 0):.2f}" for b in cfg.buckets)
            dv_str = " ".join(f"b{b}={em0.get(f'gold_div_b{b}', 0):.3f}" for b in cfg.buckets)
            msg = (
                f"🏆 BASELINE @ step 0 | GoldPick={em0.get('gold_pick_macro', 0):.3f} ({pk_str}) | "
                f"Div={em0.get('gold_div_macro', 0):.3f} ({dv_str}) | "
                f"cnt_err={em0.get('eval_wd_cnt_err_macro', 0):.3f} art={em0.get('eval_wd_art_macro', 0):.3f}"
            )
            if logger:
                logger.log(msg)
                logger.log_metrics(0, em0)
            trainer.best_gold_score = em0.get("gold_pick_macro", -float("inf"))
        if is_ddp:
            dist.barrier()

    # 6. Per-Rank Prompt Cursors (Exact zero-overlap stride across DDP ranks!)
    prompt_rng = random.Random(cfg.seed + rank * 4099 + trainer.global_step * 17)
    b_ptrs = {
        b: (rank + trainer.global_step * world_size * cfg.prompts_per_gpu) % max(1, len(train_by_bucket[b]))
        for b in cfg.buckets
    }
    n_ptr = (rank + trainer.global_step * world_size) % max(1, len(neutral_pool))

    def _draw_prompts(bucket_id: int, count: int) -> List[str]:
        nonlocal n_ptr
        pool = train_by_bucket[bucket_id]
        chosen = []
        for _ in range(count):
            if neutral_pool and prompt_rng.random() < cfg.cross_bucket_p:
                chosen.append(neutral_pool[n_ptr % len(neutral_pool)])
                n_ptr += world_size
            else:
                chosen.append(pool[b_ptrs[bucket_id] % len(pool)])
                b_ptrs[bucket_id] += world_size
        return chosen

    # 7. MAIN DIFFUSION-NFT TRAINING LOOP
    log("\n" + "═" * 78)
    log("STARTING 5-BUCKET DIFFUSION-NFT TRAINING")
    log("═" * 78)

    pbar = tqdm(
        total=cfg.max_steps, initial=trainer.global_step,
        desc="DiffusionNFT-5B", dynamic_ncols=True,
    ) if is_main else None

    try:
        while trainer.global_step < cfg.max_steps:
            b_id = deck.next_bucket() if is_main else 0
            if is_ddp:
                bt = torch.tensor([b_id], device=device, dtype=torch.int32)
                dist.broadcast(bt, src=0)
                b_id = int(bt.item())

            prompts = _draw_prompts(b_id, cfg.prompts_per_gpu)
            m = trainer.nft_step(prompts, b_id)
            step = trainer.global_step

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    b=b_id,
                    wd=f"{m.get('r_wd', 0):.3f}",
                    hps=f"{m.get('r_hps', 0):.2f}",
                    aes=f"{m.get('r_aes', 0):.2f}",
                    klc=f"{m['kl_vel_c']:.4f}",
                    gn=f"{m['gnorm']:.2f}",
                    s=f"{m['t_total_s']:.0f}s",
                )

            if is_main and logger is not None:
                logger.log_metrics(step, m)
                if step % 5 == 0 or step == 1:
                    logger.log(
                        f"step {step:04d} [b{b_id}] | "
                        f"r_wd={m.get('r_wd',0):.3f} (pos={m.get('wd_pos',0):.3f} cnt={m.get('wd_wrong_count',0):.3f} art={m.get('wd_artifact',0):.3f}) | "
                        f"r_hps={m.get('r_hps',0):.2f} | r_aes={m.get('r_aes',0):.2f} | "
                        f"nft_l={m['nft_loss']:.3f} mse_old={m['mse_old']:.3f} d_old={m['d_old']:.4f} | "
                        f"kl(c={m['kl_vel_c']:.4f} u={m['kl_vel_u']:.4f} cfg={m['kl_vel_cfg']:.4f}) | "
                        f"gn={m['gnorm']:.3f} lr={m['lr']:.1e} ({m['t_total_s']:.1f}s)"
                    )

            if step > 0 and step % cfg.eval_every == 0:
                em = trainer.evaluate_5buckets_gold(step, eval_by_bucket)
                if is_main and em is not None:
                    pk = em.get("gold_pick_macro", -float("inf"))
                    dv = em.get("gold_div_macro", 0.0)
                    pk_str = " ".join(f"b{b}={em.get(f'gold_pick_b{b}', 0):.2f}" for b in cfg.buckets)
                    dv_str = " ".join(f"b{b}={em.get(f'gold_div_b{b}', 0):.3f}" for b in cfg.buckets)

                    collapse_alerts = []
                    for b in cfg.buckets:
                        ref_d = trainer.step0_div_ref.get(b, 0.0)
                        cur_d = em.get(f"gold_div_b{b}", ref_d)
                        if ref_d > 0 and cur_d < 0.85 * ref_d:
                            collapse_alerts.append(f"b{b}: {cur_d:.3f} < 85% of {ref_d:.3f}")

                    if logger:
                        logger.log(
                            f"🏆 GOLD EVAL @ step {step} | Pick={pk:.3f} ({pk_str}) | "
                            f"Div={dv:.3f} ({dv_str}) | "
                            f"cnt_err={em.get('eval_wd_cnt_err_macro',0):.3f} art={em.get('eval_wd_art_macro',0):.3f}"
                        )
                        if collapse_alerts:
                            logger.log(f"  ⚠️ MODE COLLAPSE WARNING (>15% DINOv2 div drop): {', '.join(collapse_alerts)}")
                        logger.log_metrics(step, em)

                    is_best = pk > trainer.best_gold_score
                    if is_best:
                        trainer.best_gold_score = pk
                        if logger:
                            logger.log(f"  ↳ NEW BEST Gold PickScore: {pk:.3f}")
                    trainer.save(f"{step:06d}", deck.step_idx, is_best=is_best)
                    manage_lora_checkpoints(local_ckpt, cfg.max_checkpoints, prefix="lora_nft")

                if is_ddp:
                    dist.barrier()

            if step > 0 and step % cfg.save_every == 0 and (step % cfg.eval_every != 0):
                if is_main:
                    trainer.save(f"{step:06d}", deck.step_idx, is_best=False)
                    manage_lora_checkpoints(local_ckpt, cfg.max_checkpoints, prefix="lora_nft")
                if is_ddp:
                    dist.barrier()

    except KeyboardInterrupt:
        if is_main:
            if logger:
                logger.log("KeyboardInterrupt — saving final NFT LoRA checkpoint cleanly...")
            trainer.save(f"{trainer.global_step:06d}", deck.step_idx, is_best=False)

    if pbar is not None:
        pbar.close()

    if is_main:
        tag = f"{trainer.global_step:06d}"
        step_p = os.path.join(local_ckpt, f"lora_nft_step_{tag}.pt")
        if not os.path.exists(step_p):
            trainer.save(tag, deck.step_idx, is_best=False)
        if hf_sync:
            trainer._push_logs()
            hf_sync.wait()
        print("✓ 5-Bucket DiffusionNFT complete!", flush=True)

    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
