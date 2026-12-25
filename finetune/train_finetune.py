
"""
train_finetune.py
===============================================================================
Phase 3: Multi-Bucket (9:16, 3:4, 1:1, 4:3, 16:9) + Aesthetic Fine-Tuning
for the 221M Conditional Flow-Matching UNet on FLUX VAE Latents.

Key Upgrades over pretraining train.py:
  1. --init_from loads pretrained EMA weights (ema_state_dict) into model &
     anchors a fresh EMA (decay=0.999, fixed decay, ema_converged_at=0) with
     fresh AdamW8bit & CosineSchedule; auto-resumes unet_ft_step_*.pt across
     Kaggle sessions without ever accidentally resetting to --init_from.
  2. Requires exact pretraining --stats_path (latent_stats.pt) — never
     recomputes stats on the aesthetic subset.
  3. MultiBucketInterleavedSampler: lockstep DDP same-bucket per micro-step,
     weighted interleaving across all 5 buckets every accumulation window.
  4. Deadlock-free multi-bucket shard prefetcher (ordered by exact first-use
     step, max_keep=8 -> ~20.6 GB peak /tmp) + OrderedDict LRU mmap handles.
  5. Split param-group LRs: UNet 2.5e-5 (wd=0.01), TagEncoder.tf 6.25e-6
     (wd=0.01), TagEncoder.emb 6.25e-6 (wd=0.0).
  6. time_shift = 1.5 (seamless continuation from 800k->1M pretraining).
  7. Dedicated static 5-bucket validation (val_bucket_0..4) logging per-bucket
     val_b0..val_b4 + Step-0 pre-finetune baseline + 5-bucket 3x3 sample grids.
  8. Built-in --smoke_test mode for 3-minute end-to-end verification.

Run on Kaggle 2x T4:
    torchrun --standalone --nproc_per_node=2 train_finetune.py \
        --dataset_repo dheeren-tejani/dit_latents_aesthetic_5b \
        --hf_repo dheeren-tejani/unet-conditional-5b-aesthetic \
        --init_from /kaggle/working/unet_step_1000000.pt \
        --stats_path /kaggle/working/latent_stats.pt \
        --tag_vocab /kaggle/working/tag_vocab.json \
        --tag_init /kaggle/working/tag_init.pt
===============================================================================
"""
from __future__ import annotations

import os
import sys
import gc
import time
import math
import json
import glob
import array
import mmap
import queue
import random
import shutil
import struct
import argparse
import threading
from pathlib import Path
from datetime import datetime, timedelta
from collections import OrderedDict, defaultdict
from contextlib import nullcontext

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch.amp import autocast, GradScaler
from torchvision.utils import save_image
from diffusers import AutoencoderTiny
from tqdm.auto import tqdm
import bitsandbytes as bnb
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, get_token


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS (Exact match to pretraining train.py & curate_pass2_repack.py)
# ═══════════════════════════════════════════════════════════════════════════
FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8
ENTRY_FMT           = "<Q I H H B 3x I"
ENTRY_SIZE          = struct.calcsize(ENTRY_FMT)

BUCKET_DIMS = {
    0: (384, 704),   # 9:16  -> latent (88, 48)
    1: (448, 576),   # 3:4   -> latent (72, 56)
    2: (512, 512),   # 1:1   -> latent (64, 64)
    3: (576, 448),   # 4:3   -> latent (56, 72)
    4: (704, 384),   # 16:9  -> latent (48, 88)
}
BUCKET_LATENT_SHAPES = {
    b: (LATENT_CHANNELS, h // SPATIAL_COMPRESSION, w // SPATIAL_COMPRESSION)
    for b, (w, h) in BUCKET_DIMS.items()
}

DEFAULT_LOCAL_ROOT   = "/kaggle/working/finetune_output"
DEFAULT_DATASET_REPO = "dheeren-tejani/dit_latents_aesthetic_5b"
DEFAULT_HF_REPO      = "dheeren-tejani/unet-conditional-5b-aesthetic"


def collate_tag_ids(ids_list, pad_id=0, fixed_buckets=False):
    """ids_list: list of 1-D long tensors -> (B, Nmax) aligned for Cutlass/SDPA."""
    maxn = max(int(t.numel()) for t in ids_list)
    if fixed_buckets:
        # 3 fixed buckets (32, 64, 96) prevent torch.compile dynamo cache thrashing!
        maxn = 32 if maxn <= 32 else (64 if maxn <= 64 else 96)
    else:
        maxn = ((maxn + 7) // 8) * 8
    B = len(ids_list)
    out = torch.full((B, maxn), pad_id, dtype=torch.long)
    for i, t in enumerate(ids_list):
        n = min(int(t.numel()), maxn)
        out[i, :n] = t[:n]
    return out


def custom_collate(batch):
    latents = torch.stack([item[0] for item in batch])
    caps    = [item[1] for item in batch]
    ids     = [item[2] for item in batch]
    return latents, caps, ids


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG (Fine-Tuning Defaults)
# ═══════════════════════════════════════════════════════════════════════════
class Config:
    dataset_repo   = DEFAULT_DATASET_REPO
    streaming_dir  = "/tmp/ft_streaming_cache"
    local_root     = DEFAULT_LOCAL_ROOT
    hf_repo_id     = DEFAULT_HF_REPO
    hf_subdir      = ""
    stats_path     = "/kaggle/working/latent_stats.pt"

    # UNet (IDENTICAL to pretrained 221M architecture!)
    in_channels       = LATENT_CHANNELS
    out_channels      = LATENT_CHANNELS
    model_channels    = 192
    channel_mult      = (1, 2, 2, 4)
    num_res_blocks    = 2
    attention_levels  = (1, 2, 3)
    num_heads         = 8
    context_dim       = 768
    dropout           = 0.0
    use_checkpoint    = False

    # TagEncoder (IDENTICAL to pretrained architecture!)
    use_tag_encoder     = True
    tag_vocab_path      = "/kaggle/working/tag_vocab.json"
    tag_init_path       = "/kaggle/working/tag_init.pt"
    tag_max_len         = 96
    tag_dim             = 768
    tag_tf_layers       = 2
    tag_tf_heads        = 8
    tag_dropout_per_tag = 0.05

    # Diffusion (Seamless continuation from 800k->1M pretraining!)
    num_train_timesteps = 1000
    use_logit_normal_t  = True
    logit_normal_mean   = 0.0
    logit_normal_std    = 1.0
    time_shift          = 1.5

    # CFG
    cfg_dropout         = 0.12
    cfg_scale_infer     = 4.5          # Aesthetic fine-tunes are sharper -> 4.5 shines

    # Fine-Tuning Optimization (micro-step units; 1 opt step = accumulation_steps micro-steps)
    batch_size          = 16           # 16 x 2 (DDP) x 4 (accum) = 128 eff batch
    accumulation_steps  = 4
    max_steps           = 80_000       # 20,000 optimizer steps (~5.9 epochs on ~430k)
    learning_rate       = 2.5e-5       # UNet peak LR (~0.25x pretraining peak)
    tag_lr_mult         = 0.25         # TagEncoder peak LR = 6.25e-6 (prevents rare-tag drift!)
    freeze_tag_emb      = False
    weight_decay        = 0.01
    warmup_steps        = 2_400        # 600 optimizer steps
    min_lr_ratio        = 0.10         # decays to 2.5e-6
    gradient_clip       = 0.5
    use_amp             = True
    use_8bit_adam       = True
    betas               = (0.9, 0.99)

    # Multi-Bucket Mixing Weights (slight boost to hardest new ARs 9:16 & 16:9)
    buckets             = (0, 1, 2, 3, 4)
    bucket_weights      = {0: 0.22, 1: 0.16, 2: 0.16, 3: 0.22, 4: 0.24}
    max_cached_shards   = 9            # 5 active + 3 lookahead (~20.6 GB in /tmp)

    # Validation (static 5-bucket val_bucket_0..4 = 2,560 samples)
    eval_every          = 8_000        # every 2,000 opt steps
    val_seed            = 12345
    val_t_bins          = 5
    val_batch_size      = 16

    # Logging / Checkpointing / Sampling
    save_every          = 8_000        # every 2,000 opt steps
    sample_every        = 8_000        # every 2,000 opt steps
    log_every           = 100
    max_checkpoints     = 3
    num_inference_steps = 50

    # EMA (Fixed decay from step 1 — initialized from converged pretrained EMA!)
    use_ema             = True
    ema_decay           = 0.999
    ema_update_every    = 4            # MUST be multiple of accumulation_steps!

    # ── 5 Shared Cross-Bucket Prompts (rendered in ALL 5 ARs to spot stretching/duplication!) ──
    shared_sample_prompts = [
        "1girl, solo, looking at viewer, smile, blush, long hair, pink hair, blue eyes, school uniform, serafuku, cherry blossoms, petals, outdoors, blue sky, sunlight, lens flare, depth of field",
        "1girl, solo, looking at viewer, long hair, black hair, red eyes, gothic lolita, black dress, frills, moon, night sky, starry sky, glowing, light particles",
        "1boy, solo, male focus, looking at viewer, smile, messy hair, blonde hair, blue eyes, hoodie, headphones, city, street, sunset, orange sky, outdoors, backlighting, depth of field",
        "2girls, multiple girls, beach, swimsuit, bikini, summer, ocean, water, blue sky, cloud, sunlight, smile, outdoors",
        "no humans, scenery, cityscape, skyscraper, street, rain, puddle, reflection, neon lights, glowing, night, cloudy sky, depth of field",
    ]

    # ── 4 Aspect-Tailored Prompts Per Bucket (total 9 = 3x3 grid per bucket!) ──
    bucket_sample_prompts = {
        0: [  # 9:16 tall vertical (full body, tall scenery, standing)
            "1girl, solo, full body, standing, looking at viewer, very long hair, white hair, purple eyes, dress, ribbon, hair ornament, bare legs, heels, sky, cloud, floating hair, wind, outdoors",
            "1girl, solo, full body, standing, armor, breastplate, cape, red cape, holding sword, sword, ruins, stairs, mountain, cloudy sky, sunset, from below, depth of field",
            "1boy, solo, male focus, full body, standing, military uniform, peaked cap, black cape, gloves, boots, sword, castle, pillar, dark background",
            "1girl, solo, full body, kimono, red kimono, floral print, obi, paper lantern, torii, stairs, festival, night, fireworks, glowing",
        ],
        1: [  # 3:4 classic portrait (direct before/after comparison vs pretraining!)
            "1girl, solo, looking at viewer, smile, blush, long hair, black hair, blue eyes, breasts, shirt, jewelry, upper body, simple background, white background",
            "1girl, solo, looking at viewer, closed mouth, head tilt, long hair, grey hair, red eyes, maid, maid headdress, black dress, white apron, holding tray, teacup, indoors, window, light rays",
            "1boy, solo, male focus, looking at viewer, smile, short hair, brown hair, brown eyes, shirt, upper body, simple background, white background",
            "1girl, solo, looking at viewer, smile, blush, wavy hair, blonde hair, blue eyes, sun hat, straw hat, white dress, sundress, flower field, sunflower, sunlight, upper body",
        ],
        2: [  # 1:1 square (centered portraits, close-ups, cozy framing)
            "1girl, solo, looking at viewer, parted lips, head tilt, short hair, blue hair, yellow eyes, glasses, hoodie, sitting, on bed, stuffed toy, indoors, window, night, moon",
            "no humans, animal, cat, black cat, sitting, looking at viewer, yellow eyes, whiskers, collar, bell, window, curtains, windowsill, sunlight, potted plant, close-up",
            "1girl, solo, looking at viewer, open mouth, blush, ponytail, orange hair, green eyes, fox ears, fox tail, hair flower, kimono, candy apple, festival, night, upper body",
            "1girl, solo, closed eyes, smile, long hair, brown hair, witch hat, black dress, glowing, magic, sparkle, night sky, full moon, upper body",
        ],
        3: [  # 4:3 medium landscape (couples, classrooms, multi-character)
            "1girl, 1boy, hetero, couple, looking at another, holding hands, smile, blush, school uniform, blazer, autumn, autumn leaves, falling leaves, park, sunset, orange sky, outdoors",
            "2girls, multiple girls, looking at viewer, smile, blush, hug, school uniform, white shirt, plaid skirt, classroom, school desk, chalkboard, window, sunlight, indoors",
            "2boys, multiple boys, male focus, looking at another, smile, black hair, red hair, coat, scarf, gloves, winter clothes, snow, snowing, street, lamppost, night, outdoors",
            "1girl, solo, looking back, smile, twintails, aqua hair, aqua eyes, headphones, microphone, stage, crowd, confetti, glowing, sparkle, night, backlighting",
        ],
        4: [  # 16:9 wide cinematic (panoramic landscapes, 3+ girls, wide cinema shots)
            "3girls, multiple girls, smile, wading, bikini, swimsuit, beach, ocean, sand, palm tree, horizon, water, splashing, sunlight, blue sky, cloud, wide shot, outdoors",
            "no humans, scenery, fantasy, castle, mountain, river, bridge, clouds, golden hour, sunset, light rays, dramatic sky, wide shot, landscape",
            "1girl, solo, sitting, hill, grass, wind, floating hair, white dress, looking away, horizon, vast sky, cumulus clouds, ocean, sunlight, wide shot, outdoors",
            "1girl, solo, riding broom, flying, witch hat, black dress, cape, starry sky, full moon, clouds, cityscape below, magic, glowing, light particles, wide shot, night",
        ],
    }

    seed = 67


# ═══════════════════════════════════════════════════════════════════════════
# DDP & UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def setup_distributed():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, False, True, device
    rank       = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    device     = torch.device(f"cuda:{local_rank}")
    return rank, world_size, local_rank, True, (rank == 0), device


def cleanup_distributed(is_ddp):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def set_seed(seed, rank=0):
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark     = True


def _hf_auth_headers():
    tok = get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


class Logger:
    def __init__(self, log_dir, name):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file    = self.log_dir / f"{name}_{ts}.log"
        self.metric_file = self.log_dir / f"{name}_{ts}.jsonl"

    def log(self, msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        try:
            tqdm.write(line)
        except Exception:
            print(line, flush=True)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def log_metrics(self, step, metrics):
        rec = {"step": int(step), "ts": time.time(),
               **{k: float(v) for k, v in metrics.items()}}
        with open(self.metric_file, "a") as f:
            f.write(json.dumps(rec) + "\n")


class EMA:
    """Fine-tune EMA: fixed decay from step 1 (anchored at converged pretrained EMA!)."""
    def __init__(self, model, decay=0.999):
        self.decay  = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update_n(self, model, n=1):
        d = self.decay ** max(1, int(n))
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_shadow(self, model):
        self.backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}

    def state_dict(self): return self.shadow
    def load_state_dict(self, sd): self.shadow = sd


class CosineSchedule:
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr_ratio=0.10):
        self.optimizer  = optimizer
        self.warmup     = max(1, warmup_steps)
        self.total      = max(self.warmup + 1, total_steps)
        self.min_ratio  = min_lr_ratio
        self.base_lrs   = [g["lr"] for g in optimizer.param_groups]
        self.step_count = 0
        self._set_lr(0)

    def _set_lr(self, step):
        if step < self.warmup:
            ratio = step / self.warmup
        else:
            p = (step - self.warmup) / (self.total - self.warmup)
            p = min(1.0, max(0.0, p))
            ratio = self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base * ratio

    def step(self):
        self.step_count += 1
        self._set_lr(self.step_count)

    def state_dict(self):
        return {"step_count": self.step_count, "base_lrs": self.base_lrs,
                "warmup": self.warmup, "total": self.total, "min_ratio": self.min_ratio}

    def load_state_dict(self, sd):
        self.step_count = sd["step_count"]
        self.base_lrs   = sd["base_lrs"]
        self.warmup     = sd["warmup"]
        self.total      = sd["total"]
        self.min_ratio  = sd["min_ratio"]
        self._set_lr(self.step_count)


class HFSync:
    def __init__(self, repo_id, repo_type="model", max_queue=16):
        self.repo_id, self.repo_type = repo_id, repo_type
        self.api = HfApi()
        try:
            self.api.create_repo(repo_id=repo_id, repo_type=repo_type,
                                 private=True, exist_ok=True)
        except Exception as e:
            print(f"  ⚠️ create_repo: {e}")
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

    def submit(self, local_path, path_in_repo):
        try:
            self.q.put_nowait((local_path, path_in_repo))
        except queue.Full:
            print(f"  ⚠️ HF queue full: {os.path.basename(local_path)}", flush=True)

    def wait(self):
        self.stop.set()
        self.q.join()
        print(f"  ☁️  Uploaded {self._uploaded} file(s) ({len(self.errors)} errors)", flush=True)


def _ckpt_looks_valid(path):
    try:
        size = os.path.getsize(path)
        if size < 50_000_000:
            return False
        with open(path, "rb") as f:
            if f.read(2) != b"PK":
                return False
            f.seek(max(0, size - 2048))
            return b"PK\x05\x06" in f.read()
    except Exception:
        return False


def find_latest_ckpt(prefix, dirs):
    cands = []
    for prio, d in enumerate(dirs):
        for p in glob.glob(os.path.join(d, f"{prefix}_step_*.pt")):
            try:
                step = int(p.split("_step_")[-1].split(".")[0])
            except ValueError:
                continue
            if _ckpt_looks_valid(p):
                cands.append((step, p, prio))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[2]))
    return cands[0][1]


def manage_checkpoints(prefix, dirs, max_keep):
    all_ck = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, f"{prefix}_step_*.pt")):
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


# ═══════════════════════════════════════════════════════════════════════════
# MULTI-BUCKET DATASET + STATIC 5-BUCKET VAL + DEADLOCK-FREE PREFETCHER
# ═══════════════════════════════════════════════════════════════════════════
class ShardInfo:
    __slots__ = ("bucket", "bin_path", "mmap_path", "num_entries", "lh", "lw", "name", "remote_bin")

    def __init__(self, bucket, bin_path, mmap_path, num_entries, lh, lw, name, remote_bin):
        self.bucket, self.bin_path, self.mmap_path = bucket, bin_path, mmap_path
        self.num_entries, self.lh, self.lw = num_entries, lh, lw
        self.name, self.remote_bin = name, remote_bin


def scan_curated_repo(dataset_repo: str, buckets):
    api = HfApi()
    remote_files = set(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset"))

    train_infos, val_infos = [], []
    for b in buckets:
        W, H = BUCKET_DIMS[b]
        lw, lh = W // SPATIAL_COMPRESSION, H // SPATIAL_COMPRESSION

        # Training shards: latent_bucket_{b}_shard_{sid:04d}.mmap/.bin
        prefix = f"latent_bucket_{b}_shard_"
        mmaps = [f for f in remote_files if f.startswith(prefix) and f.endswith(".mmap")]
        mmaps.sort(key=lambda p: int(p.split("_shard_")[-1].split(".")[0]))
        for mp in mmaps:
            bp = mp[:-5] + ".bin"
            if bp in remote_files:
                train_infos.append((b, bp, mp, lh, lw))

        # Static validation file: val_bucket_{b}.mmap/.bin
        v_mp = f"val_bucket_{b}.mmap"
        v_bp = f"val_bucket_{b}.bin"
        if v_mp in remote_files and v_bp in remote_files:
            val_infos.append((b, v_bp, v_mp, lh, lw))

    return train_infos, val_infos, remote_files


def _direct_download_hf(repo_id: str, filename: str, local_path: str, stop_event=None):
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    headers = _hf_auth_headers()
    retry_wait = 2.0
    while not os.path.exists(local_path):
        if stop_event is not None and stop_event.is_set():
            return
        tmp_p = local_path + ".tmp"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                with open(tmp_p, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if stop_event is not None and stop_event.is_set():
                            return
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_p, local_path)
            return
        except Exception as e:
            print(f"  ⚠️ download retry ({filename}): {e} (wait {retry_wait}s)", flush=True)
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
            time.sleep(retry_wait)
            retry_wait = min(retry_wait * 2.0, 90.0)


def download_mmaps_and_val_on_rank0(dataset_repo, train_infos, val_infos, streaming_dir):
    os.makedirs(streaming_dir, exist_ok=True)
    for tmp in glob.glob(os.path.join(streaming_dir, "*.tmp")):
        try:
            os.remove(tmp)
        except OSError:
            pass

    print(f"  [Rank 0] Downloading {len(train_infos)} train .mmaps + {len(val_infos)} static val files...", flush=True)
    for (_, _, mp, _, _) in train_infos:
        lp = os.path.join(streaming_dir, mp)
        if not os.path.exists(lp):
            hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=mp, local_dir=streaming_dir)

    for (_, bp, mp, _, _) in val_infos:
        for fn in (mp, bp):
            lp = os.path.join(streaming_dir, fn)
            if not os.path.exists(lp):
                _direct_download_hf(dataset_repo, fn, lp)

    for tag_fn in ("tags_aesthetic.jsonl", "val_tags.jsonl"):
        lp = os.path.join(streaming_dir, tag_fn)
        if not os.path.exists(lp):
            hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=tag_fn, local_dir=streaming_dir)


def build_shard_list(infos, streaming_dir, strip_prefix="latent_"):
    shards = []
    for (b, bp, mp, lh, lw) in infos:
        local_mp = os.path.join(streaming_dir, mp)
        n = os.path.getsize(local_mp) // ENTRY_SIZE
        if n == 0:
            continue
        name = mp[:-5]
        if strip_prefix and name.startswith(strip_prefix):
            name = name[len(strip_prefix):]
        shards.append(ShardInfo(
            bucket=b,
            bin_path=os.path.join(streaming_dir, bp),
            mmap_path=local_mp,
            num_entries=n,
            lh=lh, lw=lw,
            name=name,
            remote_bin=bp,
        ))
    return shards


def load_tags_dict(tags_file: str) -> dict[tuple[str, int], str]:
    tags = {}
    with open(tags_file, "r") as f:
        for line in f:
            try:
                r = json.loads(line)
                tags[(r["shard"], int(r["idx"]))] = r["caption"]
            except Exception:
                continue
    return tags


def build_shard_visits(step_shard_idx: list[int], shards: list[ShardInfo], skip_until: int):
    """
    Decomposes step_shard_idx[skip_until:] per bucket into contiguous shard
    visits: list of (shard_idx, first_step, last_step) sorted by first_step.
    Guarantees:
      1. First 5 visits are ALWAYS the exact 5 active shards at `skip_until`
         (100% safe for both step-0 start AND mid-epoch Session-2 resume!).
      2. Wrapped shards (e.g. b2 pass 2) become separate visits, so Visit 1 is
         evicted immediately after Visit 1 finishes (zero disk pinning deadlock!).
    """
    cur_visit = {}  # bucket -> [si, first_step, last_step]
    visits = []     # list of (si, first_step, last_step)

    for step_k in range(skip_until, len(step_shard_idx)):
        si = step_shard_idx[step_k]
        b = shards[si].bucket
        if b not in cur_visit:
            cur_visit[b] = [si, step_k, step_k]
        elif cur_visit[b][0] == si:
            cur_visit[b][2] = step_k
        else:
            visits.append(tuple(cur_visit[b]))
            cur_visit[b] = [si, step_k, step_k]

    for v in cur_visit.values():
        visits.append(tuple(v))

    visits.sort(key=lambda x: x[1])
    return visits


class VisitBasedShardPrefetcher(threading.Thread):
    """
    Deadlock-free multi-bucket prefetcher driven by exact shard visits.
      - Downloads visits in strict first_step order.
      - Never downloads a future wrapped visit until within `lead_steps` of
        `step_ref[0]` (so Visit 1 is long evicted before Visit 2 downloads).
      - Keeps <= max_keep training .bin shards on disk (val_bucket_*.bin excluded).
    """
    def __init__(self, repo_id: str, visits: list[tuple[int, int, int]],
                 shards: list[ShardInfo], local_dir: str,
                 step_ref: list[int], max_keep: int = 9, lead_steps: int = 600):
        super().__init__(daemon=True)
        self.repo_id    = repo_id
        self.visits     = visits
        self.shards     = shards
        self.local_dir  = local_dir
        self.step_ref   = step_ref
        self.max_keep   = max_keep
        self.lead_steps = lead_steps
        self.stop_event = threading.Event()

    def _active_train_bins(self) -> int:
        return sum(
            1 for f in glob.glob(os.path.join(self.local_dir, "latent_*.bin"))
            if not f.endswith(".tmp")
        )

    def run(self):
        v_idx = 0
        while v_idx < len(self.visits) and not self.stop_event.is_set():
            si, first_step, _ = self.visits[v_idx]
            s = self.shards[si]

            # Wait until this visit is within lead_steps (or always fetch initial 5 active shards immediately)
            if v_idx >= 5 and (first_step - self.step_ref[0]) > self.lead_steps:
                time.sleep(0.5)
                continue

            if os.path.exists(s.bin_path) and os.path.getsize(s.bin_path) > 0:
                v_idx += 1
                continue

            if self._active_train_bins() >= self.max_keep:
                time.sleep(0.5)
                continue

            _direct_download_hf(self.repo_id, s.remote_bin, s.bin_path, stop_event=self.stop_event)
            if not self.stop_event.is_set():
                print(f"  [Prefetch] Ready: {os.path.basename(s.bin_path)} (for step {first_step})", flush=True)
            v_idx += 1


class MultiBucketLatentDataset(Dataset):
    """
    Multi-bucket latent+tag dataset with OrderedDict LRU mmap handles (keeps
    all 5 active bucket shards + extra lookahead handles open with ZERO thrashing!).
    """
    def __init__(self, shards: list[ShardInfo], mean: torch.Tensor, std: torch.Tensor,
                 tags: dict, vocab: dict, max_tags: int = 96, max_open_handles: int = 12):
        self.shards = shards
        self.mean = mean.float()
        self.std  = std.float().clamp(min=1e-4)
        self.C    = self.mean.shape[0]
        self.vocab = vocab
        self.max_tags = max_tags
        self.max_open = max_open_handles

        sizes = [s.num_entries for s in shards]
        self.cum = np.cumsum([0] + sizes)
        self.total = int(self.cum[-1])
        self._handles: OrderedDict = OrderedDict()

        # Pre-pack tag ids into compact flat int32 tensor (saves GBs of Python dict RAM!)
        all_ids = array.array("i")
        offsets = array.array("q", [0])
        for s in shards:
            for li in range(s.num_entries):
                cap = tags.get((s.name, li), "anime")
                ids = self._caption_to_id_list(cap)
                all_ids.extend(ids)
                offsets.append(len(all_ids))

        self.flat_tag_ids = torch.from_numpy(np.frombuffer(all_ids, dtype=np.int32).copy())
        self.tag_offsets  = torch.from_numpy(np.frombuffer(offsets, dtype=np.int64).copy())
        del all_ids, offsets

    def __len__(self): return self.total

    def _caption_to_id_list(self, caption: str) -> list[int]:
        raw = [t.strip().lower().replace(" ", "_") for t in caption.split(",") if t.strip()]
        seen, uniq = set(), []
        for t in raw:
            if t and t not in seen:
                seen.add(t)
                uniq.append(t)
        ids = [self.vocab[t] for t in uniq if t in self.vocab]
        if not ids:
            return [1]
        if len(ids) > self.max_tags:
            ids.sort(reverse=True)
            ids = ids[:self.max_tags]
        return ids

    def _ensure_open(self, si: int):
        if si in self._handles:
            self._handles.move_to_end(si)
            return
        while len(self._handles) >= self.max_open:
            _, (f_mm, mm, f_bin, bm) = self._handles.popitem(last=False)
            mm.close(); f_mm.close()
            bm.close(); f_bin.close()

        s = self.shards[si]
        while not (os.path.exists(s.mmap_path) and os.path.exists(s.bin_path)):
            time.sleep(0.1)

        f_mm = open(s.mmap_path, "rb")
        mm   = mmap.mmap(f_mm.fileno(), 0, access=mmap.ACCESS_READ)
        f_bin = open(s.bin_path, "rb")
        bm    = mmap.mmap(f_bin.fileno(), 0, access=mmap.ACCESS_READ)
        self._handles[si] = (f_mm, mm, f_bin, bm)

    def evict(self, si: int, delete_file: bool = True):
        if si in self._handles:
            f_mm, mm, f_bin, bm = self._handles.pop(si)
            mm.close(); f_mm.close()
            bm.close(); f_bin.close()
        if delete_file:
            target = self.shards[si].bin_path
            if os.path.exists(target) and os.path.basename(target).startswith("latent_"):
                try:
                    os.remove(target)
                except OSError as e:
                    print(f"  ⚠️ evict failed for {target}: {e}", flush=True)

    def _load_latent(self, si: int, li: int) -> torch.Tensor:
        self._ensure_open(si)
        _, mm, _, bm = self._handles[si]
        off = li * ENTRY_SIZE
        entry = mm[off:off + ENTRY_SIZE]
        if len(entry) != ENTRY_SIZE:
            raise IOError("short mmap")
        offset, length, _, _, _, _ = struct.unpack(ENTRY_FMT, entry)
        payload = bm[offset:offset + length]
        if len(payload) != length:
            raise IOError("short payload")
        arr = np.frombuffer(payload, dtype=np.uint16).copy()
        z = torch.from_numpy(arr).view(torch.bfloat16).float()
        s = self.shards[si]
        return z.view(self.C, s.lh, s.lw)

    def __getitem__(self, gidx: int):
        si = int(np.searchsorted(self.cum, gidx, side="right") - 1)
        base = int(self.cum[si])
        li = int(gidx - base)
        s = self.shards[si]
        for _ in range(3):
            try:
                z = self._load_latent(si, li)
                z = (z - self.mean[:, None, None]) / self.std[:, None, None]
                cur_g = base + li
                st = int(self.tag_offsets[cur_g])
                en = int(self.tag_offsets[cur_g + 1])
                return z, "", self.flat_tag_ids[st:en].long()
            except Exception as e:
                print(f"  ⚠️ load fail [{s.name}/{li}]: {e}", flush=True)
                li = (li + 1) % s.num_entries
        return torch.zeros(self.C, s.lh, s.lw), "", torch.tensor([1], dtype=torch.long)


class MultiBucketInterleavedSampler:
    """
    Lockstep DDP multi-bucket interleaved sampler:
      - Within each bucket, drains shards ONE shard at a time (shuffled order).
      - Across consecutive micro-steps, interleaves all 5 buckets according to
        `bucket_weights` (e.g. {0:0.22, 1:0.16, 2:0.16, 3:0.22, 4:0.24}) so
        every accumulation window averages gradients across multiple ARs!
      - Both DDP ranks run the EXACT same bucket & shard on micro-step k
        (zero NCCL straggler skew & deterministic shard first/last use steps!).
    """
    def __init__(self, shards: list[ShardInfo], batch_size: int, bucket_weights: dict[int, float],
                 seed: int = 42, rank: int = 0, world_size: int = 1):
        self.shards = shards
        self.batch_size = batch_size
        self.bucket_weights = bucket_weights
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.offsets = np.cumsum([0] + [s.num_entries for s in shards])
        self.epoch = 0
        self.skip_idx = 0

        self.batches: list[list[int]] = []
        self.step_shard_idx: list[int] = []
        self.shard_order: list[int] = []
        self.shard_last_step: dict[int, int] = {}
        self.step_to_prefetch_idx: list[int] = []
        self._rebuild()

    def _rebuild(self):
        rng = np.random.default_rng(self.seed + self.epoch * 7919)
        by_bucket = defaultdict(list)
        for si, s in enumerate(self.shards):
            by_bucket[s.bucket].append(si)

        # Build per-bucket queues of (shard_idx, [rank0_batch, rank1_batch, ...])
        bucket_queues = {}
        for b, s_idxs in sorted(by_bucket.items()):
            s_idxs = list(s_idxs)
            rng.shuffle(s_idxs)
            q = []
            for si in s_idxs:
                n = self.shards[si].num_entries
                base = int(self.offsets[si])
                n_groups = n // (self.batch_size * self.world_size)
                if n_groups == 0:
                    continue
                perm = rng.permutation(n)[:n_groups * self.batch_size * self.world_size]
                perm = perm.reshape(n_groups, self.world_size, self.batch_size)
                for g in range(n_groups):
                    q.append((si, (base + perm[g]).tolist()))
            if q:
                bucket_queues[b] = q

        buckets = sorted(bucket_queues.keys())
        probs = np.array([self.bucket_weights[b] for b in buckets], dtype=np.float64)
        probs /= probs.sum()

        # Epoch length = sum of all available unique groups across buckets.
        # Smaller buckets (like b2) wrap cleanly once exhausted so all 5 buckets
        # maintain exact target mixing ratios through the entire epoch!
        total_steps = sum(len(q) for q in bucket_queues.values())
        ptrs = {b: 0 for b in buckets}

        self.batches = []
        self.step_shard_idx = []
        first_seen_step = {}
        self.shard_last_step = {}

        for step_k in range(total_steps):
            b = int(rng.choice(buckets, p=probs))
            q = bucket_queues[b]
            if ptrs[b] >= len(q):
                # Wrap bucket cleanly on its SAME shard order to avoid thrashing disk
                ptrs[b] = 0
            si, group_batches = q[ptrs[b]]
            ptrs[b] += 1

            self.batches.append(group_batches[self.rank])
            self.step_shard_idx.append(si)
            if si not in first_seen_step:
                first_seen_step[si] = step_k
            self.shard_last_step[si] = step_k

        # Exact prefetch order sorted by first step each shard is needed!
        self.shard_order = sorted(first_seen_step.keys(), key=lambda si: first_seen_step[si])
        si_to_pref = {si: idx for idx, si in enumerate(self.shard_order)}
        self.step_to_prefetch_idx = [si_to_pref[si] for si in self.step_shard_idx]

    def set_epoch(self, epoch: int, skip_idx: int = 0):
        self.epoch = epoch
        self.skip_idx = skip_idx
        self._rebuild()

    def __len__(self): return max(0, len(self.batches) - self.skip_idx)
    def __iter__(self): return iter(self.batches[self.skip_idx:])


def build_static_val_batches(val_ds: MultiBucketLatentDataset, batch_size: int) -> list[tuple[int, list[int]]]:
    """Returns list of (bucket_id, [global_indices]) for the static 5-bucket val set."""
    batches = []
    for si, s in enumerate(val_ds.shards):
        base = int(val_ds.cum[si])
        n = s.num_entries
        for i in range(0, n, batch_size):
            end = min(i + batch_size, n)
            if end > i:
                batches.append((s.bucket, list(range(base + i, base + end))))
    return batches


# ═══════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE (100% EXACT WEIGHT-COMPATIBLE MATCH TO train.py!)
# ═══════════════════════════════════════════════════════════════════════════
class SelfAttention(nn.Module):
    def __init__(self, channels, num_heads=8):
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
    def __init__(self, channels, context_dim, num_heads=8):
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
    def __init__(self, channels, context_dim, num_heads=8, use_ckpt=False):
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
        if self.use_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._fwd, x, context, attn_mask, use_reentrant=False
            )
        return self._fwd(x, context, attn_mask)


class TagEncoder(nn.Module):
    def __init__(self, vocab_size, dim=768, layers=2, heads=8, dropout=0.0):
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
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim, self.max_period = dim, max_period

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(self.max_period) *
                          torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, dropout=0.0, use_ckpt=False):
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
        if self.use_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(self._fwd, x, t_emb, use_reentrant=False)
        return self._fwd(x, t_emb)


class UNet(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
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


# ═══════════════════════════════════════════════════════════════════════════
# FLOW MATCHING SCHEDULER & DECODER
# ═══════════════════════════════════════════════════════════════════════════
class FlowMatchingScheduler:
    def __init__(self, cfg: Config):
        self.T = cfg.num_train_timesteps
        self.cfg = cfg

    def sample_timesteps(self, B, device):
        if self.cfg.use_logit_normal_t:
            u = torch.randn(B, device=device) * self.cfg.logit_normal_std + self.cfg.logit_normal_mean
            t_norm = torch.sigmoid(u)
        else:
            t_norm = torch.rand(B, device=device)
        if self.cfg.time_shift != 1.0:
            s = self.cfg.time_shift
            t_norm = t_norm / (s - (s - 1.0) * t_norm)
        return (t_norm * self.T).long().clamp(0, self.T - 1)

    def add_noise(self, x_data, noise, t_int):
        tn = (t_int.float() / self.T).view(-1, 1, 1, 1)
        return (1.0 - tn) * noise + tn * x_data

    def get_velocity(self, x_data, noise):
        return x_data - noise

    @torch.no_grad()
    def sample(self, model, shape, num_steps, device,
               text_emb, uncond_emb, text_mask=None,
               guidance_scale=4.5, uncond_mask=None):
        x = torch.randn(shape, device=device)
        u = torch.linspace(0, 1, num_steps + 1, device=device)
        if self.cfg.time_shift != 1.0:
            s = self.cfg.time_shift
            u = u / (s - (s - 1.0) * u)
        ts_float = u * self.T

        if guidance_scale > 1.0:
            combined_ctx = torch.cat([uncond_emb, text_emb])
            if text_mask is not None:
                um = uncond_mask if uncond_mask is not None else torch.ones_like(text_mask)
                combined_mask = torch.cat([um, text_mask], dim=0)
            else:
                combined_mask = None

        for step_idx in range(num_steps):
            t_curr = ts_float[step_idx]
            dt = u[step_idx + 1] - u[step_idx]
            t_batch = torch.full((shape[0],), int(t_curr.item()), device=device, dtype=torch.long)

            if guidance_scale > 1.0:
                x_in = torch.cat([x, x])
                t_in = torch.cat([t_batch, t_batch])
                with autocast("cuda", enabled=self.cfg.use_amp):
                    v = model(x_in, t_in, combined_ctx, combined_mask)
                v_uncond, v_cond = v.chunk(2)
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                with autocast("cuda", enabled=self.cfg.use_amp):
                    v = model(x, t_batch, text_emb, text_mask)
            x = x + v * dt
        return x


@torch.no_grad()
def decode_latents(latents_norm, vae, stats):
    mean = stats["mean"].to(latents_norm.device).view(1, -1, 1, 1)
    std  = stats["std"].to(latents_norm.device).view(1, -1, 1, 1)
    z = latents_norm * std + mean
    z = z - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR
    images = vae.decode(z.to(vae.dtype)).sample
    return (images / 2.0 + 0.5).clamp(0, 1)


def _align_state_dict_keys(sd, target_keys, label):
    sd_keys = set(sd.keys())
    if sd_keys == target_keys:
        return sd
    if all(f"_orig_mod.{k}" in target_keys for k in sd_keys):
        print(f"  ⚙️ adding _orig_mod prefix ({label})", flush=True)
        return {f"_orig_mod.{k}": v for k, v in sd.items()}
    if all(k.replace("_orig_mod.", "", 1) in target_keys for k in sd_keys):
        print(f"  ⚙️ stripping _orig_mod prefix ({label})", flush=True)
        return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd


# ═══════════════════════════════════════════════════════════════════════════
# FINE-TUNE TRAINER
# ═══════════════════════════════════════════════════════════════════════════
class FineTuneTrainer:
    def __init__(self, model, ddp_model, cfg: Config, steps_per_epoch: int, device,
                 logger, local_ckpt_dir, local_sample_dir, hf_sync, is_main,
                 vocab: dict, rank: int = 0):
        assert cfg.ema_update_every % cfg.accumulation_steps == 0, (
            f"ema_update_every ({cfg.ema_update_every}) must be a multiple of "
            f"accumulation_steps ({cfg.accumulation_steps})"
        )
        self.model            = model
        self.ddp_model        = ddp_model
        self.cfg              = cfg
        self.device           = device
        self.logger           = logger
        self.is_main          = is_main
        self.rank             = rank
        self.vocab            = vocab
        self.sched            = FlowMatchingScheduler(cfg)
        self.local_ckpt_dir   = local_ckpt_dir
        self.local_sample_dir = local_sample_dir
        self.hf_sync          = hf_sync
        self.steps_per_epoch  = steps_per_epoch

        # Optionally freeze TagEncoder embeddings
        if cfg.freeze_tag_emb:
            for n, p in model.named_parameters():
                if "tag_encoder.emb.weight" in n:
                    p.requires_grad_(False)

        # Split into 3 param groups: UNet (full LR), TagEncoder.tf (low LR), TagEncoder.emb (low LR, 0 WD)
        unet_params, tag_tf_params, tag_emb_params = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "tag_encoder.emb.weight" in n:
                tag_emb_params.append(p)
            elif "tag_encoder." in n:
                tag_tf_params.append(p)
            else:
                unet_params.append(p)

        tag_lr = cfg.learning_rate * cfg.tag_lr_mult
        param_groups = [
            {"params": unet_params,    "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
            {"params": tag_tf_params,  "lr": tag_lr,            "weight_decay": cfg.weight_decay},
        ]
        if tag_emb_params:
            param_groups.append(
                {"params": tag_emb_params, "lr": tag_lr, "weight_decay": 0.0}
            )

        if cfg.use_8bit_adam:
            self.opt = bnb.optim.AdamW8bit(param_groups, lr=cfg.learning_rate, betas=cfg.betas)
        else:
            self.opt = torch.optim.AdamW(param_groups, lr=cfg.learning_rate, betas=cfg.betas)

        self.scaler = GradScaler("cuda") if cfg.use_amp else None
        self.ema    = EMA(model, cfg.ema_decay) if cfg.use_ema else None

        self.global_step    = 0
        self.epoch          = 0
        self.batch_in_epoch = 0
        self.best_val_loss  = float("inf")

        eff_warmup = max(1, cfg.warmup_steps // cfg.accumulation_steps)
        eff_total  = max(eff_warmup + 1, cfg.max_steps // cfg.accumulation_steps)
        self.lr_sched = CosineSchedule(self.opt, eff_warmup, eff_total, cfg.min_lr_ratio)

    def _raw_model(self):
        return self.model._orig_mod if hasattr(self.model, "_orig_mod") else self.model

    def init_from_pretrained(self, path: str):
        """Loads PRETRAINED EMA weights into model and anchors a fresh EMA & optimizer."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        target_keys = set(self.model.state_dict().keys())

        base_sd = _align_state_dict_keys(ckpt["model_state_dict"], target_keys, "pretrain_model")
        self.model.load_state_dict(base_sd, strict=True)

        if ckpt.get("ema_state_dict"):
            ema_sd = _align_state_dict_keys(ckpt["ema_state_dict"], target_keys, "pretrain_ema")
            loaded_cnt = 0
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if n in ema_sd:
                        p.copy_(ema_sd[n].to(p.device, dtype=p.dtype))
                        loaded_cnt += 1
            print(f"✓ Fine-tune initialized from PRETRAINED EMA ({loaded_cnt} tensors) from {path}", flush=True)
        else:
            print(f"⚠ No ema_state_dict in {path}; initialized from raw model_state_dict.", flush=True)

        # Anchor fresh EMA at the converged pretrained EMA weights!
        if self.ema is not None:
            self.ema = EMA(self.model, self.cfg.ema_decay)
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.best_val_loss = float("inf")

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

    def train_step(self, latents: torch.Tensor, tag_ids: torch.Tensor):
        self.ddp_model.train()
        B = latents.shape[0]
        tag_ids = tag_ids.to(self.device, non_blocking=True)

        with torch.no_grad():
            if self.cfg.tag_dropout_per_tag > 0:
                drop = torch.rand(tag_ids.shape, device=tag_ids.device) < self.cfg.tag_dropout_per_tag
                drop &= (tag_ids != 0) & (tag_ids != 1)
                tag_ids = tag_ids.clone()
                tag_ids[drop] = 0

            all_pad = tag_ids.eq(0).all(dim=1)
            if all_pad.any():
                tag_ids = tag_ids.clone()
                tag_ids[all_pad, 0] = 1

            cfg_drop = torch.rand(B, device=self.device) < self.cfg.cfg_dropout
            if cfg_drop.any():
                tag_ids = tag_ids.clone()
                tag_ids[cfg_drop] = 0
                tag_ids[cfg_drop, 0] = 1

        noise = torch.randn_like(latents)
        t = self.sched.sample_timesteps(B, self.device)
        x_t = self.sched.add_noise(latents, noise, t)
        v_target = self.sched.get_velocity(latents, noise)

        is_sync_step = (self.global_step + 1) % self.cfg.accumulation_steps == 0
        sync_context = self.ddp_model.no_sync if (not is_sync_step and hasattr(self.ddp_model, "no_sync")) else nullcontext

        with sync_context():
            with autocast("cuda", enabled=self.cfg.use_amp):
                text_emb, text_mask = self._raw_model().tag_encoder(tag_ids)
                v_pred = self.ddp_model(x_t, t, text_emb, text_mask)

            with autocast("cuda", enabled=False):
                loss = F.mse_loss(v_pred.float(), v_target.float())
            loss_scaled = loss / self.cfg.accumulation_steps

            if self.scaler is not None:
                self.scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

        gnorm = None
        if is_sync_step:
            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.cfg.gradient_clip,
            ))
            if self.scaler is not None:
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.lr_sched.step()

            if self.ema is not None and (self.global_step + 1) % self.cfg.ema_update_every == 0:
                eff_updates = self.cfg.ema_update_every // self.cfg.accumulation_steps
                self.ema.update_n(self.model, n=eff_updates)

        self.global_step += 1
        out = {
            "loss": float(loss.item()),
            "lr": float(self.opt.param_groups[0]["lr"]),
        }
        if gnorm is not None:
            out["gnorm"] = gnorm
        return out

    @torch.no_grad()
    def validate_5buckets(self, val_batches: list[tuple[int, list[int]]], val_ds: MultiBucketLatentDataset):
        """
        Deterministic 5-bucket validation on EMA weights (from step 0 onward!).
        Logs macro val_loss, per-bucket val_b0..val_b4, and per-t val_t0.1..0.9.
        """
        if not val_batches:
            return None

        self.model.eval()
        n_bins = self.cfg.val_t_bins

        if dist.is_initialized():
            world, rank = dist.get_world_size(), dist.get_rank()
        else:
            world, rank = 1, 0
        my_batches = val_batches[rank::world] if world > 1 else val_batches

        cpu_state   = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()

        bin_sum    = torch.zeros(n_bins, device=self.device)
        bin_count  = torch.zeros(n_bins, device=self.device)
        bkt_sum    = torch.zeros(5, device=self.device)
        bkt_count  = torch.zeros(5, device=self.device)

        applied = False
        try:
            if self.ema is not None:
                self.ema.apply_shadow(self.model)
                applied = True

            for vi_local, (b_id, batch_indices) in enumerate(my_batches):
                global_vi = rank + vi_local * world
                torch.manual_seed(self.cfg.val_seed + global_vi)
                torch.cuda.manual_seed_all(self.cfg.val_seed + global_vi)

                items   = [val_ds[i] for i in batch_indices]
                latents = torch.stack([it[0] for it in items]).to(self.device, non_blocking=True)
                tag_ids = collate_tag_ids([it[2] for it in items]).to(self.device, non_blocking=True)
                B = latents.shape[0]

                noise    = torch.randn_like(latents)
                v_target = self.sched.get_velocity(latents, noise)
                idx      = torch.arange(B, device=self.device)
                t_bin    = (global_vi * B + idx) % n_bins
                t_norm   = (t_bin.float() + 0.5) / n_bins
                t        = (t_norm * self.sched.T).long().clamp(0, self.sched.T - 1)
                x_t      = self.sched.add_noise(latents, noise, t)

                with autocast("cuda", enabled=self.cfg.use_amp):
                    text_emb, text_mask = self._raw_model().tag_encoder(tag_ids)
                    v_pred = self.model(x_t, t, text_emb, text_mask)
                with autocast("cuda", enabled=False):
                    per_sample = F.mse_loss(v_pred.float(), v_target.float(), reduction="none").mean(dim=(1, 2, 3))

                bin_sum.scatter_add_(0, t_bin, per_sample)
                bin_count.scatter_add_(0, t_bin, torch.ones_like(per_sample))
                bkt_sum[b_id]   += per_sample.sum()
                bkt_count[b_id] += B
        finally:
            if applied:
                self.ema.restore(self.model)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state_all(cuda_states)
            self.ddp_model.train()

        if dist.is_initialized():
            dist.all_reduce(bin_sum,   op=dist.ReduceOp.SUM)
            dist.all_reduce(bin_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(bkt_sum,   op=dist.ReduceOp.SUM)
            dist.all_reduce(bkt_count, op=dist.ReduceOp.SUM)

        per_bin = (bin_sum / bin_count.clamp(min=1)).cpu()
        per_bkt = (bkt_sum / bkt_count.clamp(min=1)).cpu()
        valid_b = [b for b in range(5) if bkt_count[b].item() > 0]
        macro_val = float(np.mean([per_bkt[b].item() for b in valid_b])) if valid_b else float("nan")

        return {
            "val_loss": macro_val,
            "val_buckets": {b: per_bkt[b].item() for b in valid_b},
            "val_loss_t": {round((j + 0.5) / n_bins, 3): per_bin[j].item()
                           for j in range(n_bins) if bin_count[j].item() > 0},
        }

    @torch.no_grad()
    def sample_all_buckets(self, vae, stats, step: int, num_steps=None, seed=42, sample_bs=3):
        """Renders a 3x3 sample grid for EACH of the 5 buckets (5 shared + 4 bucket-tailored)."""
        self.model.eval()
        num_steps = num_steps or self.cfg.num_inference_steps
        g_scale = self.cfg.cfg_scale_infer

        cpu_state   = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()
        saved_paths = []
        applied = False

        try:
            if self.ema is not None:
                self.ema.apply_shadow(self.model)
                applied = True

            for b in self.cfg.buckets:
                shape = BUCKET_LATENT_SHAPES[b]
                prompts = self.cfg.shared_sample_prompts + self.cfg.bucket_sample_prompts[b]
                torch.manual_seed(seed + b * 101)
                torch.cuda.manual_seed_all(seed + b * 101)

                all_imgs = []
                for s0 in range(0, len(prompts), sample_bs):
                    chunk = prompts[s0:s0 + sample_bs]
                    tag_ids_c = collate_tag_ids([self._parse_prompt_to_ids(p) for p in chunk]).to(self.device)
                    uncond_ids = torch.zeros_like(tag_ids_c)
                    uncond_ids[:, 0] = 1
                    with autocast("cuda", enabled=self.cfg.use_amp):
                        text_emb, text_mask = self._raw_model().tag_encoder(tag_ids_c)
                        uncond_emb, uncond_mask = self._raw_model().tag_encoder(uncond_ids)

                    lat = self.sched.sample(
                        self.model, (len(chunk), *shape),
                        num_steps, self.device,
                        text_emb, uncond_emb, text_mask,
                        guidance_scale=g_scale, uncond_mask=uncond_mask,
                    )
                    all_imgs.append(decode_latents(lat, vae, stats).cpu())

                grid_imgs = torch.cat(all_imgs, dim=0)
                png = os.path.join(self.local_sample_dir, f"ft_step_{step:07d}_b{b}.png")
                save_image(grid_imgs, png, nrow=3)
                saved_paths.append(png)
                if self.hf_sync is not None:
                    self.hf_sync.submit(png, self._hf_path(f"samples/{os.path.basename(png)}"))
        finally:
            if applied:
                self.ema.restore(self.model)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state_all(cuda_states)
            self.ddp_model.train()

        return saved_paths

    def _hf_path(self, rel_path: str) -> str:
        pref = self.cfg.hf_subdir.strip("/")
        return f"{pref}/{rel_path}" if pref else rel_path

    def _push_logs(self):
        if self.hf_sync is None or self.logger is None:
            return
        for fp in (self.logger.metric_file, self.logger.log_file):
            if os.path.exists(fp):
                self.hf_sync.submit(str(fp), self._hf_path(f"logs/{os.path.basename(fp)}"))

    def save(self, step_tag: str, is_best: bool = False):
        path = os.path.join(self.local_ckpt_dir, f"unet_ft_step_{step_tag}.pt")
        tmp_path = path + ".tmp"

        model_sd = self.model.state_dict()
        if any(k.startswith("_orig_mod.") for k in model_sd):
            model_sd = {k.replace("_orig_mod.", "", 1): v for k, v in model_sd.items()}

        ema_sd = None
        if self.ema is not None:
            ema_sd = self.ema.state_dict()
            if any(k.startswith("_orig_mod.") for k in ema_sd):
                ema_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ema_sd.items()}

        if self.batch_in_epoch >= self.steps_per_epoch:
            save_epoch, save_batch = self.epoch + 1, 0
        else:
            save_epoch, save_batch = self.epoch, self.batch_in_epoch

        ckpt = {
            "model_state_dict":     model_sd,
            "optimizer_state_dict": self.opt.state_dict(),
            "scheduler_state_dict": self.lr_sched.state_dict(),
            "scaler_state_dict":    self.scaler.state_dict() if self.scaler else None,
            "ema_state_dict":       ema_sd,
            "epoch":                save_epoch,
            "step":                 self.global_step,
            "batch_in_epoch":       save_batch,
            "best_val_loss":        self.best_val_loss,
            "cpu_rng":              torch.get_rng_state(),
            "cuda_rng":             torch.cuda.get_rng_state_all(),
        }
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, path)
        print(f"✓ saved {path}", flush=True)

        if self.hf_sync is not None:
            self.hf_sync.submit(path, self._hf_path(f"checkpoints/{os.path.basename(path)}"))

        if is_best:
            best = os.path.join(self.local_ckpt_dir, "unet_ft_best.pt")
            best_tmp = best + ".tmp"
            shutil.copyfile(path, best_tmp)
            os.replace(best_tmp, best)
            if self.hf_sync is not None:
                self.hf_sync.submit(best, self._hf_path("checkpoints/unet_ft_best.pt"))

        self._push_logs()

    def load(self, path: str):
        """Resumes an in-progress FINE-TUNE checkpoint (loads optimizer/sched/EMA/step)."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        sd = _align_state_dict_keys(ckpt["model_state_dict"], set(self.model.state_dict().keys()), "model")
        self.model.load_state_dict(sd, strict=True)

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
        if self.ema and ckpt.get("ema_state_dict"):
            ema_sd = _align_state_dict_keys(ckpt["ema_state_dict"], set(self.ema.shadow.keys()), "ema")
            self.ema.load_state_dict(ema_sd)

        self.epoch          = ckpt.get("epoch", 0)
        self.global_step    = ckpt.get("step", 0)
        self.batch_in_epoch = ckpt.get("batch_in_epoch", 0)
        self.best_val_loss  = ckpt.get("best_val_loss", float("inf"))

        if "cpu_rng" in ckpt:
            torch.set_rng_state(ckpt["cpu_rng"].cpu())
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        if self.rank > 0:
            set_seed(self.cfg.seed + self.global_step, rank=self.rank)

        eff_total = max(1, self.cfg.max_steps // self.cfg.accumulation_steps)
        if self.lr_sched.total != eff_total:
            self.lr_sched.total = eff_total
            self.lr_sched._set_lr(self.lr_sched.step_count)

        print(f"✓ Resumed fine-tune from {path} (ep={self.epoch+1}, step={self.global_step}, "
              f"batch_in_epoch={self.batch_in_epoch})", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser(description="5-Bucket + Aesthetic Flow-Matching Fine-Tuning")
    ap.add_argument("--dataset_repo", default=DEFAULT_DATASET_REPO)
    ap.add_argument("--hf_repo",      default=DEFAULT_HF_REPO)
    ap.add_argument("--hf_subdir",    default="",
                    help="Optional subdirectory inside --hf_repo (e.g. finetune_5b)")
    ap.add_argument("--local_root",   default=DEFAULT_LOCAL_ROOT)
    ap.add_argument("--init_from",    required=True,
                    help="Path to pretrained 1M-step checkpoint (.pt) — loads its EMA weights if no FT ckpt exists")
    ap.add_argument("--stats_path",   required=True,
                    help="Path to EXACT pretraining latent_stats.pt (REQUIRED — never recomputed!)")
    ap.add_argument("--tag_vocab",    default="/kaggle/working/tag_vocab.json")
    ap.add_argument("--tag_init",     default="/kaggle/working/tag_init.pt")
    ap.add_argument("--resume",       default=None, help="Explicit fine-tune checkpoint to resume")
    ap.add_argument("--batch_size",   type=int, default=None)
    ap.add_argument("--accum",        type=int, default=None)
    ap.add_argument("--lr",           type=float, default=None)
    ap.add_argument("--tag_lr_mult",  type=float, default=None)
    ap.add_argument("--max_steps",    type=int, default=None, help="Total micro-steps (opt_steps * accum)")
    ap.add_argument("--time_shift",   type=float, default=None)
    ap.add_argument("--max_cached_shards", type=int, default=9,
                    help="Max train .bin shards kept in /tmp (8=~20.6GB; set 25+ to keep all 56GB local)")
    ap.add_argument("--freeze_tag_emb", action="store_true")
    ap.add_argument("--grad_ckpt",    action="store_true")
    ap.add_argument("--compile",      action="store_true")
    ap.add_argument("--no_hf_sync",   action="store_true")
    ap.add_argument("--smoke_test",   action="store_true",
                    help="3-min verification: Step-0 5-bucket val + 16 micro-steps + 10-step 5-bucket sample + save")
    return ap.parse_args()


def main():
    args = parse_args()
    rank, world_size, local_rank, is_ddp, is_main, device = setup_distributed()

    def log(msg, force=False):
        if is_main or force:
            print(msg, flush=True)

    cfg = Config()
    cfg.dataset_repo   = args.dataset_repo
    cfg.hf_repo_id     = args.hf_repo
    cfg.hf_subdir      = args.hf_subdir
    cfg.local_root     = args.local_root
    cfg.stats_path     = args.stats_path
    cfg.tag_vocab_path = args.tag_vocab
    cfg.tag_init_path  = args.tag_init
    cfg.max_cached_shards = args.max_cached_shards
    cfg.freeze_tag_emb = args.freeze_tag_emb
    if args.grad_ckpt:          cfg.use_checkpoint     = True
    if args.batch_size:         cfg.batch_size         = args.batch_size
    if args.accum:
        cfg.accumulation_steps = args.accum
        cfg.ema_update_every   = args.accum
    if args.lr:                 cfg.learning_rate      = args.lr
    if args.tag_lr_mult is not None: cfg.tag_lr_mult   = args.tag_lr_mult
    if args.max_steps:          cfg.max_steps          = args.max_steps
    if args.time_shift:         cfg.time_shift         = args.time_shift

    if args.smoke_test:
        cfg.max_steps = 16
        cfg.warmup_steps = 8
        cfg.eval_every = 16
        cfg.sample_every = 16
        cfg.save_every = 16
        cfg.log_every = 4
        cfg.num_inference_steps = 10

    assert os.path.exists(cfg.stats_path), f"Pretraining latent_stats.pt missing: {cfg.stats_path}"
    assert os.path.exists(cfg.tag_vocab_path), f"tag_vocab.json missing: {cfg.tag_vocab_path}"
    assert os.path.exists(args.init_from), f"--init_from checkpoint missing: {args.init_from}"

    set_seed(cfg.seed, rank=rank)
    eff_bs = cfg.batch_size * world_size * cfg.accumulation_steps

    log("\n" + "=" * 76)
    log(f"5-BUCKET AESTHETIC FINE-TUNE | rank={rank}/{world_size} | {torch.cuda.get_device_name(local_rank)}")
    log(f"  eff_batch   = {cfg.batch_size} x {world_size} (DDP) x {cfg.accumulation_steps} (accum) = {eff_bs}")
    log(f"  max_steps   = {cfg.max_steps:,} micro ({cfg.max_steps // cfg.accumulation_steps:,} opt steps)")
    log(f"  UNet LR     = {cfg.learning_rate:.1e} | TagEncoder LR = {cfg.learning_rate * cfg.tag_lr_mult:.1e}")
    log(f"  time_shift  = {cfg.time_shift} | ema_decay = {cfg.ema_decay} | cfg_drop = {cfg.cfg_dropout}")
    log(f"  weights     = {cfg.bucket_weights} | max_cached_shards = {cfg.max_cached_shards}")
    log(f"  dataset     = {cfg.dataset_repo} -> output HF = {cfg.hf_repo_id}")
    log("=" * 76 + "\n")

    local_ckpt   = os.path.join(cfg.local_root, "checkpoints")
    local_sample = os.path.join(cfg.local_root, "samples")
    local_log    = os.path.join(cfg.local_root, "logs")
    for d in (local_ckpt, local_sample, local_log):
        os.makedirs(d, exist_ok=True)

    logger = Logger(local_log, "unet_ft_5b") if is_main else None
    hf_sync = HFSync(cfg.hf_repo_id, repo_type="model") if (is_main and not args.no_hf_sync) else None

    # ── Scan curated dataset & download .mmaps + static 5-bucket val on Rank 0 ──
    if is_main:
        log("Scanning curated 5-bucket dataset on HF...")
        train_infos, val_infos, _ = scan_curated_repo(cfg.dataset_repo, cfg.buckets)
        if not train_infos:
            sys.exit(f"No training shards found in {cfg.dataset_repo}")
        download_mmaps_and_val_on_rank0(cfg.dataset_repo, train_infos, val_infos, cfg.streaming_dir)
    else:
        train_infos, val_infos = None, None

    if is_ddp:
        obj = [train_infos, val_infos]
        dist.broadcast_object_list(obj, src=0)
        train_infos, val_infos = obj
        dist.barrier()

    train_shards = build_shard_list(train_infos, cfg.streaming_dir, strip_prefix="latent_")
    val_shards   = build_shard_list(val_infos,   cfg.streaming_dir, strip_prefix="")
    log(f"✓ Found {len(train_shards)} train shards ({sum(s.num_entries for s in train_shards):,} latents) "
        f"+ {len(val_shards)} val files ({sum(s.num_entries for s in val_shards):,} latents)")

    # Load exact pretraining stats & vocab
    stats = torch.load(cfg.stats_path, map_location="cpu", weights_only=False)
    vocab = json.load(open(cfg.tag_vocab_path))
    log(f"✓ Loaded exact pretraining latent_stats.pt & tag_vocab ({len(vocab):,} tags)")

    # Build train & static val datasets
    train_tags = load_tags_dict(os.path.join(cfg.streaming_dir, "tags_aesthetic.jsonl"))
    val_tags   = load_tags_dict(os.path.join(cfg.streaming_dir, "val_tags.jsonl"))

    train_ds = MultiBucketLatentDataset(
        train_shards, stats["mean"], stats["std"], train_tags, vocab,
        max_tags=cfg.tag_max_len, max_open_handles=6,
    )
    val_ds = MultiBucketLatentDataset(
        val_shards, stats["mean"], stats["std"], val_tags, vocab,
        max_tags=cfg.tag_max_len, max_open_handles=8,
    )
    del train_tags, val_tags
    gc.collect()

    batch_sampler = MultiBucketInterleavedSampler(
        train_shards, cfg.batch_size, cfg.bucket_weights,
        seed=cfg.seed, rank=rank, world_size=world_size,
    )
    val_batches = build_static_val_batches(val_ds, cfg.val_batch_size)
    steps_per_epoch = len(batch_sampler)
    log(f"✓ Steps/epoch (per rank): {steps_per_epoch:,} micro ({steps_per_epoch // cfg.accumulation_steps:,} opt) | "
        f"Val batches: {len(val_batches)}")

    # Build UNet + optional compile + DDP
    raw_unet = UNet(cfg, vocab_size=len(vocab)).to(device)
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        log("Compiling UNet (mode=default, dynamo cache_size_limit=64)...")
        raw_unet = torch.compile(raw_unet, mode="default")

    ddp_model = DDP(raw_unet, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False) if is_ddp else raw_unet

    if is_main:
        n_par = sum(p.numel() for p in raw_unet.parameters() if p.requires_grad)
        log(f"✓ UNet trainable params: {n_par/1e6:.2f}M")

    trainer = FineTuneTrainer(
        raw_unet, ddp_model, cfg, steps_per_epoch, device, logger,
        local_ckpt, local_sample, hf_sync, is_main, vocab, rank=rank,
    )

    # ── Auto-pull latest FINE-TUNE checkpoint from HF (never confuses with pretrain!) ──
    if is_main and not args.no_hf_sync and not args.smoke_test:
        try:
            files = HfApi().list_repo_files(cfg.hf_repo_id, repo_type="model")
            hf_ckpts = []
            ckpt_prefix = trainer._hf_path("checkpoints/unet_ft_step_")
            for f in files:
                if f.startswith(ckpt_prefix) and f.endswith(".pt"):
                    try:
                        hf_ckpts.append((int(f.split("_step_")[-1].split(".")[0]), f))
                    except ValueError:
                        pass
            if hf_ckpts:
                hf_ckpts.sort()
                hf_step, hf_path = hf_ckpts[-1]
                local_step = 0
                for p_ck in glob.glob(os.path.join(local_ckpt, "unet_ft_step_*.pt")):
                    try:
                        local_step = max(local_step, int(p_ck.split("_step_")[-1].split(".")[0]))
                    except ValueError:
                        pass
                if hf_step > local_step:
                    log(f"☁️ Pulling fine-tune checkpoint step {hf_step} from HF ({hf_path})...")
                    cached_ck = hf_hub_download(repo_id=cfg.hf_repo_id, filename=hf_path, repo_type="model")
                    shutil.copyfile(cached_ck, os.path.join(local_ckpt, os.path.basename(hf_path)))
        except Exception as e:
            log(f"⚠️ HF checkpoint pull check skipped: {e}")

    resume_path = args.resume or (find_latest_ckpt("unet_ft", [local_ckpt]) if is_main else None)
    if is_ddp:
        rl = [resume_path] if is_main else [None]
        dist.broadcast_object_list(rl, src=0)
        resume_path = rl[0]
        dist.barrier()

    if resume_path:
        trainer.load(resume_path)
        batch_sampler.set_epoch(trainer.epoch)
    else:
        log("No existing fine-tune checkpoint — initializing cleanly from pretrained EMA weights!")
        trainer.init_from_pretrained(args.init_from)

    # Lazy TAEF1 VAE loader for sampling
    vae_cache = {"vae": None}
    def get_vae():
        if vae_cache["vae"] is None:
            vae = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.float16).to(device).eval()
            vae.requires_grad_(False)
            vae_cache["vae"] = vae
        return vae_cache["vae"]

    # ── STEP-0 BASELINE VALIDATION (shows exact pre-finetune per-bucket losses!) ──
    if trainer.global_step == 0:
        log("\nRunning Step-0 baseline validation across all 5 buckets...")
        res0 = trainer.validate_5buckets(val_batches, val_ds)
        if is_main and res0 is not None:
            b_str = "  ".join(f"b{b}={v:.4f}" for b, v in res0["val_buckets"].items())
            t_str = "  ".join(f"t{t:.1f}={v:.3f}" for t, v in res0["val_loss_t"].items())
            msg = f"📊 BASELINE val @ step 0: macro={res0['val_loss']:.4f} | {b_str}"
            if logger:
                logger.log(msg)
                logger.log(f"     per-t: {t_str}")
                m0 = {"val_loss": res0["val_loss"], **{f"val_b{b}": v for b, v in res0["val_buckets"].items()}}
                logger.log_metrics(0, m0)
        if is_ddp:
            dist.barrier()

    # ── TRAINING LOOP ──
    log("\n" + "═" * 76)
    log("STARTING 5-BUCKET AESTHETIC FINE-TUNING")
    log("═" * 76)
    t0 = time.time()
    keep_all_local = (cfg.max_cached_shards >= len(train_shards))

    try:
        for epoch in range(trainer.epoch, 1_000_000):
            trainer.epoch = epoch
            skip_until = trainer.batch_in_epoch
            batch_sampler.set_epoch(epoch, skip_idx=skip_until)

            visits = build_shard_visits(batch_sampler.step_shard_idx, train_shards, skip_until)
            visit_end_by_step = {last_st: si for (si, _first_st, last_st) in visits}
            step_ref = [skip_until]

            prefetcher = None
            if is_main:
                prefetcher = VisitBasedShardPrefetcher(
                    repo_id=cfg.dataset_repo,
                    visits=visits,
                    shards=train_shards,
                    local_dir=cfg.streaming_dir,
                    step_ref=step_ref,
                    max_keep=max(9, cfg.max_cached_shards),
                    lead_steps=600,
                )
                prefetcher.start()

            train_loader = torch.utils.data.DataLoader(
                train_ds,
                batch_sampler=batch_sampler,
                num_workers=4,
                pin_memory=True,
                collate_fn=custom_collate,
                prefetch_factor=2,
            )

            pbar = tqdm(total=len(batch_sampler.batches), initial=skip_until,
                        desc=f"r{rank} ep{epoch+1}", dynamic_ncols=True, mininterval=1.0) if is_main else None

            pending_evict: list[tuple[int, int]] = []

            for (latents, _, ids_list) in train_loader:
                cur_b_idx = trainer.batch_in_epoch
                step_ref[0] = cur_b_idx
                cur_si = batch_sampler.step_shard_idx[cur_b_idx]

                # Schedule shard eviction cleanly after THIS visit finishes + an NCCL sync step!
                if is_main and (not keep_all_local) and (cur_b_idx in visit_end_by_step):
                    fin_si = visit_end_by_step[cur_b_idx]
                    pending_evict.append((fin_si, cur_b_idx + cfg.accumulation_steps + 2))

                if is_main and pending_evict:
                    still = []
                    for old_si, due in pending_evict:
                        if cur_b_idx >= due:
                            train_ds.evict(old_si, delete_file=True)
                        else:
                            still.append((old_si, due))
                    pending_evict = still

                latents = latents.to(device, non_blocking=True)
                tag_ids = collate_tag_ids(ids_list, fixed_buckets=args.compile)

                m = trainer.train_step(latents, tag_ids)
                trainer.batch_in_epoch += 1

                if pbar is not None:
                    pbar.update(1)
                    b_cur = train_shards[cur_si].bucket
                    pbar.set_postfix(
                        b=b_cur,
                        loss=f"{m['loss']:.4f}",
                        gn=f"{m['gnorm']:.3f}" if "gnorm" in m else "---",
                        lr=f"{m['lr']:.1e}",
                    )

                step = trainer.global_step
                saved_this_step = False

                if step > 0 and step % cfg.eval_every == 0:
                    res = trainer.validate_5buckets(val_batches, val_ds)
                    if is_main and logger is not None and res is not None:
                        b_str = "  ".join(f"b{b}={v:.4f}" for b, v in res["val_buckets"].items())
                        t_str = "  ".join(f"t{t:.1f}={v:.3f}" for t, v in res["val_loss_t"].items())
                        logger.log(f"📊 val[ema] @ step {step} (opt {step//cfg.accumulation_steps}): "
                                   f"macro={res['val_loss']:.4f} | {b_str}")
                        logger.log(f"     per-t: {t_str}")

                        metrics = {
                            "loss": m["loss"], "lr": m["lr"], "val_loss": res["val_loss"],
                            **{f"val_b{b}": v for b, v in res["val_buckets"].items()},
                            **{f"val_t{t:.1f}": v for t, v in res["val_loss_t"].items()},
                        }
                        logger.log_metrics(step, metrics)

                        if res["val_loss"] < trainer.best_val_loss:
                            trainer.best_val_loss = res["val_loss"]
                            logger.log(f"  ↳ new best macro val {res['val_loss']:.4f}")
                            trainer.save(f"{step:07d}", is_best=True)
                            manage_checkpoints("unet_ft", [local_ckpt], cfg.max_checkpoints)
                            saved_this_step = True

                if is_main and logger is not None:
                    if step % cfg.log_every == 0:
                        logger.log_metrics(step, m)

                    if step > 0 and step % cfg.sample_every == 0:
                        logger.log(f"🎨 sampling all 5 buckets @ step {step}...")
                        try:
                            trainer.sample_all_buckets(get_vae(), stats, step)
                        except Exception as e:
                            logger.log(f"⚠️ sampling failed: {e}")

                    if step > 0 and step % cfg.save_every == 0 and not saved_this_step:
                        trainer.save(f"{step:07d}")
                        manage_checkpoints("unet_ft", [local_ckpt], cfg.max_checkpoints)

                if is_ddp and step > 0 and (
                    step % cfg.eval_every == 0 or step % cfg.sample_every == 0 or step % cfg.save_every == 0
                ):
                    dist.barrier()

                if step >= cfg.max_steps:
                    if is_main and logger:
                        logger.log("Reached max_steps!")
                    break

            if pbar is not None:
                pbar.close()
            trainer.batch_in_epoch = 0

            if is_ddp:
                dist.barrier()
            if is_main and not keep_all_local:
                for old_si, _ in pending_evict:
                    train_ds.evict(old_si, delete_file=True)

            if prefetcher is not None:
                prefetcher.stop_event.set()
                prefetcher.join()

            if trainer.global_step >= cfg.max_steps:
                break

            if is_main:
                print(f"✓ Epoch {epoch+1} done — elapsed {time.strftime('%H:%M:%S', time.gmtime(time.time()-t0))}",
                      flush=True)

    except KeyboardInterrupt:
        if is_main and logger:
            logger.log("KeyboardInterrupt — saving checkpoint")
        if is_main:
            trainer.save(f"{trainer.global_step:07d}")

    if is_main:
        tag = f"{trainer.global_step:07d}"
        step_p = os.path.join(local_ckpt, f"unet_ft_step_{tag}.pt")
        if not os.path.exists(step_p):
            trainer.save(tag)
        final_p = os.path.join(local_ckpt, "unet_ft_final.pt")
        if os.path.exists(step_p):
            shutil.copyfile(step_p, final_p)
            if hf_sync:
                hf_sync.submit(final_p, trainer._hf_path("checkpoints/unet_ft_final.pt"))
        if hf_sync:
            trainer._push_logs()
            hf_sync.wait()
        print("✓ Fine-tuning complete!", flush=True)

    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
