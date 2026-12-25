"""
train.py
====================
Conditional (text-to-image) flow-matching diffusion on FLUX VAE latents.

Fixes applied:
  - --grad_ckpt flag correctly enables checkpointing (was dead code before)
  - RNG state saved/restored around sampling (no training noise corruption)
  - CLIP attention mask threaded through cross-attention (proper padding handling)
  - autocast applied during sampling (2× faster)
  - logs/metrics auto-pushed to HF alongside checkpoints
  - dynamic EMA convergence threshold
  - minor cleanups (in-place edits, prefetch flag)

Run:
    torchrun --standalone --nproc_per_node=2 train.py \
        --latent_dir /kaggle/input/datasets/dheerentejani/latents \
        --tags_file /kaggle/working/tags.jsonl \
        --batch_size 32
"""
from __future__ import annotations

import os, sys, time, math, json, struct, glob, shutil, random, csv, mmap
import argparse, threading, queue
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from collections import Counter
import array, gc
from datetime import datetime, timedelta

import numpy as np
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
from transformers import CLIPTextModel, CLIPTokenizer
import requests
from contextlib import nullcontext


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8
ENTRY_FMT           = '<Q I H H B 3x I'
ENTRY_SIZE          = struct.calcsize(ENTRY_FMT)
BUCKET_DIMS = {0:(384,704), 1:(448,576), 2:(512,512), 3:(576,448), 4:(704,384)}

DEFAULT_LOCAL_ROOT = "/kaggle/working/train_output"
DEFAULT_HF_REPO    = "dheeren-tejani/unet-conditional"
DATASET_HF_REPO    = "dheeren-tejani/dit_latents"
DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"


def collate_tag_ids(ids_list, pad_id=0):
    """ids_list: list of 1-D long tensors of varying length → (B, Nmax)."""
    maxn = max(int(t.numel()) for t in ids_list)
    maxn = ((maxn + 7) // 8) * 8     # <--- ADD THIS: Guarantees Cutlass alignment
    B = len(ids_list)
    out = torch.full((B, maxn), pad_id, dtype=torch.long)
    for i, t in enumerate(ids_list):
        out[i, :t.numel()] = t
    return out

def custom_collate(batch):
    # batch is a list of tuples: (latent, caption, tag_ids) OR (latent, caption)
    latents = torch.stack([item[0] for item in batch])
    caps = [item[1] for item in batch]
    ids = [item[2] for item in batch] if len(batch[0]) > 2 else None
    return latents, caps, ids


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
class Config:
    latent_dir    = "/kaggle/input/datasets/dheerentejani/latents"
    streaming_dir = "/tmp/streaming_cache"
    tags_file     = "/kaggle/working/tags.jsonl"
    local_root    = DEFAULT_LOCAL_ROOT
    hf_repo_id    = DEFAULT_HF_REPO
    clip_model    = DEFAULT_CLIP_MODEL

    # UNet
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

    # Tag encoder
    use_tag_encoder     = True
    tag_vocab_path      = "/kaggle/working/tag_vocab.json"
    tag_init_path       = "/kaggle/working/tag_init.pt"
    tag_max_len         = 96            # cap (from your percentile analysis)
    tag_dim             = 768            # must equal context_dim
    tag_tf_layers       = 2
    tag_tf_heads        = 8
    tag_dropout_per_tag = 0.05           # per-tag dropout, train only

    # Diffusion
    num_train_timesteps = 1000
    use_logit_normal_t  = True
    logit_normal_mean   = 0.0
    logit_normal_std    = 1.0
    time_shift          = 2.0

    # CFG
    cfg_dropout        = 0.15
    cfg_scale_infer    = 5.0

    # Optimization
    batch_size         = 16
    max_steps          = 1_000_000
    learning_rate      = 1e-4
    weight_decay       = 0.01
    warmup_steps       = 10_000
    min_lr_ratio       = 0.10
    gradient_clip      = 0.5
    use_amp            = True
    accumulation_steps = 2
    use_8bit_adam      = True
    betas              = (0.9, 0.99)

    # Validation
    val_ratio       = 0.003      # fraction of data held out
    eval_every      = 5000       # steps between validation runs
    val_seed        = 12345      # fixed seed → deterministic noise/t
    val_t_bins      = 5          # 5 evenly spaced t bins across [0, 1]

    # Logging / checkpointing
    save_every         = 5000
    sample_every       = 5000
    log_every          = 100
    max_checkpoints    = 2
    num_sample_images  = 25
    num_inference_steps = 50

    # EMA
    use_ema          = True
    ema_decay        = 0.9995
    ema_update_every = 4         # apply EMA every N optimizer steps

    # Sample prompts
    sample_prompts = [
     "1girl, solo, looking at viewer, smile, blush, long hair, black hair, blue eyes, breasts, shirt, jewelry, upper body, simple background, white background",
     "1girl, solo, looking at viewer, closed mouth, very long hair, blonde hair, green eyes, hair ornament, ribbon, dress, gloves, sitting, simple background",
     "1girl, red eyes, black hair, gothic lolita, night, moon, dark",
     "2girls, beach, swimsuit, summer, blue sky, sunset",
     "1girl, solo, looking at viewer, smile, long hair, white hair, purple eyes, dress, ribbon, outdoors, sky, cloud, day, upper body",
     "1boy, solo, male focus, looking at viewer, smile, short hair, brown hair, brown eyes, shirt, upper body, simple background, white background",
     "1boy, solo, male focus, looking at viewer, short hair, black hair, brown eyes, jacket, pants, shoes, full body, standing, simple background",
     "1boy, solo, male focus, looking at viewer, open mouth, short hair, black hair, yellow eyes, jacket, long sleeves, hat, full body, simple background",
     "2boys, multiple boys, male focus, looking at viewer, smile, closed mouth, short hair, black hair, brown hair, blue eyes, green eyes, shirt, jacket, upper body, simple background",
     "1girl, solo, looking at viewer, smile, blush, short hair, pink hair, blue eyes, hair between eyes, sidelocks, hair ornament, hairclip, hair ribbon, school uniform, serafuku, white shirt, short sleeves, sailor collar, blue sailor collar, neckerchief, red neckerchief, pleated skirt, blue skirt, black thighhighs, zettai ryouiki, loafers, school bag, shoulder bag, holding, hand up, waving, cherry blossoms, petals, falling petals, tree, branch, wind, outdoors, blue sky, cloud, day, sunlight, lens flare, blurry background, depth of field, cowboy shot",
     "1girl, solo, looking at viewer, closed mouth, head tilt, long hair, grey hair, red eyes, hair between eyes, hair over shoulder, maid, maid headdress, hair ribbon, neck ribbon, black dress, frilled dress, long sleeves, puffy sleeves, apron, white apron, waist apron, frills, lace trim, white thighhighs, mary janes, black footwear, standing, holding tray, tray, teacup, cup, own hands together, indoors, window, curtains, wooden floor, table, chair, bookshelf, candle, light rays, sunlight, depth of field, from side",
     "1girl, solo, looking at viewer, open mouth, :d, blush, ponytail, orange hair, green eyes, fox ears, fox tail, animal ear fluff, fangs, sidelocks, hair flower, hair ornament, ribbon, japanese clothes, kimono, floral print, print kimono, red kimono, obi, sash, wide sleeves, tabi, geta, holding, hand fan, holding food, candy apple, lantern, paper lantern, torii, stairs, tree, festival, night, night sky, fireworks, glowing, light particles, blurry background, depth of field, from side",
     "1girl, solo, looking back, smile, open mouth, very long hair, twintails, aqua hair, aqua eyes, hair ornament, headphones, headset, detached sleeves, sleeves past wrists, necktie, grey shirt, sleeveless shirt, collared shirt, black skirt, miniskirt, pleated skirt, thigh boots, black thighhighs, zettai ryouiki, thigh strap, microphone, holding microphone, music, musical note, eighth note, stage, crowd, confetti, from behind, standing, arm up, outstretched arm, floating hair, glowing, sparkle, light particles, backlighting, lens flare, night, depth of field",
     "1girl, solo, looking at viewer, serious, determined, long hair, black hair, ponytail, hair between eyes, sidelocks, brown eyes, scar on face, armor, breastplate, shoulder armor, pauldrons, vambraces, gauntlets, armored boots, cape, red cape, fur trim, belt, holding sword, sword, sheathed, shield, fighting stance, ruins, stairs, rock, grass, mountain, wind, floating hair, dutch angle, from below, full body, outdoors, sunlight, light rays, cloudy sky, sunset, depth of field",
     "1girl, solo, looking at viewer, smile, blush, wavy hair, blonde hair, blue eyes, hair between eyes, sidelocks, floating hair, sun hat, straw hat, hat ribbon, hat flower, white ribbon, white dress, sundress, sleeveless dress, lace trim, bare shoulders, bare arms, collarbone, hand on headwear, holding flower, flower, field, flower field, yellow flower, white flower, sunflower, grass, petals, falling petals, tree, horizon, wind, wind lift, outdoors, sky, blue sky, cloud, day, sunlight, backlighting, lens flare, depth of field, upper body",
     "1girl, solo, looking at viewer, parted lips, head tilt, short hair, blue hair, yellow eyes, hair between eyes, ahoge, glasses, black-framed eyewear, hoodie, drawstring, hood down, oversized clothes, sleeves past wrists, shorts, bare legs, socks, no shoes, sitting, on bed, knees up, bed sheet, blanket, pillow, stuffed toy, teddy bear, lamp, desk, book, mug, bookshelf, clock, indoors, curtains, window, night, night sky, moon, blurry background, blurry foreground",
     "1girl, solo, closed eyes, smile, open mouth, long hair, brown hair, single braid, hair ribbon, witch hat, hat ribbon, black dress, long sleeves, puffy sleeves, cape, capelet, brooch, belt, pouch, knee boots, boots, striped thighhighs, broom, broom riding, holding broom, flying, outstretched arm, wind, floating hair, magic, magic circle, glowing, light particles, sparkle, night, night sky, full moon, starry sky, cloud, cityscape, bird, from below, depth of field",
     "2girls, multiple girls, looking at viewer, smile, blush, one eye closed, v, short hair, long hair, blonde hair, black hair, blue eyes, brown eyes, ponytail, sidelocks, hair ribbon, hug, school uniform, white shirt, collared shirt, sweater vest, bowtie, red bowtie, plaid skirt, pleated skirt, kneehighs, loafers, school bag, classroom, school desk, chalkboard, window, curtains, chair, wooden floor, indoors, day, sunlight, light rays, blurry background, depth of field, cowboy shot",
     "3girls, multiple girls, smile, open mouth, blush, sitting, wading, partially submerged, long hair, short hair, twintails, braid, ponytail, brown hair, pink hair, purple hair, blue eyes, green eyes, yellow eyes, bikini, swimsuit, white bikini, blue bikini, red bikini, frilled bikini, side-tie bikini bottom, navel, hair flower, bracelet, sunglasses, eyewear on head, swim ring, beachball, beach, ocean, sand, palm tree, horizon, beach umbrella, water, splashing, wet, sunlight, lens flare, blue sky, cloud, day, outdoors",
     "1boy, solo, male focus, looking at viewer, serious, short hair, grey hair, purple eyes, hair between eyes, sidelocks, military uniform, military hat, peaked cap, high collar, double-breasted, buttons, epaulettes, aiguillette, white gloves, gloves, cape, black cape, belt, black pants, boots, sword, sheath, hand on own hip, standing, cowboy shot, from below, castle, indoors, pillar, flag, curtains, window, candle, dark background, depth of field",
     "1boy, solo, male focus, looking at viewer, smile, grin, messy hair, blonde hair, blue eyes, hair between eyes, hoodie, drawstring, hood down, white shirt, jeans, belt, sneakers, white footwear, backpack, headphones, headphones around neck, hand in pocket, hands in pockets, walking, wind, city, street, road, building, power lines, lamppost, sky, cloud, sunset, orange sky, outdoors, backlighting, lens flare, shadow, depth of field, full body",
     "2boys, multiple boys, male focus, looking at another, smile, short hair, black hair, red hair, red eyes, green eyes, hair between eyes, jacket, coat, black coat, fur trim, scarf, plaid scarf, red scarf, gloves, mittens, earmuffs, beanie, hands in pockets, winter clothes, pants, boots, height difference, snow, snowing, snowflakes, bare tree, lamppost, street, breath, outdoors, night, cloudy sky, light particles, blurry background, depth of field, upper body",
     "1girl, 1boy, hetero, couple, looking at another, holding hands, smile, blush, long hair, black hair, short hair, brown hair, brown eyes, blue eyes, hair ribbon, school uniform, blazer, white shirt, necktie, pleated skirt, plaid skirt, pants, scarf, plaid scarf, school bag, height difference, profile, from side, autumn, autumn leaves, falling leaves, maple leaf, tree, park, bench, path, sunset, orange sky, sunlight, backlighting, wind, floating hair, outdoors, depth of field, blurry foreground",
     "no humans, scenery, city, cityscape, skyscraper, building, street, road, crosswalk, lamppost, utility pole, power lines, sign, vending machine, car, motor vehicle, umbrella, puddle, rain, wet, reflection, neon lights, glowing, night, night sky, cloudy sky, cloud, starry sky, moon, light rays, lens flare, steam, smoke, fence, science fiction, tower, bridge, railing, from above, wide shot, depth of field, traditional media",
     "no humans, animal, cat, black cat, sitting, looking at viewer, closed mouth, yellow eyes, slit pupils, whiskers, tail, collar, bell, neck bell, ribbon, window, curtains, indoors, windowsill, cushion, blanket, pillow, plant, potted plant, leaf, book, cup, sunlight, light rays, shadow, blurry background, blurry foreground, depth of field, paw pose, animal focus, couch, table, vase, flower, lamp, toy, close-up",
    ]

    # System
    seed = 67
    buckets = (0, 1, 2, 3, 4)


# ═══════════════════════════════════════════════════════════════════════════
# DDP SETUP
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
        dist.barrier(); dist.destroy_process_group()


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def set_seed(seed, rank=0):
    s = seed + rank
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark     = True


class Logger:
    def __init__(self, log_dir, name):
        self.log_dir = Path(log_dir); self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file    = self.log_dir / f"{name}_{ts}.log"
        self.metric_file = self.log_dir / f"{name}_{ts}.jsonl"

    def log(self, msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        try:
            from tqdm import tqdm as _tqdm
            _tqdm.write(line)
        except Exception:
            print(line, flush=True)
        with open(self.log_file, "a") as f: f.write(line + "\n")

    def log_metrics(self, step, metrics):
        rec = {"step": int(step), "ts": time.time(),
               **{k: float(v) for k, v in metrics.items()}}
        with open(self.metric_file, "a") as f: f.write(json.dumps(rec) + "\n")


class EMA:
    def __init__(self, model, decay=0.9995):
        self.decay  = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def update_n(self, model, n, opt_step=None):
        """Fused n-step EMA update with optional warmup."""
        decay = self.decay
        if opt_step is not None:
            decay = min(self.decay, (1.0 + opt_step) / (10.0 + opt_step))
        d = decay ** n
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
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr_ratio=0.0):
        self.optimizer  = optimizer
        self.warmup     = max(1, warmup_steps)
        self.total      = max(self.warmup + 1, total_steps)
        self.min_ratio  = min_lr_ratio
        self.base_lrs   = [g['lr'] for g in optimizer.param_groups]
        self.step_count = 0
        self._set_lr(0)

    def _set_lr(self, step):
        if step < self.warmup:
            ratio = step / self.warmup
        else:
            p = (step - self.warmup) / (self.total - self.warmup)
            p = min(1.0, max(0.0, p))
            ratio = self.min_ratio + (1 - self.min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g['lr'] = base * ratio

    def step(self):
        self.step_count += 1
        self._set_lr(self.step_count)

    def state_dict(self):
        return {'step_count': self.step_count, 'base_lrs': self.base_lrs,
                'warmup': self.warmup, 'total': self.total, 'min_ratio': self.min_ratio}

    def load_state_dict(self, sd):
        self.step_count = sd['step_count']
        self.base_lrs   = sd['base_lrs']
        self.warmup     = sd['warmup']
        self.total      = sd['total']
        self.min_ratio  = sd['min_ratio']
        self._set_lr(self.step_count)


class HFSync:
    def __init__(self, repo_id, repo_type="model", max_queue=8):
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
        while not self.stop.is_set():
            try: local_path, path_in_repo = self.q.get(timeout=1.0)
            except queue.Empty: continue
            try:
                if not os.path.exists(local_path):
                    print(f"  ⚠️ skip (local gone): {os.path.basename(local_path)}"); continue
                self.api.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo,
                                      repo_id=self.repo_id, repo_type=self.repo_type,
                                      commit_message=f"sync {os.path.basename(local_path)}")
                self._uploaded += 1
                print(f"  ☁️  HF synced: {path_in_repo}")
            except Exception as e:
                self.errors.append((local_path, str(e)))
                print(f"  ⚠️ HF sync failed: {e}")
            finally: self.q.task_done()

    def submit(self, local_path, path_in_repo):
        try: self.q.put_nowait((local_path, path_in_repo))
        except queue.Full: print(f"  ⚠️ HF queue full: {os.path.basename(local_path)}")

    def wait(self):
        self.q.join(); self.stop.set()
        if self.errors: print(f"⚠️ {len(self.errors)} HF failures")
        print(f"  ☁️  Uploaded {self._uploaded} file(s)")


def _ckpt_looks_valid(path):
    try:
        size = os.path.getsize(path)
        if size < 50_000_000: return False
        with open(path, "rb") as f:
            if f.read(2) != b"PK": return False
            f.seek(max(0, size - 2048))
            return b"PK\x05\x06" in f.read()
    except Exception: return False


def find_latest_ckpt(prefix, dirs, verbose=True):
    cands = []
    for prio, d in enumerate(dirs):
        for p in glob.glob(os.path.join(d, f"{prefix}_step_*.pt")):
            try: step = int(p.split("_step_")[-1].split(".")[0])
            except ValueError: continue
            if not _ckpt_looks_valid(p):
                if verbose: print(f"⚠️ skip corrupt: {os.path.basename(p)}")
                continue
            cands.append((step, p, prio))
    if not cands: return None
    cands.sort(key=lambda x: (-x[0], x[2]))
    return cands[0][1]


def manage_checkpoints(prefix, dirs, max_keep):
    all_ck = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, f"{prefix}_step_*.pt")):
            try: all_ck.append((int(p.split("_step_")[-1].split(".")[0]), p))
            except ValueError: pass
    all_ck.sort()
    for _, path in all_ck[:-max_keep]:
        try: os.remove(path); print(f"🗑  removed {os.path.basename(path)}")
        except OSError: pass


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════
class ShardInfo:
    __slots__ = ("bucket","bin_path","mmap_path","num_entries","lh","lw","name")
    def __init__(self, bucket, bin_path, mmap_path, num_entries, lh, lw, name):
        self.bucket, self.bin_path, self.mmap_path = bucket, bin_path, mmap_path
        self.num_entries, self.lh, self.lw = num_entries, lh, lw
        self.name = name


def scan_latent_shards(latent_dir, buckets, hf_repo_id="dheeren-tejani/dit_latents"):
    infos = []
    api = HfApi()
    
    print(f"  [HF] Scanning remote shards in {hf_repo_id}...")
    # List all files in the root of the remote dataset repository
    remote_files = api.list_repo_files(repo_id=hf_repo_id, repo_type="dataset")
    
    for b in buckets:
        W, H = BUCKET_DIMS[b]
        lw, lh = W // SPATIAL_COMPRESSION, H // SPATIAL_COMPRESSION
        
        # Filter for remote .mmap files matching this bucket
        prefix = f"latent_bucket_{b}_shard_"
        mmaps = [f for f in remote_files if f.startswith(prefix) and f.endswith(".mmap")]
        
        def sidx(p):
            try: return int(p.split("_shard_")[-1].split(".")[0])
            except ValueError: return -1
            
        mmaps.sort(key=sidx)
        
        for mp in mmaps:
            bp = mp[:-5] + ".bin"
            # Verify the corresponding .bin file also exists on the remote
            if bp not in remote_files: continue
            
            # Since we haven't downloaded it, we can't read the exact number of entries yet.
            # We will default to a placeholder (e.g., 50000) and the dataset will handle it.
            # *However*, your code needs exact entries to build the cumsum offsets.
            # The best way to handle this without downloading 300GB of metadata is to 
            # download JUST the .mmap files first (they are only ~1.2MB each).
            infos.append((b, bp, mp, lh, lw))
            
    return infos


def initialize_remote_shards(remote_infos, streaming_dir, hf_repo_id="dheeren-tejani/dit_latents"):
    final_shards = []
    print(f"  [HF] Downloading {len(remote_infos)} .mmap index files for accurate sizing...")
    os.makedirs(streaming_dir, exist_ok=True)
    
    for (b, bp, mp, lh, lw) in remote_infos:
        local_mmap = os.path.join(streaming_dir, mp)
        if not os.path.exists(local_mmap):
            hf_hub_download(
                repo_id=hf_repo_id, 
                repo_type="dataset",
                filename=mp, 
                local_dir=streaming_dir  # <--- Use streaming_dir
            )
        
        # Now we can read the exact number of entries locally
        n = os.path.getsize(local_mmap) // ENTRY_SIZE
        if n == 0: continue
        
        name = mp[:-5] 
        if name.startswith("latent_"):
            name = name[len("latent_"):] 
            
        final_shards.append(ShardInfo(
            bucket=b, 
            bin_path=os.path.join(streaming_dir, bp), # <--- Point to streaming_dir
            mmap_path=local_mmap, 
            num_entries=n, 
            lh=lh, lw=lw, 
            name=name
        ))
    return final_shards


def load_tags(tags_file):
    print(f"Loading tags from {tags_file}...")
    tags = {}
    with open(tags_file) as f:
        for line in f:
            try:
                r = json.loads(line)
                tags[(r["shard"], r["idx"])] = r["caption"]
            except Exception: continue
    print(f"  Loaded {len(tags):,} captions")
    return tags

def _hf_auth_headers():
    tok = get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def download_remote_mmaps(remote_infos, streaming_dir, hf_repo_id=DATASET_HF_REPO):
    """Run on Rank 0 ONLY."""
    print(f"  [HF] Downloading {len(remote_infos)} .mmap index files...")
    os.makedirs(streaming_dir, exist_ok=True)
    # Clean any stale partial downloads left over from a prior crash
    for tmp in glob.glob(os.path.join(streaming_dir, "*.tmp")):
        try:
            os.remove(tmp)
        except OSError:
            pass

    for (b, bp, mp, lh, lw) in remote_infos:
        local_mmap = os.path.join(streaming_dir, mp)
        if not os.path.exists(local_mmap):
            hf_hub_download(
                repo_id=hf_repo_id,
                repo_type="dataset",
                filename=mp,
                local_dir=streaming_dir,
            )


def build_shards_from_local_mmaps(remote_infos, streaming_dir):
    """Run on ALL ranks after dist.barrier()."""
    final_shards = []
    for (b, bp, mp, lh, lw) in remote_infos:
        local_mmap = os.path.join(streaming_dir, mp)
        n = os.path.getsize(local_mmap) // ENTRY_SIZE
        if n == 0:
            continue
        name = mp[:-5]
        if name.startswith("latent_"):
            name = name[len("latent_"):]
        final_shards.append(ShardInfo(
            bucket=b,
            bin_path=os.path.join(streaming_dir, bp),
            mmap_path=local_mmap,
            num_entries=n,
            lh=lh, lw=lw,
            name=name,
        ))
    return final_shards


class HubShardPrefetcher(threading.Thread):
    def __init__(self, repo_id, expected_shard_names, local_dir,
                 val_shard_name, max_keep=2, start_idx=0):
        super().__init__(daemon=True)
        self.repo_id = repo_id
        self.expected_shard_names = expected_shard_names
        self.local_dir = local_dir
        self.val_bin_name = f"latent_{val_shard_name}.bin"
        self.max_keep = max_keep
        self.current_idx = start_idx
        self.stop_event = threading.Event()
        os.makedirs(local_dir, exist_ok=True)

    def _download_file_direct(self, filename, local_path):
        url = hf_hub_url(repo_id=self.repo_id, filename=filename, repo_type="dataset")
        headers = _hf_auth_headers()
        retry_wait = 2.0

        while not os.path.exists(local_path) and not self.stop_event.is_set():
            temp_path = local_path + ".tmp"
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    with open(temp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if self.stop_event.is_set():
                                break
                            if chunk:
                                f.write(chunk)
                if not self.stop_event.is_set():
                    os.replace(temp_path, local_path)
                    print(f"  [Prefetch] Downloaded {filename} directly.", flush=True)
                    return
            except Exception as e:
                print(f"  ⚠️ Direct download failed for {filename}: {e}. Retrying in {retry_wait}s...", flush=True)
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                time.sleep(retry_wait)
                retry_wait = min(retry_wait * 2, 120.0)

    def run(self):
        while self.current_idx < len(self.expected_shard_names) and not self.stop_event.is_set():
            shard_name = self.expected_shard_names[self.current_idx]
            filename = f"latent_{shard_name}.bin"
            local_path = os.path.join(self.local_dir, filename)

            if os.path.exists(local_path):
                self.current_idx += 1
                continue

            active_shards = len([
                f for f in glob.glob(os.path.join(self.local_dir, "*.bin"))
                if os.path.basename(f) != self.val_bin_name
            ])
            if active_shards >= self.max_keep:
                time.sleep(1.0)
                continue

            self._download_file_direct(filename, local_path)
            self.current_idx += 1


class LatentCaptionDataset(Dataset):
    def __init__(self, shards, mean, std, tags, local_dir,
                 vocab=None, max_tags=128, drop_common_first=True):
        self.shards = shards
        self.mean = mean.float()
        self.std  = std.float().clamp(min=1e-4)
        self.C    = self.mean.shape[0]
        self.tags = tags
        self.local_dir = local_dir
        self.vocab = vocab
        self.max_tags = max_tags
        self.drop_common_first = drop_common_first
        
        sizes = [s.num_entries for s in shards]
        self.cum = np.cumsum([0] + sizes)
        self.total = int(self.cum[-1])

        self._handles = {}  # {si: (f_mm, mm, f_bin, bm)}
        self.tag_ids = None

        if vocab is not None:
            print(f"Precomputing tag ids for {self.total:,} samples...")
            all_ids = array.array("i")
            offsets = array.array("q", [0])

            for si, s in enumerate(shards):
                for li in range(s.num_entries):
                    cap = tags.get((s.name, li), "anime")
                    ids = self._caption_to_id_list(cap)
                    all_ids.extend(ids)
                    offsets.append(len(all_ids))

            self.flat_tag_ids = torch.from_numpy(np.frombuffer(all_ids, dtype=np.int32).copy())
            self.tag_offsets  = torch.from_numpy(np.frombuffer(offsets, dtype=np.int64).copy())
            del all_ids, offsets

            self.tags = None
            self.tag_ids = None
            print(f"  ✓ done (packed tags into {self.flat_tag_ids.nbytes / 1e6:.1f} MB)")

    def __len__(self): return self.total

    def _caption_to_id_list(self, caption):
        raw = [t.strip().lower().replace(" ", "_") for t in caption.split(",") if t.strip()]
        seen = set(); uniq = []
        for t in raw:
            if t and t not in seen:
                seen.add(t); uniq.append(t)
        ids = [self.vocab[t] for t in uniq if t in self.vocab]
        if not ids:
            return [1]
        if len(ids) > self.max_tags:
            if self.drop_common_first:
                ids.sort(reverse=True)
            ids = ids[:self.max_tags]
        return ids

    def _caption_to_ids(self, caption):
        return torch.tensor(self._caption_to_id_list(caption), dtype=torch.long)

    def _ensure_open(self, si):
        if si not in self._handles:
            # Immediately close ALL previous non-val shard handles so OS reclaims evicted .bin space
            for old_si in list(self._handles.keys()):
                if old_si != 0:
                    f_mm, mm, f_bin, bm = self._handles.pop(old_si)
                    mm.close(); f_mm.close()
                    bm.close(); f_bin.close()

            shard = self.shards[si]
            mmap_path = os.path.join(self.local_dir, f"latent_{shard.name}.mmap")
            bin_path  = os.path.join(self.local_dir, f"latent_{shard.name}.bin")

            while not (os.path.exists(mmap_path) and os.path.exists(bin_path)):
                time.sleep(0.1)

            f_mm = open(mmap_path, "rb")
            mm = mmap.mmap(f_mm.fileno(), 0, access=mmap.ACCESS_READ)
            f_bin = open(bin_path, "rb")
            bm = mmap.mmap(f_bin.fileno(), 0, access=mmap.ACCESS_READ)
            self._handles[si] = (f_mm, mm, f_bin, bm)

    def evict(self, si):
        """Close local mmaps if present, and FORCE delete the .bin file for a finished shard."""
        if si == 0: 
            return
        
        shard = self.shards[si]
        
        # 1. Close handles if we happen to have them (e.g., if num_workers=0)
        if si in self._handles:
            f_mm, mm, f_bin, bm = self._handles.pop(si)
            mm.close(); f_mm.close()
            bm.close(); f_bin.close()
            
        # 2. FORCE delete the massive .bin file from the disk regardless of local handles!
        # Because workers run in separate processes, the main thread's _handles is empty.
        # os.remove unlinks the file (so the prefetcher advances), but the workers' mmaps 
        # safely keep the inode alive until they are done.
        target = os.path.join(self.local_dir, f"latent_{shard.name}.bin")
        try:
            if os.path.exists(target):
                os.remove(target)
        except OSError as e:
            print(f"  ⚠️ evict failed for {target}: {e}")

    def _load_latent(self, si, li):
        self._ensure_open(si)
        f_mm, mm, f_bin, bm = self._handles[si]
        
        off = li * ENTRY_SIZE
        entry = mm[off:off + ENTRY_SIZE]
        if len(entry) != ENTRY_SIZE: raise IOError("short mmap")
        offset, length, w, h, _, _ = struct.unpack(ENTRY_FMT, entry)
        
        payload = bm[offset:offset + length]
        if len(payload) != length: raise IOError("short payload")
        
        arr = np.frombuffer(payload, dtype=np.uint16).copy()
        z = torch.from_numpy(arr).view(torch.bfloat16).float()
        shard = self.shards[si]
        return z.view(self.C, shard.lh, shard.lw)

    def __getitem__(self, gidx):
        si = int(np.searchsorted(self.cum, gidx, side="right") - 1)
        base = int(self.cum[si])
        li = int(gidx - base)
        shard = self.shards[si]
        
        for attempt in range(3):
            try:
                z = self._load_latent(si, li)
                z = (z - self.mean[:, None, None]) / self.std[:, None, None]
                
                # Fetch tags using the CURRENT li and current gidx
                current_gidx = base + li
                cap = self.tags.get((shard.name, li), "anime") if self.tags is not None else ""
                if self.vocab is not None:
                    start = int(self.tag_offsets[current_gidx])
                    end = int(self.tag_offsets[current_gidx + 1])
                    tag_tensor = self.flat_tag_ids[start:end].long()
                    return z, cap, tag_tensor
                return z, cap
            except Exception as e:
                print(f"  ⚠️ load fail [{shard.name}/{li}]: {e}")
                li = (li + 1) % shard.num_entries
                
        if self.vocab is not None:
            return torch.zeros(self.C, shard.lh, shard.lw), "anime", torch.tensor([1], dtype=torch.long)
        return torch.zeros(self.C, shard.lh, shard.lw), "anime"


class BucketedBatchSampler:
    def __init__(self, shards, batch_size, seed=42, rank=0, world_size=1, val_ratio=0.0):
        self.shards = shards
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.val_ratio = val_ratio
        
        self.sizes = [s.num_entries for s in shards]
        self.offsets = np.cumsum([0] + self.sizes)
        self.epoch = 0
        self.skip_idx = 0
        
        self.batches = []
        self.val_batches = []
        self.expected_shards = []
        self.batch_to_expected_shard_idx = []
        
        self._build_val()
        self._rebuild()

    def _split_per_shard(self):
        split_rng = np.random.default_rng(self.seed)
        train_b, val_b = [], []
        
        # Calculate global validation size (e.g., 0.003 * 2.65M = ~7950)
        total_val = int(sum(self.sizes) * self.val_ratio)
        
        for i, size in enumerate(self.sizes):
            perm = split_rng.permutation(size)
            if i == 0:
                # Shard 0 absorbs the entire validation set
                val_count = min(total_val, size)
                val_b.append(perm[:val_count])
                train_b.append(perm[val_count:])
            else:
                # All other shards are 100% training data
                val_b.append(np.array([], dtype=int))
                train_b.append(perm)
        return train_b, val_b

    def _build_val(self):
        if self.val_ratio <= 0:
            self.val_batches = []
            return
        _, val_b = self._split_per_shard()
        batches = []
        
        # <--- ONLY draw validation samples from Shard 0
        idxs = val_b[0] 
        base = int(self.offsets[0])
        n_full = len(idxs) // self.batch_size
        for i in range(n_full):
            chunk = idxs[i * self.batch_size:(i + 1) * self.batch_size]
            batches.append((base + chunk).tolist())
            
        self.val_batches = batches

    def _rebuild(self):
        train_b, _ = self._split_per_shard()
        rng = np.random.default_rng(self.seed + self.epoch * 7919)

        shard_order = rng.permutation(len(self.sizes))
        all_batches = []
        all_batch_shards = []

        for shard_idx in shard_order:
            shard_size = len(train_b[shard_idx])
            base = int(self.offsets[shard_idx])
            n_batches = shard_size // self.batch_size
            if n_batches == 0:
                continue

            shard_name = self.shards[shard_idx].name
            idxs = train_b[shard_idx]
            pick = rng.permutation(shard_size)[:n_batches * self.batch_size]
            idxs = idxs[pick]

            for i in range(n_batches):
                chunk = (base + idxs[i * self.batch_size:(i + 1) * self.batch_size]).tolist()
                all_batches.append(chunk)
                all_batch_shards.append(shard_name)

        # Truncate to exact multiple of world_size -> prevents end-of-epoch DDP deadlock!
        n_keep = (len(all_batches) // self.world_size) * self.world_size
        all_batches = all_batches[:n_keep]
        all_batch_shards = all_batch_shards[:n_keep]

        # Build global expected_shards across ALL ranks so Rank 0 prefetches everything Rank 1 needs
        self.expected_shards = []
        shard_to_exp_idx = {}
        for s in all_batch_shards:
            if not self.expected_shards or self.expected_shards[-1] != s:
                shard_to_exp_idx[s] = len(self.expected_shards)
                self.expected_shards.append(s)

        # Map each per-rank step k to the earliest shard needed by any rank at step k
        n_per_rank = n_keep // self.world_size
        self.batch_to_expected_shard_idx = [
            shard_to_exp_idx[all_batch_shards[k * self.world_size]]
            for k in range(n_per_rank)
        ]

        self.batches = all_batches[self.rank::self.world_size]

    def set_epoch(self, epoch, skip_idx=0):
        self.epoch = epoch
        self.skip_idx = skip_idx
        self._rebuild()

    def __len__(self): return len(self.batches) - self.skip_idx
    def __iter__(self): return iter(self.batches[self.skip_idx:])


# ═══════════════════════════════════════════════════════════════════════════
# LATENT STATS
# ═══════════════════════════════════════════════════════════════════════════
def compute_or_load_stats(shards, path, samples=20000, C=LATENT_CHANNELS, verbose=True):
    if os.path.exists(path):
        d = torch.load(path, map_location="cpu")
        if verbose: print(f"✓ Loaded stats from {path}")
        return d

    avail = [s for s in shards if os.path.exists(s.bin_path)]
    if not avail:
        raise FileNotFoundError("No local .bin shards available to compute latent stats!")

    if verbose: print(f"Computing latent stats from {len(avail)} local shard(s)...")
    rng = np.random.default_rng(0)
    total = sum(s.num_entries for s in avail)
    s_c = np.zeros(C); ss_c = np.zeros(C); count = 0
    for s in (tqdm(avail, desc="stats") if verbose else avail):
        n_take = min(max(1, int(samples * s.num_entries / total)), s.num_entries)
        idxs = rng.choice(s.num_entries, size=n_take, replace=False)
        with open(s.mmap_path, "rb") as fm, open(s.bin_path, "rb") as fb:
            for li in idxs:
                fm.seek(int(li) * ENTRY_SIZE)
                e = fm.read(ENTRY_SIZE)
                if len(e) != ENTRY_SIZE: continue
                off, ln, _, _, _, _ = struct.unpack(ENTRY_FMT, e)
                fb.seek(off); payload = fb.read(ln)
                if len(payload) != ln: continue
                arr = np.frombuffer(payload, dtype=np.uint16).copy()
                z = torch.from_numpy(arr).view(torch.bfloat16).float().view(C, s.lh, s.lw)
                s_c += z.sum(dim=(1, 2)).double().numpy()
                ss_c += (z * z).sum(dim=(1, 2)).double().numpy()
                count += s.lh * s.lw
    mean = torch.from_numpy(s_c / count).float()
    var  = torch.from_numpy(ss_c / count - (s_c / count) ** 2).clamp(min=1e-8).float()
    std  = var.sqrt()
    stats = {"mean": mean, "std": std}
    torch.save(stats, path)
    if verbose: print(f"✓ Saved stats → {path}")
    return stats


# ═══════════════════════════════════════════════════════════════════════════
# ATTENTION — SDPA-based, with proper masking
# ═══════════════════════════════════════════════════════════════════════════
class SelfAttention(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        assert channels % num_heads == 0
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv  = nn.Conv2d(channels, channels * 3, 1)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)   # <--- ADD THIS
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)   # <--- ADD THIS
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.n_heads, self.hd, H * W).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = F.rms_norm(q, (self.hd,), self.q_norm.weight.to(q.dtype), 1e-6)
        k = F.rms_norm(k, (self.hd,), self.k_norm.weight.to(k.dtype), 1e-6)

        # Let autocast handle the precision (FP16 Tensor Cores)
        out = F.scaled_dot_product_attention(q, k, v)

        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    """Cross-attention with optional key padding mask.
    attn_mask shape: (B, 1, 1, N_context) — True = keep, False = mask out.
    """
    def __init__(self, channels, context_dim, num_heads=8):
        super().__init__()
        assert channels % num_heads == 0
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.to_q = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_k = nn.Linear(context_dim, channels, bias=False)
        self.to_v = nn.Linear(context_dim, channels, bias=False)
        
        # Add RMSNorm for Q and K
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

        # Let autocast handle precision (FP16/BF16) and drop the .float() casts
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
        )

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
    """Embedding + small Transformer over tag ids.
    ids: (B, N) long, 0 = pad, 1 = null.
    Returns (context (B,N,dim), mask (B,1,1,N) bool — True = keep)."""

    def __init__(self, vocab_size, dim=768, layers=2, heads=8, dropout=0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.tf = nn.TransformerEncoder(layer, layers,
                                        enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

        # Dampened init: transformer starts ~identity so CLIP-initialized
        # embeddings dominate at step 0.
        for lyr in self.tf.layers:
            nn.init.zeros_(lyr.linear2.weight)
            nn.init.zeros_(lyr.linear2.bias)
            nn.init.zeros_(lyr.self_attn.out_proj.weight)
            nn.init.zeros_(lyr.self_attn.out_proj.bias)
        nn.init.zeros_(self.norm.bias)

    def forward(self, ids):
        pad = ids.eq(0)                            # (B, N) bool
        x = self.emb(ids)
        x = self.tf(x, src_key_padding_mask=pad)
        x = self.norm(x)
        mask = (~pad)[:, None, None, :]            # (B, 1, 1, N)
        return x, mask


# ═══════════════════════════════════════════════════════════════════════════
# UNET
# ═══════════════════════════════════════════════════════════════════════════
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
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.normal_(self.conv2.weight, std=1e-5)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def _fwd(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_mlp(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        # Force memory contiguity before DDP gradient sync
        return (h + self.skip(x)).contiguous()

    def forward(self, x, t_emb):
        if self.use_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(self._fwd, x, t_emb, use_reentrant=False)
        return self._fwd(x, t_emb)


class UNet(nn.Module):
    def __init__(self, cfg):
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

        # Optional tag encoder — lives inside UNet so DDP / EMA / checkpoints
        # pick it up automatically.
        if getattr(cfg, "use_tag_encoder", False):
            import json as _json
            _vocab = _json.load(open(cfg.tag_vocab_path))
            _V = len(_vocab)
            self.tag_encoder = TagEncoder(
                _V, dim=cfg.tag_dim,
                layers=cfg.tag_tf_layers, heads=cfg.tag_tf_heads,
                dropout=0.0,      # per-tag dropout is applied in train_step
            )
            _init = torch.load(cfg.tag_init_path, map_location="cpu")
            assert _init["emb"].shape == (_V, cfg.tag_dim), (
                f"tag_init shape {tuple(_init['emb'].shape)} != ({_V}, {cfg.tag_dim}); "
                f"rebuild init after changing vocab or tag_dim"
            )
            with torch.no_grad():
                self.tag_encoder.emb.weight.copy_(_init["emb"])
            print(f"✓ TagEncoder: vocab={_V:,}  CLIP-init loaded")
        else:
            self.tag_encoder = None

        self.down_blocks = nn.ModuleList()
        chs, now_ch = [cfg.model_channels], cfg.model_channels

        for level, mult in enumerate(cfg.channel_mult):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks):
                blk = nn.ModuleList([
                    ResBlock(now_ch, out_ch, t_dim, cfg.dropout, cfg.use_checkpoint),
                ])
                blk.append(SpatialTransformer(out_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
                           if level in cfg.attention_levels else None)
                self.down_blocks.append(blk)
                now_ch = out_ch
                chs.append(now_ch)
            if level != len(cfg.channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([
                    nn.Conv2d(now_ch, now_ch, 3, stride=2, padding=1), None]))
                chs.append(now_ch)

        self.mid1 = ResBlock(now_ch, now_ch, t_dim, cfg.dropout, cfg.use_checkpoint)
        self.mid_attn = SpatialTransformer(now_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
        self.mid2 = ResBlock(now_ch, now_ch, t_dim, cfg.dropout, cfg.use_checkpoint)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mult))):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks + 1):
                blk = nn.ModuleList([
                    ResBlock(now_ch + chs.pop(), out_ch, t_dim, cfg.dropout, cfg.use_checkpoint),
                ])
                blk.append(SpatialTransformer(out_ch, cfg.context_dim, cfg.num_heads, use_ckpt=cfg.use_checkpoint)
                           if level in cfg.attention_levels else None)
                self.up_blocks.append(blk)
                now_ch = out_ch
            if level != 0:
                self.up_blocks.append(nn.ModuleList([
                    nn.ConvTranspose2d(now_ch, now_ch, 4, stride=2, padding=1), None]))

        self.out = nn.Sequential(
            nn.GroupNorm(32, now_ch), nn.SiLU(),
            nn.Conv2d(now_ch, cfg.out_channels, 3, padding=1),
        )
        nn.init.normal_(self.out[-1].weight, std=1e-5)

    def forward(self, x, t, context=None, attn_mask=None):
        t_emb = self.time_embed(t)
        h = self.conv_in(x)
        skips = [h]

        for blk, attn in self.down_blocks:
            if isinstance(blk, nn.Conv2d):
                h = blk(h)
            else:
                h = blk(h, t_emb)
                if attn is not None: h = attn(h, context, attn_mask)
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
                if attn is not None: h = attn(h, context, attn_mask)
        return self.out(h)


# ═══════════════════════════════════════════════════════════════════════════
# FLOW MATCHING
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
            # Corrected shift toward noise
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
               guidance_scale=7.5, uncond_mask=None):
        x = torch.randn(shape, device=device)
        
        # 1. Build non-uniform time schedule
        u = torch.linspace(0, 1, num_steps + 1, device=device)
        if self.cfg.time_shift != 1.0:
            s = self.cfg.time_shift
            u = u / (s - (s - 1.0) * u)
            
        ts_float = u * self.T

        if guidance_scale > 1.0:
            combined_ctx = torch.cat([uncond_emb, text_emb])
            if text_mask is not None:
                um = uncond_mask if uncond_mask is not None \
                     else torch.ones_like(text_mask)
                combined_mask = torch.cat([um, text_mask], dim=0)
            else:
                combined_mask = None

        # 2. Iterate using the warped schedule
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
    return (images / 2 + 0.5).clamp(0, 1)


# ═══════════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════════
class Trainer:
    def __init__(self, model, ddp_model, cfg, steps_per_epoch, device, logger,
                 local_ckpt_dir, local_sample_dir, hf_sync, hf_repo_id, is_main,
                 clip_encoder, clip_tokenizer, rank=0):
        self.model     = model
        self.ddp_model = ddp_model
        self.cfg       = cfg
        self.device    = device
        self.logger    = logger
        self.is_main   = is_main
        self.sched     = FlowMatchingScheduler(cfg)
        self.local_ckpt_dir   = local_ckpt_dir
        self.local_sample_dir = local_sample_dir
        self.hf_sync    = hf_sync
        self.hf_repo_id = hf_repo_id
        self.clip_encoder = clip_encoder
        self.clip_tokenizer = clip_tokenizer
        self.rank = rank
        # Convert optimizer-step threshold into micro-steps
        self.ema_converged_at = int(math.log(1 - 0.99) / math.log(cfg.ema_decay)) * cfg.accumulation_steps

        if cfg.use_tag_encoder:
            import json as _json
            self.vocab = _json.load(open(cfg.tag_vocab_path))
        else:
            self.vocab = None

        # Split embedding from rest so we can zero its weight decay
        emb_params, other_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "tag_encoder.emb.weight" in n:
                emb_params.append(p)
            else:
                other_params.append(p)

        param_groups = [
            {"params": other_params, "weight_decay": cfg.weight_decay},
            {"params": emb_params,   "weight_decay": 0.0},
        ]
        if cfg.use_8bit_adam:
            self.opt = bnb.optim.AdamW8bit(
                param_groups, lr=cfg.learning_rate, betas=cfg.betas)
        else:
            self.opt = torch.optim.AdamW(
                param_groups, lr=cfg.learning_rate, betas=cfg.betas)

        self.scaler = GradScaler("cuda") if cfg.use_amp else None
        self.ema    = EMA(model, cfg.ema_decay) if cfg.use_ema else None

        self.global_step     = 0
        self.epoch           = 0
        self.best_loss       = float("inf")
        self.best_val_loss   = float("inf")
        self.steps_per_epoch = steps_per_epoch
        self.batch_in_epoch  = 0

        # <--- NEW: Divide by accumulation_steps
        eff_warmup = cfg.warmup_steps // cfg.accumulation_steps
        eff_total = cfg.max_steps // cfg.accumulation_steps
        self.lr_sched = CosineSchedule(self.opt, eff_warmup, eff_total, cfg.min_lr_ratio)

    @torch.no_grad()
    def encode_text_clip(self, captions):
        """CLIP path. Returns (emb (B,77,768), mask (B,1,1,77) bool)."""
        tokens = self.clip_tokenizer(
            captions, padding="max_length", truncation=True,
            max_length=77, return_tensors="pt",
        ).to(self.device)
        out = self.clip_encoder(tokens.input_ids,
                                attention_mask=tokens.attention_mask)
        attn_mask = tokens.attention_mask[:, None, None, :].bool()
        return out.last_hidden_state.float(), attn_mask

    def encode_context(self, captions, tag_ids):
        """Dispatch to CLIP or TagEncoder based on cfg.
        tag_ids may be None when use_tag_encoder is False."""
        if self.cfg.use_tag_encoder:
            return self.model.tag_encoder(tag_ids)
        return self.encode_text_clip(captions)

    def _parse_prompt_to_ids(self, prompt):
        """For inference: 'tag1, tag2, ...' → (N,) long tensor."""
        raw = [t.strip().lower().replace(" ", "_")
               for t in prompt.split(",") if t.strip()]
        seen = set(); ids = []
        for t in raw:
            if t in seen:
                continue
            seen.add(t)
            if t in self.vocab:
                ids.append(self.vocab[t])
        if not ids:
            return torch.tensor([1], dtype=torch.long)
        return torch.tensor(ids[:self.cfg.tag_max_len], dtype=torch.long)

    def train_step(self, latents, captions, tag_ids=None):
        self.ddp_model.train()
        B = latents.shape[0]

        if self.cfg.use_tag_encoder:
            tag_ids = tag_ids.to(self.device, non_blocking=True)

            # ── dropout is id-arithmetic only → no_grad is fine here ──
            with torch.no_grad():
                # per-tag dropout
                if self.cfg.tag_dropout_per_tag > 0:
                    drop = torch.rand(tag_ids.shape, device=tag_ids.device) \
                           < self.cfg.tag_dropout_per_tag
                    drop &= (tag_ids != 0) & (tag_ids != 1)
                    tag_ids = tag_ids.clone()
                    tag_ids[drop] = 0

                # Guard: row emptied by per-tag dropout → [null] in slot 0
                all_pad = tag_ids.eq(0).all(dim=1)
                if all_pad.any():
                    tag_ids = tag_ids.clone()
                    tag_ids[all_pad, 0] = 1

                # whole-caption CFG dropout → [null]
                cfg_drop = torch.rand(B, device=self.device) < self.cfg.cfg_dropout
                if cfg_drop.any():
                    tag_ids = tag_ids.clone()
                    tag_ids[cfg_drop] = 0
                    tag_ids[cfg_drop, 0] = 1

            # ── encoder forward — OUTSIDE no_grad so gradients flow ──
            text_emb, text_mask = self.encode_context(None, tag_ids)
        else:
            with torch.no_grad():
                text_emb, text_mask = self.encode_text_clip(captions)
                drop_mask = torch.rand(B, device=self.device) < self.cfg.cfg_dropout
                if drop_mask.any():
                    keep = (~drop_mask).float()[:, None, None]
                    text_emb = text_emb * keep

        # ── Sample noise + timestep ──
        noise = torch.randn_like(latents)
        t = self.sched.sample_timesteps(B, self.device)
        x_t = self.sched.add_noise(latents, noise, t)
        v_target = self.sched.get_velocity(latents, noise)

        is_sync_step = (self.global_step + 1) % self.cfg.accumulation_steps == 0
        sync_context = nullcontext if is_sync_step else self.ddp_model.no_sync

        # ── Forward & Loss ──
        with sync_context():
            with autocast("cuda", enabled=self.cfg.use_amp):
                v_pred = self.ddp_model(x_t, t, text_emb, text_mask)

            with autocast("cuda", enabled=False):
                loss = F.mse_loss(v_pred.float(), v_target.float())
            loss = loss / self.cfg.accumulation_steps
            
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        gnorm = None
        if (self.global_step + 1) % self.cfg.accumulation_steps == 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.gradient_clip))
            if self.scaler is not None:
                self.scaler.step(self.opt); self.scaler.update()
            else:
                self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.lr_sched.step()
            if self.ema is not None and \
               (self.global_step + 1) % self.cfg.ema_update_every == 0:
                eff_updates = self.cfg.ema_update_every // self.cfg.accumulation_steps
                opt_step = (self.global_step + 1) // self.cfg.accumulation_steps
                self.ema.update_n(self.model, eff_updates, opt_step=opt_step)

        self.global_step += 1
        out = {"loss": loss.item() * self.cfg.accumulation_steps,
               "lr": self.opt.param_groups[0]["lr"]}
        if gnorm is not None:
            out["gnorm"] = gnorm
        return out

    @torch.no_grad()
    def sample(self, vae, stats, prompts, num_steps=None,
               shape=(LATENT_CHANNELS, 72, 56), guidance_scale=None,
               use_ema=None, seed=42, sample_batch_size=5):
        self.model.eval()
        num_steps = num_steps or self.cfg.num_inference_steps
        guidance_scale = guidance_scale or self.cfg.cfg_scale_infer
        if use_ema is None:
            use_ema = (self.ema is not None and self.global_step > self.ema_converged_at)

        cpu_state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()
        all_imgs = []
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            applied = False
            if use_ema and self.ema is not None:
                self.ema.apply_shadow(self.model); applied = True
            try:
                for start in range(0, len(prompts), sample_batch_size):
                    chunk = prompts[start:start + sample_batch_size]
                    if self.cfg.use_tag_encoder:
                        tag_ids_c = collate_tag_ids(
                            [self._parse_prompt_to_ids(p) for p in chunk]
                        ).to(self.device)
                        uncond_ids = torch.zeros_like(tag_ids_c)
                        uncond_ids[:, 0] = 1
                        text_emb, text_mask = self.encode_context(None, tag_ids_c)
                        uncond_emb, uncond_mask = self.encode_context(None, uncond_ids)
                    else:
                        text_emb, text_mask = self.encode_text_clip(chunk)
                        uncond_emb = torch.zeros_like(text_emb)
                        uncond_mask = None

                    lat = self.sched.sample(
                        self.model, (len(chunk), *shape),
                        num_steps, self.device,
                        text_emb, uncond_emb, text_mask,
                        guidance_scale,
                        uncond_mask=uncond_mask,
                    )
                    imgs = decode_latents(lat, vae, stats)
                    all_imgs.append(imgs.cpu())
            finally:
                if applied:
                    self.ema.restore(self.model)
        finally:
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state_all(cuda_states)

        return torch.cat(all_imgs, dim=0)

    @torch.no_grad()
    def validate(self, val_batches, ds):
        """
        Single-pass validation on EMA (once converged) else raw weights.
        Fixed noise/t via val_seed. 5 fixed t-bins.
        Val batches are sharded across DDP ranks (each rank processes a
        disjoint slice); all-reduce sums the shards.  Because the seed and
        t-bin are derived from the global batch index, results are identical
        regardless of world_size.
        Returns {"val_loss": float, "val_loss_t": {t: loss}, "weights": "ema"|"raw"}.
        """
        if not val_batches:
            return None

        self.ddp_model.eval()
        n_bins  = self.cfg.val_t_bins
        use_ema = (self.ema is not None
                   and self.global_step > self.ema_converged_at)

        # ── Shard val batches across ranks ──
        if dist.is_initialized():
            world = dist.get_world_size()
            rank  = dist.get_rank()
        else:
            world, rank = 1, 0
        my_batches = val_batches[rank::world] if world > 1 else val_batches

        cpu_state   = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()

        bin_sum   = torch.zeros(n_bins, device=self.device)
        bin_count = torch.zeros(n_bins, device=self.device)

        applied = False
        try:
            if use_ema:
                self.ema.apply_shadow(self.model)
                applied = True

            for vi_local, batch_indices in enumerate(my_batches):
                # Reconstruct the *global* val-batch index so noise/t are the
                # same no matter how many ranks we run on.
                global_vi = rank + vi_local * world

                torch.manual_seed(self.cfg.val_seed + global_vi)
                torch.cuda.manual_seed_all(self.cfg.val_seed + global_vi)

                items   = [ds[i] for i in batch_indices]
                latents = torch.stack([it[0] for it in items]).to(self.device, non_blocking=True)
                caps    = [it[1] for it in items]
                B       = latents.shape[0]

                if self.cfg.use_tag_encoder:
                    tag_ids_b = collate_tag_ids([it[2] for it in items]).to(self.device, non_blocking=True)
                    text_emb, text_mask = self.encode_context(None, tag_ids_b)
                else:
                    text_emb, text_mask = self.encode_text_clip(caps)

                noise    = torch.randn_like(latents)
                v_target = self.sched.get_velocity(latents, noise)

                # Fixed per-sample t at bin centers
                idx    = torch.arange(B, device=self.device)
                t_bin  = (global_vi * B + idx) % n_bins
                t_norm = (t_bin.float() + 0.5) / n_bins
                t      = (t_norm * self.sched.T).long().clamp(0, self.sched.T - 1)

                x_t = self.sched.add_noise(latents, noise, t)

                with autocast("cuda", enabled=self.cfg.use_amp):
                    # Call self.model directly (avoids DDP buffer sync mismatch if my_batches differs by 1)
                    v_pred = self.model(x_t, t, text_emb, text_mask)
                with autocast("cuda", enabled=False):
                    per_sample = F.mse_loss(
                        v_pred.float(), v_target.float(), reduction="none"
                    ).mean(dim=(1, 2, 3))

                bin_sum.scatter_add_(0, t_bin, per_sample)
                bin_count.scatter_add_(0, t_bin, torch.ones_like(per_sample))
        finally:
            if applied:
                self.ema.restore(self.model)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state_all(cuda_states)
            self.ddp_model.train()

        # Sum across shards — each rank contributed disjoint batches, so we
        # do NOT divide by world_size.
        if dist.is_initialized():
            dist.all_reduce(bin_sum,   op=dist.ReduceOp.SUM)
            dist.all_reduce(bin_count, op=dist.ReduceOp.SUM)

        per_bin = (bin_sum / bin_count.clamp(min=1)).cpu()
        overall = (bin_sum.sum() / bin_count.sum().clamp(min=1)).item()

        out = {"val_loss": overall, "val_loss_t": {},
               "weights": "ema" if use_ema else "raw"}
        for j in range(n_bins):
            if bin_count[j].item() > 0:
                out["val_loss_t"][round((j + 0.5) / n_bins, 3)] = per_bin[j].item()
        return out

    def _push_logs(self):
        """Push current logs to HF. Called alongside every checkpoint."""
        if self.hf_sync is None or self.logger is None:
            return
        if os.path.exists(self.logger.metric_file):
            self.hf_sync.submit(str(self.logger.metric_file),
                                f"logs/{os.path.basename(self.logger.metric_file)}")
        if os.path.exists(self.logger.log_file):
            self.hf_sync.submit(str(self.logger.log_file),
                                f"logs/{os.path.basename(self.logger.log_file)}")

    def save(self, step_tag, is_best=False):
        path = os.path.join(self.local_ckpt_dir, f"unet_step_{step_tag}.pt")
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
            "epoch":          save_epoch,
            "step":           self.global_step,
            "batch_in_epoch": save_batch,
            "best_loss":      self.best_loss,
            "best_val_loss":  self.best_val_loss,
            "cpu_rng":        torch.get_rng_state(),
            "cuda_rng":       torch.cuda.get_rng_state_all(),
        }
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, path)
        print(f"✓ saved {path}")

        if self.hf_sync is not None:
            self.hf_sync.submit(path, f"checkpoints/{os.path.basename(path)}")

        if is_best:
            best = os.path.join(self.local_ckpt_dir, "unet_best.pt")
            best_tmp = best + ".tmp"
            shutil.copyfile(path, best_tmp)
            os.replace(best_tmp, best)
            if self.hf_sync is not None:
                self.hf_sync.submit(best, "checkpoints/unet_best.pt")

        self._push_logs()

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        def _align_keys(sd, target_keys, label):
            sd_keys = set(sd.keys())
            if sd_keys == target_keys:
                return sd
            if all(f"_orig_mod.{k}" in target_keys for k in sd_keys):
                print(f"  ⚙️ adding _orig_mod prefix ({label})")
                return {f"_orig_mod.{k}": v for k, v in sd.items()}
            if all(k.replace("_orig_mod.", "", 1) in target_keys for k in sd_keys):
                print(f"  ⚙️ stripping _orig_mod prefix ({label})")
                return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
            return sd

        state_dict = _align_keys(ckpt["model_state_dict"], set(self.model.state_dict().keys()), "model")
        self.model.load_state_dict(state_dict)

        try: self.opt.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception as e: print(f"⚠ opt state skipped: {e}")
        try: self.lr_sched.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception as e: print(f"⚠ sched state skipped: {e}")
        if self.scaler and ckpt.get("scaler_state_dict"):
            try: self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception as e: print(f"⚠ scaler skipped: {e}")
        if self.ema and ckpt.get("ema_state_dict"):
            ema_sd = _align_keys(ckpt["ema_state_dict"], set(self.ema.shadow.keys()), "ema")
            self.ema.load_state_dict(ema_sd)

        self.epoch          = ckpt.get("epoch", 0)
        self.global_step    = ckpt.get("step", 0)
        self.batch_in_epoch = ckpt.get("batch_in_epoch", 0)
        self.best_loss      = ckpt.get("best_loss", float("inf"))
        self.best_val_loss  = ckpt.get("best_val_loss", float("inf"))

        # CRITICAL: RNG states MUST be CPU ByteTensors; map_location moved them to CUDA!
        if "cpu_rng" in ckpt:
            torch.set_rng_state(ckpt["cpu_rng"].cpu())
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        if self.rank > 0:
            # Ensure non-zero DDP ranks do NOT share Rank 0's identical noise/t stream
            set_seed(self.cfg.seed + self.global_step, rank=self.rank)

        # Compare against optimizer steps (NOT micro-steps!)
        eff_total = self.cfg.max_steps // self.cfg.accumulation_steps
        if self.lr_sched.total != eff_total:
            print(f"  ⚙️ scheduler total override: {self.lr_sched.total} → {eff_total}")
            self.lr_sched.total = eff_total
            self.lr_sched._set_lr(self.lr_sched.step_count)

        print(f"✓ loaded {path} (epoch {self.epoch + 1}, step {self.global_step}, "
              f"batch_in_epoch {self.batch_in_epoch})")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent_dir", required=True)
    ap.add_argument("--tags_file",  required=True)
    ap.add_argument("--local_root", default=DEFAULT_LOCAL_ROOT)
    ap.add_argument("--hf_repo",    default=DEFAULT_HF_REPO)
    ap.add_argument("--clip_model", default=DEFAULT_CLIP_MODEL)
    ap.add_argument("--resume",     default=None)
    ap.add_argument("--max_steps",  type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--no_hf_sync", action="store_true")
    ap.add_argument("--grad_ckpt",  action="store_true",
                    help="Enable gradient checkpointing (saves VRAM, ~25%% slower)")
    ap.add_argument("--no_logit_normal", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile_mode", default="default",
                    choices=["default", "reduce-overhead", "max-autotune"])
    args = ap.parse_args()

    rank, world_size, local_rank, is_ddp, is_main, device = setup_distributed()

    def log(msg, force=False):
        if is_main or force: print(msg, flush=True)

    cfg = Config()
    
    if args.grad_ckpt:
        cfg.use_checkpoint = True
    if args.no_logit_normal:
        cfg.use_logit_normal_t = False
    cfg.latent_dir = args.latent_dir
    cfg.tags_file  = args.tags_file
    cfg.local_root = args.local_root
    cfg.hf_repo_id = args.hf_repo
    cfg.clip_model = args.clip_model
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.max_steps  is not None: cfg.max_steps  = args.max_steps

    set_seed(cfg.seed, rank=rank)

    log(f"\n{'='*70}")
    log(f"RANK {rank}/{world_size}  device={device}  "
        f"gpu={torch.cuda.get_device_name(local_rank)}")
    eff = cfg.batch_size * world_size * cfg.accumulation_steps
    log(f"effective batch = {cfg.batch_size} × {world_size} (dp) × {cfg.accumulation_steps} (accum) = {eff}")
    log(f"max_steps       = {cfg.max_steps:,}")
    log(f"logit-normal t  = {cfg.use_logit_normal_t}   time_shift = {cfg.time_shift}")
    log(f"cfg_dropout     = {cfg.cfg_dropout}")
    log(f"grad ckpt       = {cfg.use_checkpoint}")
    log(f"HF repo         = {cfg.hf_repo_id}")
    log(f"{'='*70}\n")

    local_ckpt   = os.path.join(cfg.local_root, "checkpoints")
    local_sample = os.path.join(cfg.local_root, "samples")
    local_log    = os.path.join(cfg.local_root, "logs")
    for d in (local_ckpt, local_sample, local_log): os.makedirs(d, exist_ok=True)

    logger = Logger(local_log, "unet_cond") if is_main else None

    hf_sync = None
    if is_main and not args.no_hf_sync:
        hf_sync = HFSync(cfg.hf_repo_id, repo_type="model")

    # ── CLIP ──
    clip_tokenizer = None
    clip_encoder = None
    
    if not cfg.use_tag_encoder:
        log("Loading CLIP text encoder...")
        clip_tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model)
        clip_encoder = CLIPTextModel.from_pretrained(
            cfg.clip_model, torch_dtype=torch.float32).to(device).eval()
        clip_encoder.requires_grad_(False)
        log(f"  ✓ CLIP loaded ({sum(p.numel() for p in clip_encoder.parameters())/1e6:.1f}M params)")
    else:
        log("Skipping CLIP text encoder (using native TagEncoder instead)...")

    # ── Remote Shard Setup (Rank 0 downloads .mmaps + Shard 0, then barrier) ──
    if is_main:
        log("\nScanning remote HF shards...")
        remote_infos = scan_latent_shards(cfg.latent_dir, buckets=[1], hf_repo_id=DATASET_HF_REPO)
        if remote_infos:
            download_remote_mmaps(remote_infos, cfg.streaming_dir, hf_repo_id=DATASET_HF_REPO)
    else:
        remote_infos = None

    if is_ddp:
        obj = [remote_infos]
        dist.broadcast_object_list(obj, src=0)
        remote_infos = obj[0]
        dist.barrier()

    if not remote_infos:
        sys.exit("No shards found for bucket 1 on remote repo.")

    shards = build_shards_from_local_mmaps(remote_infos, cfg.streaming_dir)

    val_filename = f"latent_{shards[0].name}.bin"
    val_bin_path = shards[0].bin_path
    if is_main and not os.path.exists(val_bin_path):
        log("\n[Rank 0] Direct downloading Shard 0...")
        url = hf_hub_url(repo_id=DATASET_HF_REPO, filename=val_filename, repo_type="dataset")
        with requests.get(url, headers=_hf_auth_headers(), stream=True, timeout=(15, 60)) as r:
            r.raise_for_status()
            tmp_p = val_bin_path + ".tmp"
            with open(tmp_p, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_p, val_bin_path)
        log(f"  ✓ Shard 0 downloaded to {val_bin_path}")

    if is_ddp:
        dist.barrier()

    # ── Tags (Local) ──
    log(f"\nLoading tags from local SSD...")
    tags = load_tags(cfg.tags_file)

    # Stats
    stats_path = os.path.join(cfg.local_root, "latent_stats.pt")
    if is_main:
        stats = compute_or_load_stats(shards, stats_path)
    if is_ddp: dist.barrier()
    if not is_main: stats = torch.load(stats_path, map_location="cpu")
    if is_ddp: dist.barrier()

    # Dataset
    vocab = None
    if cfg.use_tag_encoder:
        import json as _json
        vocab = _json.load(open(cfg.tag_vocab_path))
        log(f"Loaded vocab: {len(vocab):,} entries")

    ds = LatentCaptionDataset(
        shards, stats["mean"], stats["std"], tags,
        local_dir=cfg.streaming_dir,
        vocab=vocab,
        max_tags=cfg.tag_max_len,
        drop_common_first=True,
    )
    if vocab is not None:
        del tags
        gc.collect()

    if vocab is not None:
        # The length of each tag sequence is just the difference between consecutive offsets
        lens = (ds.tag_offsets[1:] - ds.tag_offsets[:-1]).float()
        log(f"tags/sample after lookup: mean {lens.mean():.1f}, "
            f"null-only {100*(lens==1).float().mean():.3f}%")

    bucket_sizes = [sum(s.num_entries for s in shards if s.bucket == b)
                    for b in sorted(set(s.bucket for s in shards))]
    batch_sampler = BucketedBatchSampler(
        shards, cfg.batch_size,
        seed=cfg.seed, rank=rank, world_size=world_size,
        val_ratio=cfg.val_ratio,
    )
    steps_per_epoch = len(batch_sampler)
    log(f"\nSteps/epoch (per rank): {steps_per_epoch:,}")
    log(f"Val batches          : {len(batch_sampler.val_batches):,} "
        f"({len(batch_sampler.val_batches) * cfg.batch_size:,} samples)")
    log(f"Total step budget: {cfg.max_steps:,}")

    # Model
    raw_unet = UNet(cfg).to(device)
    if args.compile:
        log(f"Compiling UNet (mode={args.compile_mode})...")
        raw_unet = torch.compile(raw_unet, mode=args.compile_mode)

    if is_ddp:
        ddp_model = DDP(raw_unet, device_ids=[local_rank],
                        output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = raw_unet

    if is_main:
        n_par = sum(p.numel() for p in raw_unet.parameters() if p.requires_grad)
        log(f"UNet: {n_par/1e6:.2f}M params")

    trainer = Trainer(raw_unet, ddp_model, cfg, steps_per_epoch, device, logger,
                      local_ckpt, local_sample, hf_sync, cfg.hf_repo_id, is_main,
                      clip_encoder, clip_tokenizer, rank=rank)

    if is_main and cfg.use_tag_encoder:
        try:
            import torch.nn.functional as _F
            emb = raw_unet.tag_encoder.emb.weight.detach().float()
            real = emb[2:]                                   # exclude pad + null

            # (a) Are rows distinct?
            row_std = real.std(dim=0).mean().item()
            # (b) Per-dim std across vocab should be ~1.0 after the fix
            per_dim_std = real.std(dim=0).mean().item()

            def _cos(a, b):
                return _F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=1).item()

            v = trainer.vocab
            be, re, gf = v.get("blue_eyes"), v.get("red_eyes"), v.get("1girl")

            log(f"🧪 TagEncoder embedding check:")
            log(f"    per-dim std across tags  : {per_dim_std:.4f}   (want ~1.0; ~0 = all identical)")
            log(f"    mean row std             : {row_std:.4f}")

            if be is not None and re is not None:
                c = _cos(emb[be], emb[re])
                log(f"    cos(blue_eyes, red_eyes) : {c:+.4f}   (want clearly positive)")
            if be is not None and gf is not None:
                c = _cos(emb[be], emb[gf])
                log(f"    cos(blue_eyes, 1girl)    : {c:+.4f}   (want ~0 or lower)")

            if per_dim_std < 0.1:
                log(f"    ⚠️ WARNING: per-dim std is near zero — tag_init.pt looks constant")
                log(f"    ⚠️ expected ~1.0 from the centered init; rebuild tag_init.pt")
        except Exception as e:
            log(f"⚠ embedding check failed: {e}")

    # VAE
    vae_cache = {"vae": None}
    def get_vae():
        if vae_cache["vae"] is None:
            log("Loading TAEF1 VAE...")
            vae = AutoencoderTiny.from_pretrained(
                "madebyollin/taef1",
                torch_dtype=torch.float16).to(device).eval()
            vae.requires_grad_(False)
            vae_cache["vae"] = vae
        return vae_cache["vae"]

    # ─── Auto-pull latest checkpoint from HF before scanning locally ───
    if is_main and not args.no_hf_sync:
        try:
            files = HfApi().list_repo_files(cfg.hf_repo_id, repo_type="model")
            hf_ckpts = []
            for f in files:
                if f.startswith("checkpoints/unet_step_") and f.endswith(".pt"):
                    try:
                        step = int(f.split("_step_")[-1].split(".")[0])
                        hf_ckpts.append((step, f))
                    except ValueError:
                        pass
            if hf_ckpts:
                hf_ckpts.sort()
                hf_step, hf_path = hf_ckpts[-1]
                local_step = 0
                for p in glob.glob(os.path.join(local_ckpt, "unet_step_*.pt")):
                    try: local_step = max(local_step, int(p.split("_step_")[-1].split(".")[0]))
                    except ValueError: pass
    
                if hf_step > local_step:
                    log(f"Pulling step {hf_step} from HF (local max: {local_step})")
                    hf_hub_download(
                        repo_id=cfg.hf_repo_id,
                        filename=hf_path,
                        repo_type="model",
                        local_dir=cfg.local_root,
                    )
                    log(f"  ✓ Downloaded to {local_ckpt}/{os.path.basename(hf_path)}")
                else:
                    log(f"Local checkpoint (step {local_step}) is up to date")
        except Exception as e:
            log(f"⚠️ HF pull failed: {e}")
            
    # Resume
    resume = args.resume or (find_latest_ckpt("unet", [local_ckpt]) if is_main else None)
    if is_ddp:
        rl = [resume] if is_main else [None]
        dist.broadcast_object_list(rl, src=0)
        resume = rl[0]
        dist.barrier()

    if resume:
        trainer.load(resume)
        batch_sampler.set_epoch(trainer.epoch)
        if trainer.batch_in_epoch > 0:
            log(f"⏩ Resuming mid-epoch: skip {trainer.batch_in_epoch} batches")
    else:
        log("No checkpoint — starting from scratch.")

    # Training
    log("\n" + "═" * 70)
    log("TRAINING")
    log("═" * 70)
    t0 = time.time()
    running, n_logged = 0.0, 0

    try:
        for epoch in range(trainer.epoch, 1_000_000):
            trainer.epoch = epoch
            skip_until = trainer.batch_in_epoch
            
            # This handles slicing out the already-finished batches
            batch_sampler.set_epoch(epoch, skip_idx=skip_until)
            
            prefetcher = None
            if is_main:  # ALWAYS prefetch dataset on Rank 0 ONLY (independent of --no_hf_sync!)
                start_shard_idx = 0
                if skip_until > 0 and skip_until < len(batch_sampler.batch_to_expected_shard_idx):
                    start_shard_idx = batch_sampler.batch_to_expected_shard_idx[skip_until]

                prefetcher = HubShardPrefetcher(
                    repo_id=DATASET_HF_REPO,
                    expected_shard_names=batch_sampler.expected_shards,
                    local_dir=cfg.streaming_dir,
                    val_shard_name=shards[0].name,
                    max_keep=2,
                    start_idx=start_shard_idx,
                )
                prefetcher.start()

            train_loader = torch.utils.data.DataLoader(
                ds,
                batch_sampler=batch_sampler,
                num_workers=4,
                pin_memory=True,
                collate_fn=custom_collate,
                prefetch_factor=2,
            )

            pbar = tqdm(total=steps_per_epoch, initial=skip_until,
                        desc=f"r{rank} ep{epoch+1}",
                        dynamic_ncols=True, mininterval=1.0) if is_main else None

            active_shard_idx = -1
            pending_evict = []  # list of (shard_idx, evict_at_batch_in_epoch)

            for _, (latents, caps_list, ids_list) in enumerate(train_loader):
                gidx = batch_sampler.batches[trainer.batch_in_epoch][0]
                si = int(np.searchsorted(ds.cum, gidx, side="right") - 1)

                # Schedule eviction after an NCCL sync step has passed -> guarantees Rank 1 finished the shard
                if active_shard_idx != -1 and si != active_shard_idx:
                    if is_main:
                        pending_evict.append(
                            (active_shard_idx, trainer.batch_in_epoch + cfg.accumulation_steps + 1)
                        )
                active_shard_idx = si

                if is_main and pending_evict:
                    still_pending = []
                    for old_si, due_batch in pending_evict:
                        if trainer.batch_in_epoch >= due_batch:
                            ds.evict(old_si)
                        else:
                            still_pending.append((old_si, due_batch))
                    pending_evict = still_pending

                latents = latents.to(device, non_blocking=True)
                tag_ids = collate_tag_ids(ids_list) if cfg.use_tag_encoder else None

                m = trainer.train_step(latents, caps_list, tag_ids)
                running += m["loss"]; n_logged += 1
                trainer.batch_in_epoch += 1

                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(
                        loss=f"{m['loss']:.4f}",
                        gn=f"{m['gnorm']:.3f}" if "gnorm" in m else "---",
                        lr=f"{m['lr']:.1e}",
                    )

                step = trainer.global_step
                saved_this_step = False
                did_heavy_main_work = False

                if step > 0 and step % cfg.eval_every == 0:
                    res = trainer.validate(batch_sampler.val_batches, ds)
                    if is_main and logger is not None and res is not None:
                        t_str = "  ".join(
                            f"t{t:.1f}={v:.3f}" for t, v in res["val_loss_t"].items()
                        )
                        logger.log(f"📊 val[{res['weights']}] @ step {step}: {res['val_loss']:.4f}")
                        logger.log(f"     per-t: {t_str}")

                        metrics = {"loss": m["loss"], "lr": m["lr"], "val_loss": res["val_loss"]}
                        for t, v in res["val_loss_t"].items():
                            metrics[f"val_t{t:.1f}"] = v
                        logger.log_metrics(step, metrics)

                        if res["val_loss"] < trainer.best_val_loss:
                            trainer.best_val_loss = res["val_loss"]
                            logger.log(f"  ↳ new best val {res['val_loss']:.4f}")
                            trainer.save(f"{step:07d}", is_best=True)
                            manage_checkpoints("unet", [local_ckpt], cfg.max_checkpoints)
                            saved_this_step = True
                            did_heavy_main_work = True

                if is_main and logger is not None:
                    if step % cfg.log_every == 0:
                        logger.log_metrics(step, m)

                    if step > 0 and step % cfg.sample_every == 0:
                        did_heavy_main_work = True
                        logger.log(f"sampling @ step {step}")
                        try:
                            prompts = cfg.sample_prompts[:cfg.num_sample_images]
                            imgs = trainer.sample(get_vae(), stats, prompts,
                                                  shape=(LATENT_CHANNELS, 72, 56))
                            png = os.path.join(local_sample, f"unet_step_{step:07d}.png")
                            save_image(imgs, png, nrow=5)
                            if hf_sync:
                                hf_sync.submit(png, f"samples/{os.path.basename(png)}")
                        except Exception as e:
                            logger.log(f"sampling failed: {e}")

                    if step > 0 and step % cfg.save_every == 0 and not saved_this_step:
                        did_heavy_main_work = True
                        trainer.save(f"{step:07d}")
                        manage_checkpoints("unet", [local_ckpt], cfg.max_checkpoints)

                # Keep both ranks aligned after heavy Rank-0 save/sample steps
                if is_ddp and step > 0 and (
                    step % cfg.sample_every == 0 or step % cfg.save_every == 0 or step % cfg.eval_every == 0
                ):
                    dist.barrier()

                if step >= cfg.max_steps:
                    if is_main and logger: logger.log("reached max_steps")
                    break

            if pbar is not None: pbar.close()
            trainer.batch_in_epoch = 0

            # Flush any remaining evicted shards cleanly at epoch end
            if is_ddp:
                dist.barrier()
            if is_main:
                for old_si, _ in pending_evict:
                    ds.evict(old_si)
                if active_shard_idx != -1:
                    ds.evict(active_shard_idx)

            if prefetcher is not None:
                prefetcher.stop_event.set()
                prefetcher.join()

            if trainer.global_step >= cfg.max_steps: break

            if is_main:
                avg = running / max(1, n_logged)
                print(f"epoch {epoch+1} done — avg {avg:.4f} — "
                      f"elapsed {time.strftime('%H:%M:%S', time.gmtime(time.time()-t0))}",
                      flush=True)

    except KeyboardInterrupt:
        if is_main and logger: logger.log("KeyboardInterrupt — saving final checkpoint")
        if is_main: trainer.save(f"{trainer.global_step:07d}")

    # Final save + log push
    if is_main:
        step_tag = f"{trainer.global_step:07d}"
        step_path = os.path.join(local_ckpt, f"unet_step_{step_tag}.pt")
        final_local = os.path.join(local_ckpt, "unet_final.pt")
        if not os.path.exists(step_path): trainer.save(step_tag)
        if os.path.exists(step_path):
            shutil.copyfile(step_path, final_local)
            print(f"✓ saved {final_local}")
            if hf_sync: hf_sync.submit(final_local, "checkpoints/unet_final.pt")
        if hf_sync and logger:
            # Final log push
            if os.path.exists(logger.metric_file):
                hf_sync.submit(str(logger.metric_file),
                               f"logs/{os.path.basename(logger.metric_file)}")
            if os.path.exists(logger.log_file):
                hf_sync.submit(str(logger.log_file),
                               f"logs/{os.path.basename(logger.log_file)}")
            hf_sync.wait()
        print("Training complete.")

    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()