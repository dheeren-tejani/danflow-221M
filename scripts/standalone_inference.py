#!/usr/bin/env python3
"""
standalone_inference.py — Interactive batched inference for the conditional flow-matching UNet.

Fixes in this version:
  • Ctrl+Backspace (^W) no longer pollutes prompts — readline + ECHOCTL off + string-level fallback
  • Dropped tags (not in vocab) are reported for both prompt and negative
  • Rich JSON sidecar: model/hardware/timing/tag-kept-and-dropped
  • tqdm progress bar during denoising (interactive mode only)

Usage:
    python standalone_inference.py \
        --ckpt <model-path> \
        --vocab <tag-vocab-json-path> \
        --stats <latent-stats-pathF> \
        [--tag_init /kaggle/working/tag_init.pt] \
        [--n 4] [--steps 30] [--cfg 5.0] [--seed 42] \
        [--output_dir ./inference_outputs] [--compile] [--no_ema]

Interactive commands (case-insensitive):
    <tags>                Generate images for this prompt
    cfg=7.5   g=7.5       Set CFG scale
    seed=42   s=42        Set seed (-1 = random per call)
    steps=30  st=30       Set number of inference steps
    neg=<tags>            Set negative prompt (neg= clears → [null])
    n=4                   Images per prompt
    save_dir=<path>       Change output directory
    help                  Show command list
    quit|exit|q|stop      Exit
"""
from __future__ import annotations

import os, sys, json, math, random, time, argparse, platform, atexit
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
import torch.nn.functional as F
from torch.amp import autocast
from diffusers import AutoencoderTiny
from torchvision.utils import save_image
from tqdm.auto import tqdm

from pretraining.train import (
    UNet, Config, FlowMatchingScheduler, decode_latents,
    collate_tag_ids, LATENT_CHANNELS,
)


# ═══════════════════════════════════════════════════════════════════════════
# Terminal hygiene — fix Ctrl+Backspace (^W) and other control-char leaks
# ═══════════════════════════════════════════════════════════════════════════
def _setup_terminal():
    """Best-effort: readline bindings + disable ECHOCTL (Unix only)."""
    try:
        import readline
        readline.parse_and_bind("set editing-mode emacs")
        for seq in (
            r'"\C-w": unix-word-rubout',
            r'"\C-h": backward-delete-char',
            r'"\e\x7f": backward-kill-word',      # ESC+DEL (some terminals)
            r'"\e[3;5~": backward-kill-word',     # \e[3;5~ (xterm Ctrl+BS)
        ):
            try:
                readline.parse_and_bind(seq)
            except Exception:
                pass
    except ImportError:
        pass

    # Suppress visual echo of control chars (^W, ^H, ...) on Unix TTYs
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
    """
    Interpret leftover control chars that some terminals pass through verbatim:
      \\x17 = Ctrl+W (word erase), \\x08 / \\x7f = backspace.
    Everything else that isn't printable or whitespace is dropped.
    """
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
# Hardware / environment info for the JSON sidecar
# ═══════════════════════════════════════════════════════════════════════════
def collect_environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform":        platform.platform(),
        "torch_version":   torch.__version__,
        "cuda_version":    torch.version.cuda,
        "cudnn_version":   str(torch.backends.cudnn.version())
                           if torch.backends.cudnn.is_available() else None,
        "device":          "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name":                props.name,
            "gpu_total_vram_mb":       round(props.total_memory / (1024 * 1024), 1),
            "gpu_multi_processor_count": props.multi_processor_count,
            "gpu_compute_capability":  f"{props.major}.{props.minor}",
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
# Utilities
# ═══════════════════════════════════════════════════════════════════════════
def align_state_dict(sd, target_keys):
    sk = set(sd.keys())
    if sk == target_keys:
        return sd
    stripped = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    if set(stripped.keys()) == target_keys:
        return stripped
    prefixed = {f"_orig_mod.{k}": v for k, v in sd.items()}
    if set(prefixed.keys()) == target_keys:
        return prefixed
    return stripped


def parse_tags(text: str, vocab: dict, max_len: int = 96, verbose: bool = True):
    """
    Comma-separated tags → 1-D long tensor, plus lists of kept/dropped tags.

    Returns:
        ids      : (N,) long tensor, [1] (=null) when nothing matched
        kept     : list of tag strings that were found in vocab
        dropped  : list of tag strings that were NOT in vocab (printed if verbose)
    """
    if not text or not text.strip():
        return torch.tensor([1], dtype=torch.long), [], []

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

    if verbose and dropped:
        shown = ", ".join(dropped[:20]) + ("..." if len(dropped) > 20 else "")
        print(f"    ⚠ dropped {len(dropped)} tag(s) not in vocab: {shown}")

    if not kept:
        return torch.tensor([1], dtype=torch.long), [], dropped
    return torch.tensor([vocab[t] for t in kept[:max_len]], dtype=torch.long), kept, dropped


# ═══════════════════════════════════════════════════════════════════════════
# Generation
# ═══════════════════════════════════════════════════════════════════════════
@torch.inference_mode()
def generate(model, vae, stats, vocab, cfg,
             prompt, neg_prompt, n_images,
             cfg_scale, num_steps, seed,
             latent_shape, device,
             chunk_size: int = 8,       # NEW: max imgs per forward pass (=2*chunk CFG batch)
             progress: bool = True):
    """
    Generates n_images with per-image seed = seed + i (batch-size-invariant).
    Internally splits into chunks of `chunk_size` to keep peak VRAM bounded.

    Returns:
        imgs : (N, 3, H, W) CPU float tensor in [0, 1]
        seeds: list[int]  — the actual per-image seeds used
        meta : dict with tag-report + timing (chunk-size independent)
    """
    if seed is None or seed < 0:
        seed = random.randint(0, 2**31 - 1)

    # Per-image seeds — this is the seed+i behavior you asked about.
    seeds = [seed + i for i in range(n_images)]

    # Encode prompt/negative ONCE (independent of chunking)
    pos_ids, pos_kept, pos_dropped = parse_tags(prompt, vocab, cfg.tag_max_len, verbose=True)
    if neg_prompt and neg_prompt.strip():
        neg_ids, neg_kept, neg_dropped = parse_tags(neg_prompt, vocab, cfg.tag_max_len, verbose=True)
    else:
        neg_ids, neg_kept, neg_dropped = torch.tensor([1], dtype=torch.long), [], []

    # Warped time schedule (shared)
    T = cfg.num_train_timesteps
    u = torch.linspace(0, 1, num_steps + 1, device=device)
    if cfg.time_shift != 1.0:
        s = cfg.time_shift
        u = u / (s - (s - 1.0) * u)
    ts_float = u * T

    num_chunks  = (n_images + chunk_size - 1) // chunk_size
    step_pbar   = tqdm(total=num_chunks * num_steps, desc="denoise",
                       dynamic_ncols=True, leave=False, unit="step") if progress else None

    t_total_start = time.perf_counter()
    t_unet_total  = 0.0
    t_vae_total   = 0.0
    all_imgs = []

    for chunk_idx in range(num_chunks):
        cs  = chunk_idx * chunk_size
        ce  = min(cs + chunk_size, n_images)
        cur_n     = ce - cs
        cur_seeds = seeds[cs:ce]

        noises = []
        for s_i in cur_seeds:
            g = torch.Generator(device=device).manual_seed(int(s_i))
            noises.append(torch.randn((1, *latent_shape), generator=g,
                                      device=device, dtype=torch.float32))
        x = torch.cat(noises, dim=0)

        combined_ids = collate_tag_ids([neg_ids] * cur_n + [pos_ids] * cur_n).to(device, non_blocking=True)
        combined_emb, combined_mask = model.tag_encoder(combined_ids)

        # ── denoise (timed, sync'd) ──
        t0 = time.perf_counter()
        for i in range(num_steps):
            t_int = int(ts_float[i].item())
            dt    = (u[i + 1] - u[i]).item()
            t_b   = torch.full((cur_n,), t_int, device=device, dtype=torch.long)
            x_in  = torch.cat([x, x])
            t_in  = torch.cat([t_b, t_b])
            with autocast("cuda", enabled=cfg.use_amp):
                v = model(x_in, t_in, combined_emb, combined_mask)
            v_neg, v_pos = v.chunk(2)
            v = v_neg + cfg_scale * (v_pos - v_neg)
            x = x + v * dt
            if step_pbar is not None:
                step_pbar.update(1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_unet_total += time.perf_counter() - t0

        # ── VAE (timed separately) ──
        t0 = time.perf_counter()
        all_imgs.append(decode_latents(x, vae, stats).cpu())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_vae_total += time.perf_counter() - t0

    if step_pbar is not None:
        step_pbar.close()

    t_total = time.perf_counter() - t_total_start
    imgs = torch.cat(all_imgs, dim=0)

    meta = {
        "prompt_tags_kept":      pos_kept,
        "prompt_tags_dropped":   pos_dropped,
        "negative_tags_kept":    neg_kept,
        "negative_tags_dropped": neg_dropped,
        "chunk_size":            chunk_size,
        "num_chunks":            num_chunks,
        "timing": {
            "unet_s":      round(t_unet_total, 3),
            "vae_s":       round(t_vae_total, 3),
            "total_s":     round(t_total, 3),
            "ms_per_step": round(1000 * t_unet_total / max(1, num_steps * num_chunks), 1),
        },
        "vram": vram_stats(),
    }
    return imgs, seeds, meta


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",   required=True)
    ap.add_argument("--vocab",  required=True)
    ap.add_argument("--stats",  required=True)
    ap.add_argument("--tag_init", default=None)
    ap.add_argument("--n",     type=int,   default=4)
    ap.add_argument("--steps", type=int,   default=30)
    ap.add_argument("--cfg",   type=float, default=4.5)
    ap.add_argument("--seed",  type=int,   default=42)
    ap.add_argument("--output_dir", default="./inference_outputs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--time_shift", type=float, default=1.5)
    ap.add_argument("--bucket", type=int, default=1, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--num_train_timesteps", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no_ema",  action="store_true")
    args = ap.parse_args()

    _setup_terminal()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.set_float32_matmul_precision("high")

    device = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    os.makedirs(args.output_dir, exist_ok=True)

    # Environment info collected once → merged into every JSON
    env_info = collect_environment_info()

    print(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    if (not args.no_ema) and ckpt.get("ema_state_dict"):
        sd = ckpt["ema_state_dict"]
        weights_used = "ema"
        print("  ✓ using EMA weights")
    else:
        sd = ckpt["model_state_dict"]
        weights_used = "raw"
        print("  ✓ using raw weights")

    cfg = Config()
    cfg.use_checkpoint      = False
    cfg.use_amp             = True
    cfg.time_shift          = args.time_shift
    cfg.num_train_timesteps = args.num_train_timesteps
    cfg.tag_max_len         = 96
    cfg.tag_vocab_path      = args.vocab
    cfg.tag_init_path       = args.tag_init or "/tmp/_infer_tag_init.pt"

    stripped_keys = {k.replace("_orig_mod.", "", 1) for k in sd.keys()}
    cfg.use_tag_encoder = any(k.startswith("tag_encoder.") for k in stripped_keys)
    if not cfg.use_tag_encoder:
        sys.exit("ERROR: this script requires a tag_encoder checkpoint.")
    print(f"  use_tag_encoder = {cfg.use_tag_encoder}")

    vocab = json.load(open(args.vocab))
    print(f"  vocab size = {len(vocab):,}")
    if not os.path.exists(cfg.tag_init_path):
        print(f"  ⚠ tag_init missing → writing placeholder: {cfg.tag_init_path}")
        torch.save({"emb": torch.zeros(len(vocab), cfg.tag_dim)}, cfg.tag_init_path)

    print("Building UNet...")
    raw_model = UNet(cfg).to(device).eval()
    aligned   = align_state_dict(sd, set(raw_model.state_dict().keys()))
    missing, unexpected = raw_model.load_state_dict(aligned, strict=False)
    if missing:    print(f"  ⚠ missing keys ({len(missing)}): {missing[:3]}…")
    if unexpected: print(f"  ⚠ unexpected keys ({len(unexpected)}): {unexpected[:3]}…")
    n_par = sum(p.numel() for p in raw_model.parameters())
    print(f"  ✓ UNet loaded ({n_par/1e6:.2f}M params)")

    model = raw_model
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        print("Compiling UNet (first forward is slow)...")
        try:
            model = torch.compile(raw_model, mode="default")
            with torch.inference_mode(), autocast("cuda", enabled=True):
                _x = torch.randn(1, LATENT_CHANNELS, 72, 56, device=device)
                _t = torch.tensor([500], device=device)
                _c = torch.zeros(1, 8, cfg.context_dim, device=device)
                _m = torch.ones(1, 1, 1, 8, dtype=torch.bool, device=device)
                _ = model(_x, _t, _c, _m)
            print("  ✓ compiled")
        except Exception as e:
            print(f"  ⚠ compile failed ({e}); using eager")
            model = raw_model

    print("Loading TAEF1 VAE...")
    vae = AutoencoderTiny.from_pretrained(
        "madebyollin/taef1", torch_dtype=torch.float16
    ).to(device).eval()
    vae.requires_grad_(False)

    stats = torch.load(args.stats, map_location="cpu")
    print("  ✓ latent stats loaded")

    BUCKET_SHAPES = {
        0: (LATENT_CHANNELS, 88, 48),   # 9:16  (384x704)
        1: (LATENT_CHANNELS, 72, 56),   # 3:4   (448x576)
        2: (LATENT_CHANNELS, 64, 64),   # 1:1   (512x512)
        3: (LATENT_CHANNELS, 56, 72),   # 4:3   (576x448)
        4: (LATENT_CHANNELS, 48, 88),   # 16:9  (704x384)
    }
    BUCKET_NAMES = {0: "9:16 (384x704)", 1: "3:4 (448x576)", 2: "1:1 (512x512)",
                    3: "4:3 (576x448)",  4: "16:9 (704x384)"}
    AR_ALIASES = {
        "0": 0, "b0": 0, "9:16": 0, "9x16": 0, "tall": 0,
        "1": 1, "b1": 1, "3:4":  1, "3x4":  1, "portrait": 1,
        "2": 2, "b2": 2, "1:1":  2, "1x1":  2, "square": 2,
        "3": 3, "b3": 3, "4:3":  3, "4x3":  3, "landscape": 3,
        "4": 4, "b4": 4, "16:9": 4, "16x9": 4, "wide": 4,
    }
    latent_shape = BUCKET_SHAPES[args.bucket]

    print("Warming up...")
    with torch.inference_mode():
        torch.manual_seed(0)
        _x = torch.randn(2, *latent_shape, device=device)
        _t = torch.full((4,), 500, device=device, dtype=torch.long)
        _c = torch.zeros(4, 8, cfg.context_dim, device=device)
        _m = torch.ones(4, 1, 1, 8, dtype=torch.bool, device=device)
        with autocast("cuda", enabled=cfg.use_amp):
            _ = model(torch.cat([_x, _x]), _t, _c, _m)
    print("  ✓ warm")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # Model summary for JSON
    model_info = {
        "checkpoint":         str(args.ckpt),
        "weights":            weights_used,
        "params_m":           round(n_par / 1e6, 2),
        "vocab_size":         len(vocab),
        "vae":                "madebyollin/taef1",
        "compiled":           args.compile,
        "tag_max_len":        cfg.tag_max_len,
        "num_train_timesteps": cfg.num_train_timesteps,
    }

    # ── Interactive state ──
    st = dict(cfg_scale=args.cfg, num_steps=args.steps, seed=args.seed,
              n_images=args.n, neg_prompt="", save_dir=args.output_dir,
              bucket=args.bucket)

    def show_help():
        print("""
Commands:
  <tags>               Generate images for this prompt
  cfg=7.5  g=7.5       Set CFG scale
  seed=42  s=42        Set seed (-1 = random each call)
  steps=30 st=30       Set inference steps
  ar=16:9  b=0..4      Switch bucket (9:16=0, 3:4=1, 1:1=2, 4:3=3, 16:9=4)
  neg=<tags>           Set negative prompt (neg= clears → [null])
  n=4                  Images per prompt
  chunk=8  chunk_size=8   Max images per forward pass (2× for CFG); lower to save VRAM
  save_dir=<path>      Change output directory
  help                 Show this
  quit|exit|q|stop     Exit""")

    print("\n" + "═" * 62)
    print(f" READY  cfg={st['cfg_scale']}  steps={st['num_steps']}  "
          f"seed={st['seed']}  n={st['n_images']}")
    print(f"        neg='{st['neg_prompt']}'   save_dir={st['save_dir']}")
    print("═" * 62)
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
                elif key in ("chunk", "chunk_size"):
                    st["chunk_size"] = max(1, int(val)); print(f"  chunk_size = {st['chunk_size']}")
                elif key in ("ar", "b", "bucket", "aspect"):
                    b_id = AR_ALIASES.get(val.lower())
                    if b_id is None:
                        print("  ⚠ valid buckets: 0/9:16, 1/3:4, 2/1:1, 3/4:3, 4/16:9")
                    else:
                        st["bucket"] = b_id
                        latent_shape = BUCKET_SHAPES[b_id]
                        print(f"  bucket = b{b_id}  {BUCKET_NAMES[b_id]}  latent={latent_shape}")
                elif key in ("neg", "negprompt", "negative"):
                    st["neg_prompt"] = val;       print(f"  negative = {st['neg_prompt']!r}")
                elif key in ("save_dir", "output", "out"):
                    st["save_dir"] = val; os.makedirs(val, exist_ok=True)
                    print(f"  save_dir = {st['save_dir']}")
                else:
                    print(f"  ⚠ unknown command: {key}")
            except Exception as e:
                print(f"  ⚠ parse error: {e}")
            continue

        # ── Generate ──
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        latent_shape = BUCKET_SHAPES[st["bucket"]]
        print(f"  generating {st['n_images']} imgs  "
              f"[b{st['bucket']} {BUCKET_NAMES[st['bucket']]}  cfg={st['cfg_scale']}  "
              f"steps={st['num_steps']}  seed={st['seed']}]")
        try:
            imgs, seeds, gen_meta = generate(
                model, vae, stats, vocab, cfg,
                line, st["neg_prompt"], st["n_images"],
                st["cfg_scale"], st["num_steps"], st["seed"],
                latent_shape, device,
                chunk_size=st.get("chunk_size", 8),
                progress=True,
            )
            used_seed = seeds[0]
        except KeyboardInterrupt:
            print("  generation interrupted"); continue
        except Exception as e:
            print(f"  ❌ generation failed: {e}"); continue

        # ── Save ──
        out = Path(st["save_dir"]); out.mkdir(parents=True, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = "".join(c if c.isalnum() or c in "_-" else "_"
                       for c in line[:40]).strip("_") or "prompt"
        stem = f"{ts}_s{used_seed}_{slug}"

        saved_files = []
        for i, img in enumerate(imgs):
            p = out / f"{stem}_{i}.png"
            save_image(img, p)
            saved_files.append(str(p))
        nrow = max(1, int(math.ceil(math.sqrt(len(imgs)))))
        grid_p = out / f"{stem}_grid.png"
        save_image(imgs, grid_p, nrow=nrow)
        saved_files.append(str(grid_p))

        meta = {
            "prompt":            line,
            "negative_prompt":   st["neg_prompt"],
            "seeds":             seeds,                       # ← list, was single "seed"
            "base_seed":         used_seed,
            "cfg_scale":         st["cfg_scale"],
            "num_steps":         st["num_steps"],
            "n_images":          st["n_images"],
            "latent_shape":      list(latent_shape),
            "time_shift":        cfg.time_shift,
            "output_files":      saved_files,
            "model":             model_info,
            "environment":       env_info,
            **gen_meta,
            "timestamp":         datetime.now().isoformat(),
        }
        (out / f"{stem}.json").write_text(json.dumps(meta, indent=2))

        t = gen_meta["timing"]
        print(f"  ✓ {len(imgs)} imgs → {out}/")
        print(f"    grid: {grid_p.name}   seed: {used_seed}   "
              f"total: {t['total_s']:.1f}s  ({t['ms_per_step']:.0f} ms/step, "
              f"VAE {t['vae_s']:.2f}s)")


if __name__ == "__main__":
    main()