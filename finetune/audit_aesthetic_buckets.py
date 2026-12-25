"""
audit_aesthetic_buckets.py
===============================================================================
Empirical Aesthetic Scorer & 5-Bucket Data Audit Suite for FLUX Latent Shards.

What this script does end-to-end on `dheeren-tejani/dit_latents`:
  0. Downloads 1 random non-empty shard per bucket (0..4), samples N raw latents
     each (default 1,000/bucket = 5,000 total), deletes each 6.45 GB shard right
     after extraction, and inspects the trailing uint32 field in ENTRY_FMT.
  1. Pre-flight Orientation Check: decodes with TAEF1 and saves 4x4 raw contact
     sheets per bucket (`00_sanity_raw_b{0..4}.png`) to verify zero (H,W) swaps.
  2. Runs WD14 SwinV2 v3 (constant-folded + SDPA) on all 5,000 images, then
     audits:
       - Original 248-tag banlist vs. Cleaned ~200-tag banlist vs. +No-Signature
       - OOV tag rate (if --vocab_path is provided)
       - Visual grids of images RESCUED by the cleaned banlist vs. REJECTED.
  3. Runs up to 5 orthogonal aesthetic scorers on all tag-clean survivors:
       - waifu_v3  : Eugeoter/waifu-scorer-v3 (CLIP ViT-L/14 MLP, 0-10)
       - waifu_v4  : Eugeoter/waifu-scorer-v4-beta (CLIP ViT-L/14 MLP, 0-10)
       - cafe      : cafeai/cafe_aesthetic (BEiT-384 binary P(aesthetic))
       - dbaes     : deepghs anime_dbaesthetic (SwinV2-448 HakuBooru percentile)
       - nafcsd    : ricecake/anime-aesthetic-nafcsd (SigLIP2-naflex + CSD + WM)
     Plus computes per-bucket rank ensembles (mean rank & Neta-Lumina min-rank
     intersection, with cafe >= 0.50 veto).
  4. TEST 1: Per-bucket percentile contact sheets (Top 5%, Cutoff Edge 85-90%,
             Just-Below 75-80%, Bottom 10%) for every scorer & ensemble.
  5. TEST 2: Full Spearman correlation matrix + pairwise Disagreement Grids.
  6. TEST 3: TAEF1 vs. Full FLUX.1 AutoencoderKL rank-correlation audit
             (auto-runs if --flux_vae_repo is accessible, skips cleanly if gated).
  7. TEST 4: Subject & Style Diversity Bias Audit (1girl, 1boy, 2girls,
             no_humans, simple_background, full_body, upper_body, scenery,
             painting_(medium)).
  8. Builds a self-contained visual `report.html` + `audit_records.json`.

Usage (Colab):
    python audit_aesthetic_buckets.py \
        --hf_repo dheeren-tejani/dit_latents \
        --out_dir /content/aesthetic_audit \
        --samples_per_bucket 1000 \
        --seed 42
===============================================================================
"""
from __future__ import annotations

import os
import sys
import gc
import math
import json
import html
import types
import struct
import shutil
import random
import inspect
import argparse
import traceback
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm
from huggingface_hub import (
    HfApi,
    hf_hub_download,
    hf_hub_url,
    get_hf_file_metadata,
    snapshot_download,
    get_token,
)

torch.backends.cudnn.benchmark = True


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS (Exact match to train.py & caption_latents.py)
# ═══════════════════════════════════════════════════════════════════════════
FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8
ENTRY_FMT           = "<Q I H H B 3x I"
ENTRY_SIZE          = struct.calcsize(ENTRY_FMT)

BUCKET_DIMS = {
    0: (384, 704),   # 9:16 portrait (W=384, H=704 -> lh=88, lw=48)
    1: (448, 576),   # 3:4 portrait  (W=448, H=576 -> lh=72, lw=56)
    2: (512, 512),   # 1:1 square    (W=512, H=512 -> lh=64, lw=64)
    3: (576, 448),   # 4:3 landscape (W=576, H=448 -> lh=56, lw=72)
    4: (704, 384),   # 16:9 wide     (W=704, H=384 -> lh=48, lw=88)
}
BUCKET_LABELS = {
    0: "b0_9x16 (384x704)",
    1: "b1_3x4 (448x576)",
    2: "b2_1x1 (512x512)",
    3: "b3_4x3 (576x448)",
    4: "b4_16x9 (704x384)",
}

WD14_REPO           = "SmilingWolf/wd-swinv2-tagger-v3"
GENERAL_THRESHOLD   = 0.35
CHARACTER_THRESHOLD = 0.75
HF_RANGE_WORKERS    = 16
HF_CHUNK_SIZE       = 32 << 20


# ═══════════════════════════════════════════════════════════════════════════
# BANLISTS (Original 248 vs. Audited/Cleaned vs. Signature Group)
# ═══════════════════════════════════════════════════════════════════════════
ORIGINAL_248_BANNED = {
    "monochrome", "signature", "greyscale", "blurry", "artist_name", "character_name",
    "cover", "twitter_username", "copyright_name", "dated", "comic", "cover_page",
    "blurry_background", "censored", "multiple_views", "english_text",
    "feet_out_of_frame", "traditional_media", "border", "watermark",
    "mosaic_censoring", "speech_bubble", "web_address", "doujin_cover",
    "patreon_username", r"card_\(medium\)", "convenient_censoring", "sketch",
    "text_focus", "bar_censor", "letterboxed", "white_border", "spot_color",
    "zoom_layer", "reference_sheet", r"painting_\(medium\)", r"dakimakura_\(medium\)",
    "spoken_heart", "out_of_frame", "realistic", "cropped_legs", "magazine_cover",
    r"watercolor_\(medium\)", "blurry_foreground", "novel_cover", "logo",
    "head_out_of_frame", "cropped_torso", "hair_censor", "character_profile",
    "foot_out_of_frame", "patreon_logo", r"calendar_\(medium\)", "content_rating",
    "black_border", "expressions", "outside_border", "company_name", "manga_cover",
    r"marker_\(medium\)", "thought_bubble", "spoken_question_mark", "extra_arms",
    "credits", "4koma", "spoken_ellipsis", "lineart", "barcode", "motion_lines",
    "credits_page", "2koma", "nude_cover", "copyright_notice", "korean_text",
    "out-of-frame_censoring", "weibo_username", "notice_lines", "silent_comic",
    "sample_watermark", "turnaround", "greyscale_with_colored_background",
    "spoken_exclamation_mark", "artist_logo", "chinese_text", "extra_eyes",
    "spoken_blush", "chibi_inset", "spoken_musical_note", "halftone",
    "emphasis_lines", "weibo_logo", "dvd_cover", "spoken_squiggle", "heart_censor",
    "split_screen", "motion_blur", "halftone_background", "steam_censor", "title",
    "twitter_logo", "qr_code", "soap_censor", "spoken_anger_vein",
    "chromatic_aberration", "sepia", "pillarboxed", "tail_censor", "3koma",
    "side-by-side", "multiple_4koma", "red_border", "fake_screenshot",
    "fake_magazine_cover", "fake_cover", "cover_image", "partially_colored",
    "deviantart_username", "wall_of_text", "spoken_sweatdrop",
    r"graphite_\(medium\)", "song_name", "fewer_digits", "stats", "reference_inset",
    "variations", "pixiv_id", r"poster_\(medium\)", "blank_speech_bubble",
    "split_theme", "glitch", "pink_border", "pointless_censoring", "chart",
    "extra_mouth", "text_background", "blue_border", "censored_nipples", "tegaki",
    "extra_faces", "oekaki", "box_art", "light_censor", "novelty_censor",
    "cropped_shoulders", "fake_phone_screenshot", "instagram_logo",
    r"tarot_\(medium\)", "fanbox_username", "gameplay_mechanics", "identity_censor",
    "spoken_interrobang", "ornate_border", "instagram_username", "character_signature",
    "expression_chart", "album_cover", "german_text", "bad_food",
    r"colored_pencil_\(medium\)", "spoken_character", "left-to-right_manga",
    "pixiv_logo", "engrish_text", "facebook_username", "gumroad_username",
    "spoken_food", "romaji_text", "age_comparison", "battery_indicator",
    "blur_censor", "film_grain", "group_name", "collage", "sound_effects",
    "text_messaging", "speed_lines", "spoken_object", "russian_text", "yellow_border",
    "round_image", "cursor", "photo_inset", "multiple_monochrome", "projected_inset",
    "colored_text", r"acrylic_paint_\(medium\)", "height_chart", "screentones",
    "wardrobe_error", "subtitled", "blank_censor", "faux_traditional_media",
    "brown_border", "character_censor", "pixiv_username", "jaggy_lines", "cyrillic",
    r"millipen_\(medium\)", "chat_log", "inset_border", "italian_text",
    "cropped_arms", "spoken_expression", "before_and_after", "like_and_retweet",
    r"pastel_\(medium\)", "photorealistic", "french_text", "timestamp",
    r"ink_\(medium\)", "thai_text", "grey_border", "health_bar", "pixelated",
    "cursive", "1koma", r"watercolor_pencil_\(medium\)", "dialogue_box",
    "simplified_chinese_text", "catchphrase", "mixed-language_text",
    "monochrome_background", "inset", "lyrics", "rounded_corners",
    "traditional_chinese_text", "user_interface", "bad_feet", "spanish_text",
    r"calligraphy_brush_\(medium\)", "bad_anatomy", "square_4koma",
    "tumblr_username", "deformed", "wrong_foot", "segmented_comic",
    "transparent_censoring", "vignetting", "comparison", "furigana", "sequential",
    "censored_text", "dithering", "heads-up_display", "long_neck", "artistic_error",
    "bad_perspective", r"ballpoint_pen_\(medium\)",
}

# Tags from ORIGINAL_248_BANNED that should NOT be banned (high-aesthetic false positives)
UNBAN_FALSE_POSITIVES = {
    # Depth-of-field & cinematic post-processing
    "blurry_background", "blurry_foreground", "chromatic_aberration",
    "vignetting", "film_grain", "motion_blur",
    # Normal anime framing
    "feet_out_of_frame", "foot_out_of_frame", "out_of_frame",
    "cropped_legs", "cropped_torso", "cropped_shoulders", "cropped_arms",
    # High-end painterly / semi-realistic anime styles
    r"painting_\(medium\)", r"watercolor_\(medium\)", "traditional_media",
    "faux_traditional_media", r"acrylic_paint_\(medium\)", r"pastel_\(medium\)",
    r"ink_\(medium\)", "realistic", "photorealistic",
    # Non-quality / harmless / normal SFW-ecchi composition tags
    "bad_food", "extra_arms", "extra_eyes", "extra_mouth", "extra_faces",
    "censored", "convenient_censoring", "hair_censor", "steam_censor",
    "soap_censor", "tail_censor", "light_censor", "heart_censor",
    "out-of-frame_censoring", "novelty_censor", "pointless_censoring",
    "transparent_censoring", "character_censor", "identity_censor",
    "censored_nipples", "monochrome_background",
}

# Signature / corner-text tags: audited separately so you can see exact survival impact
SIGNATURE_TAGS = {
    "signature", "artist_name", "dated", "twitter_username",
}

# Cleaned banlist (keeps signature tags out of hard ban first, tested both ways!)
CLEANED_BANNED_ALLOW_SIG = ORIGINAL_248_BANNED - UNBAN_FALSE_POSITIVES - SIGNATURE_TAGS
CLEANED_BANNED_NO_SIG    = ORIGINAL_248_BANNED - UNBAN_FALSE_POSITIVES

# Diversity audit tag groups
DIVERSITY_GROUPS = {
    "1girl":             {"1girl"},
    "1boy":              {"1boy"},
    "2girls+":           {"2girls", "3girls", "multiple_girls"},
    "no_humans":         {"no_humans"},
    "simple_bg":         {"simple_background", "white_background"},
    "scenery":           {"scenery"},
    "outdoors":          {"outdoors"},
    "indoors":           {"indoors"},
    "full_body":         {"full_body"},
    "upper_body":        {"upper_body"},
    "cowboy_shot":       {"cowboy_shot"},
    "portrait/closeup":  {"portrait", "close-up"},
    "painterly":         {r"painting_\(medium\)", r"watercolor_\(medium\)",
                          "traditional_media", "faux_traditional_media"},
    "dof_blurry_bg":     {"blurry_background", "blurry_foreground"},
    "has_signature_tag": SIGNATURE_TAGS,
}


def normalize_tag_list(caption: str) -> list[str]:
    """Exact normalization matching train.py::_caption_to_id_list."""
    raw = [t.strip().lower().replace(" ", "_") for t in caption.split(",") if t.strip()]
    seen, uniq = set(), []
    for t in raw:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def gpu_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════
# HF PARALLEL RANGE DOWNLOADER & SHARD SAMPLER
# ═══════════════════════════════════════════════════════════════════════════
def _resolve_cdn_url(repo_id: str, filename: str, repo_type="dataset", token=None):
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type=repo_type)
    meta = get_hf_file_metadata(url, token=token)
    return meta.location, meta.size


def _download_range(cdn_url: str, start: int, end: int, dest_path: str, idx: int):
    headers = {"Range": f"bytes={start}-{end - 1}"}
    for attempt in range(4):
        try:
            r = requests.get(cdn_url, headers=headers, timeout=120, stream=True)
            r.raise_for_status()
            part = dest_path + f".part{idx}"
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            return part
        except Exception:
            if attempt == 3:
                raise
            import time
            time.sleep(2 ** attempt)


def download_hf_file_fast(repo_id: str, filename: str, local_dir: str,
                          repo_type="dataset", token=None) -> str:
    local_path = os.path.join(local_dir, filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return local_path

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    cdn_url, total_size = _resolve_cdn_url(repo_id, filename, repo_type, token)
    if total_size < HF_CHUNK_SIZE * 2:
        r = requests.get(cdn_url, timeout=120, stream=True)
        r.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        return local_path

    ranges = [
        (start, min(start + HF_CHUNK_SIZE, total_size), i)
        for i, start in enumerate(range(0, total_size, HF_CHUNK_SIZE))
    ]
    parts = []
    with ThreadPoolExecutor(max_workers=HF_RANGE_WORKERS) as ex:
        futs = {
            ex.submit(_download_range, cdn_url, s, e, local_path, i): i
            for s, e, i in ranges
        }
        for fut in tqdm(as_completed(futs), total=len(futs),
                        desc=f"    dl {os.path.basename(filename)}", leave=False):
            parts.append(fut.result())

    parts.sort(key=lambda p: int(p.split(".part")[-1]))
    with open(local_path, "wb") as out_f:
        for p in parts:
            with open(p, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
            os.remove(p)

    actual = os.path.getsize(local_path)
    if actual != total_size:
        raise IOError(f"Size mismatch {filename}: {actual} != {total_size}")
    return local_path


def scan_remote_shards_by_bucket(repo_id: str, token=None) -> dict[int, list[tuple[int, str, str]]]:
    api = HfApi(token=token)
    files = set(api.list_repo_files(repo_id, repo_type="dataset"))
    by_bucket: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for f in sorted(files):
        base = os.path.basename(f)
        if not (base.endswith(".mmap") and base.startswith("latent_bucket_")):
            continue
        bin_f = f[:-5] + ".bin"
        if bin_f not in files:
            continue
        parts = base[:-5].split("_")
        try:
            b, sid = int(parts[2]), int(parts[4])
        except (IndexError, ValueError):
            continue
        if b in BUCKET_DIMS:
            by_bucket[b].append((sid, bin_f, f))
    return dict(by_bucket)


def sample_one_shard_per_bucket(
    repo_id: str,
    samples_per_bucket: int,
    tmp_dir: str,
    seed: int,
    token=None,
    buckets=(0, 1, 2, 3, 4),
):
    """
    Randomly picks 1 non-empty shard per bucket, downloads it, extracts
    `samples_per_bucket` random raw bfloat16 latents + ENTRY_FMT metadata,
    then immediately deletes the 6.45 GB .bin/.mmap to save disk space.
    """
    rng = random.Random(seed)
    by_bucket = scan_remote_shards_by_bucket(repo_id, token=token)
    sampled = {}        # bucket -> dict(shard_key, indices, latents_bf16, field4_vals, field5_vals)
    chosen_shards = {}

    print("\n" + "=" * 78)
    print("STEP 0: SAMPLING 1 RANDOM NON-EMPTY SHARD PER BUCKET")
    print("=" * 78)

    for b in buckets:
        cands = list(by_bucket.get(b, []))
        if not cands:
            print(f"  ⚠️ No shards found for bucket {b}, skipping.")
            continue
        rng.shuffle(cands)

        W, H = BUCKET_DIMS[b]
        lh, lw = H // SPATIAL_COMPRESSION, W // SPATIAL_COMPRESSION
        expected_bytes = LATENT_CHANNELS * lh * lw * 2

        picked = None
        for sid, bin_ref, mmap_ref in cands:
            mmap_path = download_hf_file_fast(repo_id, mmap_ref, tmp_dir, token=token)
            n_entries = os.path.getsize(mmap_path) // ENTRY_SIZE
            if n_entries < samples_per_bucket:
                print(f"  ⚠️ bucket_{b}_shard_{sid:04d} has only {n_entries} entries (< {samples_per_bucket}); trying another...")
                try:
                    os.remove(mmap_path)
                except OSError:
                    pass
                continue
            picked = (sid, bin_ref, mmap_ref, mmap_path, n_entries)
            break

        if picked is None:
            raise RuntimeError(f"Could not find a shard with >= {samples_per_bucket} entries for bucket {b}")

        sid, bin_ref, mmap_ref, mmap_path, n_entries = picked
        shard_key = f"bucket_{b}_shard_{sid:04d}"
        chosen_shards[b] = shard_key
        print(f"  [b{b}] Selected {shard_key} ({n_entries:,} entries @ {W}x{H}) — downloading .bin...")

        bin_path = download_hf_file_fast(repo_id, bin_ref, tmp_dir, token=token)

        # Sample sorted random indices for fast sequential disk reads
        idxs = sorted(rng.sample(range(n_entries), samples_per_bucket))
        latents = torch.empty((len(idxs), LATENT_CHANNELS, lh, lw), dtype=torch.bfloat16)
        f4_vals, f5_vals, wh_set = [], [], set()

        mm = np.memmap(mmap_path, dtype=np.uint8, mode="r", shape=(os.path.getsize(mmap_path),))
        with open(bin_path, "rb") as fb:
            for k, li in enumerate(idxs):
                raw = mm[li * ENTRY_SIZE:(li + 1) * ENTRY_SIZE].tobytes()
                off, ln, w_e, h_e, f4, f5 = struct.unpack(ENTRY_FMT, raw)
                f4_vals.append(f4)
                f5_vals.append(f5)
                wh_set.add((w_e, h_e))
                fb.seek(off)
                payload = fb.read(ln)
                if len(payload) != expected_bytes:
                    raise IOError(f"Payload length mismatch in {shard_key}[{li}]: {len(payload)} != {expected_bytes}")
                arr = np.frombuffer(payload, dtype=np.uint16).copy()
                latents[k] = torch.from_numpy(arr).view(torch.bfloat16).view(LATENT_CHANNELS, lh, lw)
        del mm

        # Immediately delete the massive shard to keep Colab disk clean
        for p in (bin_path, mmap_path):
            try:
                os.remove(p)
            except OSError:
                pass

        # Report ENTRY_FMT trailing fields inspection
        print(f"       ✓ extracted {len(idxs)} latents | mmap (w,h)={wh_set} | "
              f"field4(uint8) unique={len(set(f4_vals))} sample={f4_vals[:4]} | "
              f"field5(uint32) unique={len(set(f5_vals))}/{len(f5_vals)} sample={f5_vals[:4]}")

        sampled[b] = {
            "shard_key": shard_key,
            "indices": idxs,
            "latents_bf16": latents,
            "field4": f4_vals,
            "field5": f5_vals,
        }

    return sampled, chosen_shards


# ═══════════════════════════════════════════════════════════════════════════
# DECODING (TAEF1 & OPTIONAL FULL FLUX VAE)
# ═══════════════════════════════════════════════════════════════════════════
@torch.inference_mode()
def decode_all_with_taef1(sampled: dict, imgs_dir: Path, device: str, batch_size: int = 16):
    """Decodes all sampled latents with TAEF1 and saves PNGs to imgs_dir."""
    from diffusers import AutoencoderTiny
    print("\n" + "=" * 78)
    print("STEP 1: DECODING ALL SAMPLED LATENTS WITH TAEF1")
    print("=" * 78)

    vae = AutoencoderTiny.from_pretrained(
        "madebyollin/taef1", torch_dtype=torch.float16
    ).to(device, memory_format=torch.channels_last).eval()
    vae.requires_grad_(False)

    imgs_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for b, info in sorted(sampled.items()):
        lat = info["latents_bf16"]
        idxs = info["indices"]
        shard_key = info["shard_key"]
        N = lat.shape[0]

        for s0 in tqdm(range(0, N, batch_size), desc=f"  TAEF1 b{b}", leave=False):
            s1 = min(s0 + batch_size, N)
            z = lat[s0:s1].to(device, dtype=torch.float16)
            z = (z - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR).to(memory_format=torch.channels_last)
            dec = vae.decode(z).sample
            dec = (dec / 2.0 + 0.5).clamp_(0.0, 1.0)
            arr = (dec.permute(0, 2, 3, 1) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

            for k in range(s1 - s0):
                li = idxs[s0 + k]
                uid = f"b{b}_{shard_key}_{li:06d}"
                p = imgs_dir / f"{uid}.png"
                Image.fromarray(arr[k]).save(p, compress_level=1)
                records.append({
                    "uid": uid,
                    "bucket": b,
                    "shard": shard_key,
                    "idx": int(li),
                    "local_pos": s0 + k,
                    "img_path": str(p),
                    "field4": int(info["field4"][s0 + k]),
                    "field5": int(info["field5"][s0 + k]),
                })

    del vae
    gpu_cleanup()
    print(f"  ✓ Decoded & saved {len(records):,} TAEF1 images to {imgs_dir}")
    return records


@torch.inference_mode()
def decode_subset_with_full_flux_vae(
    subset_records: list[dict],
    sampled: dict,
    out_dir: Path,
    flux_vae_repo: str,
    device: str,
    token=None,
    batch_size: int = 4,
):
    """
    Decodes a small balanced subset with the FULL FLUX.1 AutoencoderKL
    to measure TAEF1 vs. Full-VAE rank correlation (Test 3).
    """
    from diffusers import AutoencoderKL

    vae = None
    load_err = None
    for kwargs in [
        {"subfolder": "vae", "torch_dtype": torch.bfloat16, "token": token},
        {"torch_dtype": torch.bfloat16, "token": token},
    ]:
        try:
            vae = AutoencoderKL.from_pretrained(flux_vae_repo, **kwargs).to(device).eval()
            vae.requires_grad_(False)
            break
        except Exception as e:
            load_err = e

    if vae is None:
        print(f"  ⚠️ Skipping Test 3 (Full FLUX VAE unavailable from '{flux_vae_repo}'): {load_err}")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    # Group by bucket so shapes match for batching
    by_b = defaultdict(list)
    for r in subset_records:
        by_b[r["bucket"]].append(r)

    flux_paths = {}
    for b, recs in sorted(by_b.items()):
        lat_all = sampled[b]["latents_bf16"]
        for s0 in tqdm(range(0, len(recs), batch_size), desc=f"  FLUX-VAE b{b}", leave=False):
            chunk = recs[s0:s0 + batch_size]
            pos = [r["local_pos"] for r in chunk]
            z = lat_all[pos].to(device, dtype=torch.bfloat16)
            # Invert your exact FLUX latent encoding:
            # In train.py / caption_latents.py, latents were saved as:
            #   z_saved = (z_raw - shift) * scale  OR  z_saved = z_raw * scale + shift*scale?
            # Look at train.py line 582 & caption_latents.py line 305:
            #   TAEF1 expects: z_taef1 = z_saved - FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR
            # And official FLUX AutoencoderKL expects:
            #   z_kl = z_saved / FLUX_SCALING_FACTOR + FLUX_SHIFT_FACTOR  if saved scaled,
            #   Wait: TAEF1 takes unscaled latents divided by nothing? NO!
            #   TAEF1 takes (z_kl - shift) * scale = scaled latents!
            #   Since TAEF1 received (z_saved - shift * scale), z_saved = z_kl * scale!
            #   Therefore z_kl = z_saved / FLUX_SCALING_FACTOR!
            # Let's verify using the exact shift/scaling stored in vae.config:
            sf = getattr(vae.config, "scaling_factor", FLUX_SCALING_FACTOR)
            z_kl = z / sf
            dec = vae.decode(z_kl).sample.float()
            dec = (dec / 2.0 + 0.5).clamp_(0.0, 1.0)
            arr = (dec.permute(0, 2, 3, 1) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            for k, r in enumerate(chunk):
                p = out_dir / f"{r['uid']}_flux.png"
                Image.fromarray(arr[k]).save(p, compress_level=1)
                flux_paths[r["uid"]] = str(p)

    del vae
    gpu_cleanup()
    return flux_paths


# ═══════════════════════════════════════════════════════════════════════════
# WD14 SWINV2 V3 TAGGER (Exact Constant-Folded + SDPA from caption_latents.py)
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def optimize_swinv2_for_inference(model):
    max_log = math.log(1.0 / 0.01)
    patched = 0
    for m in model.modules():
        if m.__class__.__name__ == "WindowAttention" and hasattr(m, "cpb_mlp"):
            w_dtype = m.qkv.weight.dtype
            if getattr(m, "q_bias", None) is not None:
                k_bias = getattr(m, "k_bias", None)
                if k_bias is None:
                    k_bias = torch.zeros_like(m.v_bias)
                qkv_bias = torch.cat((m.q_bias, k_bias, m.v_bias)).to(w_dtype)
                m.qkv.bias = torch.nn.Parameter(qkv_bias, requires_grad=False)
                m.q_bias = None

            ls = torch.clamp(m.logit_scale.float(), max=max_log).exp().to(w_dtype)
            m.register_buffer("cached_logit_scale", ls.view(1, m.num_heads, 1, 1).contiguous(), persistent=False)

            N = m.window_size[0] * m.window_size[1]
            rpb_table = m.cpb_mlp(m.relative_coords_table).view(-1, m.num_heads)
            rpb = rpb_table[m.relative_position_index.view(-1)].view(N, N, -1)
            rpb = rpb.permute(2, 0, 1).contiguous()
            rpb = (16.0 * torch.sigmoid(rpb.float())).to(w_dtype)
            m.register_buffer("cached_rpb", rpb.unsqueeze(0).contiguous(), persistent=False)
            m.cached_masked_rpb = None

            def _fast_forward(self, x, mask=None):
                B_, N_tok, C = x.shape
                head_dim = C // self.num_heads
                qkv = self.qkv(x).reshape(B_, N_tok, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q = F.normalize(q, dim=-1) * self.cached_logit_scale
                k = F.normalize(k, dim=-1)
                if mask is None:
                    x = F.scaled_dot_product_attention(q, k, v, attn_mask=self.cached_rpb, scale=1.0)
                else:
                    num_win = mask.shape[0]
                    if self.cached_masked_rpb is None:
                        comb = self.cached_rpb + mask.to(q.dtype).unsqueeze(1)
                        self.cached_masked_rpb = comb.unsqueeze(0).contiguous()
                    attn = (q @ k.transpose(-2, -1)).view(-1, num_win, self.num_heads, N_tok, N_tok)
                    attn = attn + self.cached_masked_rpb
                    attn = attn.view(B_, self.num_heads, N_tok, N_tok).softmax(dim=-1)
                    x = attn @ v
                x = x.transpose(1, 2).reshape(B_, N_tok, C)
                return self.proj(x)

            m.forward = types.MethodType(_fast_forward, m)
            patched += 1
    return patched


@torch.inference_mode()
def run_wd14_tagging(records: list[dict], device: str, batch_size: int = 32):
    import timm

    print("\n" + "=" * 78)
    print("STEP 2: TAGGING ALL SAMPLED IMAGES WITH WD14 SWINV2 V3")
    print("=" * 78)

    model = timm.create_model("hf-hub:" + WD14_REPO)
    sd = timm.models.load_state_dict_from_hf(WD14_REPO)
    model.load_state_dict(sd)
    model = model.to(device).half().eval()
    model.requires_grad_(False)
    optimize_swinv2_for_inference(model)

    csv_path = hf_hub_download(repo_id=WD14_REPO, filename="selected_tags.csv")
    df_tags = pd.read_csv(csv_path, usecols=["name", "category"])
    label_names = df_tags["name"].tolist()
    general_idx = list(np.where(df_tags["category"] == 0)[0])
    char_idx    = list(np.where(df_tags["category"] == 4)[0])

    escaped = np.array([
        t.replace("_", " ").replace("(", r"\(").replace(")", r"\)")
        for t in label_names
    ], dtype=object)
    active_idx = np.array(general_idx + char_idx, dtype=np.int64)
    active_labels = escaped[active_idx]
    thresh_vec = np.array(
        [GENERAL_THRESHOLD] * len(general_idx) + [CHARACTER_THRESHOLD] * len(char_idx),
        dtype=np.float32,
    )

    # Group by bucket so tensor stacking works cleanly without PIL padding overhead
    by_b = defaultdict(list)
    for r in records:
        by_b[r["bucket"]].append(r)

    for b, recs in sorted(by_b.items()):
        for s0 in tqdm(range(0, len(recs), batch_size), desc=f"  WD14 b{b}", leave=False):
            chunk = recs[s0:s0 + batch_size]
            np_imgs = np.stack([np.asarray(Image.open(r["img_path"]).convert("RGB")) for r in chunk], axis=0)
            x = torch.from_numpy(np_imgs).to(device).permute(0, 3, 1, 2).float().div_(255.0)
            _, _, H, W = x.shape
            if H != W:
                px = max(H, W)
                pl = (px - W) // 2; pr = px - W - pl
                pt = (px - H) // 2; pb = px - H - pt
                x = F.pad(x, (pl, pr, pt, pb), mode="constant", value=1.0)
            x = F.interpolate(x, size=(448, 448), mode="bicubic", align_corners=False, antialias=True)
            x = x.clamp_(0.0, 1.0).mul_(2.0).sub_(1.0)
            x = x[:, [2, 1, 0], :, :].contiguous().half()

            probs = torch.sigmoid(model(x).float()).cpu().numpy()
            masks = probs[:, active_idx] > thresh_vec
            for k, r in enumerate(chunk):
                cap = ", ".join(active_labels[masks[k]])
                r["caption"] = cap
                r["tags_norm"] = normalize_tag_list(cap)

    del model
    gpu_cleanup()
    print(f"  ✓ Tagged {len(records):,} images.")


# ═══════════════════════════════════════════════════════════════════════════
# AESTHETIC SCORERS (Each runs cleanly, then unloads to keep VRAM < 4 GB)
# ═══════════════════════════════════════════════════════════════════════════
def _score_waifu_scorer_model(img_paths: list[str], device: str,
                              hf_repo: str | None = None,
                              batch_size: int = 32) -> np.ndarray:
    """
    Runs `waifu-scorer` (default = v3; optionally loads v4-beta weights from HF).
    Uses signature inspection so it works across waifu-scorer versions.
    """
    from waifu_scorer.predict import WaifuScorer

    sig = inspect.signature(WaifuScorer.__init__)
    kwargs = {}
    if "device" in sig.parameters:
        kwargs["device"] = device

    if hf_repo is not None:
        w_path = hf_hub_download(repo_id=hf_repo, filename="model.safetensors")
        for key in ("model_path", "model", "weights_path", "ckpt_path"):
            if key in sig.parameters:
                kwargs[key] = w_path
                break
        else:
            # Fallback: construct default then load safetensors into scorer's mlp
            pass
    else:
        w_path = None

    scorer = WaifuScorer(**kwargs)

    # If custom weights were requested but __init__ didn't accept a path kwarg,
    # load the safetensors directly into the underlying MLP module.
    if w_path is not None and not any(k in kwargs for k in ("model_path", "model", "weights_path", "ckpt_path")):
        from safetensors.torch import load_file
        sd = load_file(w_path)
        for attr in ("mlp", "head", "model", "predictor"):
            mod = getattr(scorer, attr, None)
            if isinstance(mod, torch.nn.Module):
                try:
                    mod.load_state_dict(sd, strict=True)
                    break
                except Exception:
                    pass

    scores = []
    for s0 in tqdm(range(0, len(img_paths), batch_size),
                   desc=f"  {hf_repo or 'waifu-v3'}", leave=False):
        chunk = img_paths[s0:s0 + batch_size]
        pils = [Image.open(p).convert("RGB") for p in chunk]
        try:
            out = scorer(pils)
        except Exception:
            out = scorer(chunk)
        if isinstance(out, torch.Tensor):
            out = out.detach().cpu().numpy().reshape(-1).tolist()
        elif isinstance(out, (float, int)):
            out = [float(out)]
        scores.extend([float(v) for v in out])

    del scorer
    gpu_cleanup()
    return np.array(scores, dtype=np.float32)


@torch.inference_mode()
def _score_cafe_aesthetic(img_paths: list[str], device: str, batch_size: int = 32) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    repo = "cafeai/cafe_aesthetic"
    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForImageClassification.from_pretrained(repo).to(device).half().eval()

    # Locate exact index of the "aesthetic" label
    aes_idx = None
    for k, v in model.config.id2label.items():
        if str(v).lower() == "aesthetic":
            aes_idx = int(k)
            break
    if aes_idx is None:
        aes_idx = 0

    scores = []
    for s0 in tqdm(range(0, len(img_paths), batch_size), desc="  cafe_aesthetic", leave=False):
        pils = [Image.open(p).convert("RGB") for p in img_paths[s0:s0 + batch_size]]
        inputs = proc(images=pils, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, dtype=torch.float16)
        logits = model(pixel_values=pixel_values).logits.float()
        probs = F.softmax(logits, dim=-1)[:, aes_idx].cpu().numpy()
        scores.extend(probs.tolist())

    del model, proc
    gpu_cleanup()
    return np.array(scores, dtype=np.float32)


def _score_dbaesthetic(img_paths: list[str]) -> np.ndarray:
    from imgutils.metrics import anime_dbaesthetic

    scores = []
    for p in tqdm(img_paths, desc="  anime_dbaesthetic", leave=False):
        res = anime_dbaesthetic(p)
        if isinstance(res, tuple):
            # Default fmt=('label', 'percentile') -> res[1] is percentile in [0, 1]
            scores.append(float(res[1]))
        elif isinstance(res, dict):
            scores.append(float(res.get("percentile", res.get("score", 0.0))))
        else:
            scores.append(float(res))
    gpu_cleanup()
    return np.array(scores, dtype=np.float32)


def _score_nafcsd(img_paths: list[str], cache_dir: str, batch_size: int = 16):
    """
    Loads ricecake/anime-aesthetic-nafcsd (SigLIP2-naflex + CSD + watermark probe).
    Returns (aesthetic_scores, watermark_logits, watermark_flags).
    """
    repo_dir = os.path.join(cache_dir, "nafcsd_repo")
    snapshot_download(repo_id="ricecake/anime-aesthetic-nafcsd", local_dir=repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    cwd_backup = os.getcwd()
    try:
        os.chdir(repo_dir)
        from scorer import Scorer
        try:
            s = Scorer(precision="fp16")
        except TypeError:
            s = Scorer()

        aes, wm_logit, wm_flag = [], [], []
        for s0 in tqdm(range(0, len(img_paths), batch_size), desc="  nafcsd", leave=False):
            chunk = img_paths[s0:s0 + batch_size]
            out = s.score(chunk)
            for item in out:
                aes.append(float(item["aesthetic"]))
                wm_logit.append(float(item.get("watermark_logit", 0.0)))
                wm_flag.append(bool(item.get("watermark", False)))
        del s
    finally:
        os.chdir(cwd_backup)
        gpu_cleanup()

    return (
        np.array(aes, dtype=np.float32),
        np.array(wm_logit, dtype=np.float32),
        np.array(wm_flag, dtype=bool),
    )


def run_all_scorers(img_paths: list[str], device: str, cache_dir: str,
                    enable_nafcsd: bool = True, batch_size: int = 32):
    """
    Runs all aesthetic scorers sequentially with resilient per-model error handling.
    Returns dict: {scorer_name: np.ndarray}, plus optional watermark arrays.
    """
    results = {}
    extra = {}

    # 1. waifu-scorer-v3
    try:
        print("  ▶ Running waifu_v3 (Eugeoter/waifu-scorer-v3)...")
        results["waifu_v3"] = _score_waifu_scorer_model(img_paths, device, None, batch_size)
        print(f"    ✓ waifu_v3: mean={results['waifu_v3'].mean():.3f}, std={results['waifu_v3'].std():.3f}")
    except Exception as e:
        print(f"    ⚠️ waifu_v3 failed: {e}")

    # 2. waifu-scorer-v4-beta
    try:
        print("  ▶ Running waifu_v4 (Eugeoter/waifu-scorer-v4-beta)...")
        results["waifu_v4"] = _score_waifu_scorer_model(
            img_paths, device, "Eugeoter/waifu-scorer-v4-beta", batch_size
        )
        # Sanity check: ensure v4 actually loaded distinct weights from v3
        if "waifu_v3" in results and np.allclose(results["waifu_v3"], results["waifu_v4"], atol=1e-5):
            print("    ⚠️ waifu_v4 produced identical outputs to waifu_v3 (custom weight arg unsupported); dropping duplicate.")
            del results["waifu_v4"]
        else:
            print(f"    ✓ waifu_v4: mean={results['waifu_v4'].mean():.3f}, std={results['waifu_v4'].std():.3f}")
    except Exception as e:
        print(f"    ⚠️ waifu_v4 failed: {e}")

    # 3. cafeai/cafe_aesthetic
    try:
        print("  ▶ Running cafe (cafeai/cafe_aesthetic)...")
        results["cafe"] = _score_cafe_aesthetic(img_paths, device, batch_size)
        print(f"    ✓ cafe: mean={results['cafe'].mean():.3f}, pct>=0.50={(results['cafe']>=0.5).mean()*100:.1f}%")
    except Exception as e:
        print(f"    ⚠️ cafe failed: {e}")

    # 4. deepghs anime_dbaesthetic
    try:
        print("  ▶ Running dbaes (dghs-imgutils anime_dbaesthetic)...")
        results["dbaes"] = _score_dbaesthetic(img_paths)
        print(f"    ✓ dbaes: mean={results['dbaes'].mean():.3f}, std={results['dbaes'].std():.3f}")
    except Exception as e:
        print(f"    ⚠️ dbaes failed: {e}")

    # 5. ricecake/anime-aesthetic-nafcsd
    if enable_nafcsd:
        try:
            print("  ▶ Running nafcsd (ricecake/anime-aesthetic-nafcsd)...")
            aes, wm_l, wm_f = _score_nafcsd(img_paths, cache_dir, batch_size=max(8, batch_size // 2))
            results["nafcsd"] = aes
            extra["nafcsd_wm_logit"] = wm_l
            extra["nafcsd_wm_flag"] = wm_f
            print(f"    ✓ nafcsd: mean={aes.mean():.3f}, std={aes.std():.3f}, watermark_flagged={wm_f.mean()*100:.1f}%")
        except Exception as e:
            print(f"    ⚠️ nafcsd skipped (usually needs transformers>=4.49 for SigLIP2-naflex): {e}")

    return results, extra


# ═══════════════════════════════════════════════════════════════════════════
# ENSEMBLES & RANK UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def per_bucket_percentiles(values: np.ndarray, buckets: np.ndarray) -> np.ndarray:
    """Computes within-bucket percentile ranks in [0, 1]."""
    out = np.zeros_like(values, dtype=np.float32)
    for b in np.unique(buckets):
        m = buckets == b
        v = values[m]
        if len(v) <= 1:
            out[m] = 1.0
            continue
        order = np.argsort(v)
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, len(v), dtype=np.float32)
        out[m] = ranks
    return out


def build_ensembles(scores: dict[str, np.ndarray], extra: dict, buckets: np.ndarray):
    """
    Builds two complementary per-bucket ensembles:
      - ens_mean : weighted average of per-bucket rank percentiles across
                   continuous ranking scorers, with cafe < 0.50 veto penalty.
      - ens_min  : Neta-Lumina intersection strategy — min(rank_A, rank_B) across
                   two orthogonal backbones (e.g., CLIP waifu + SigLIP2 nafcsd
                   or SwinV2 dbaes), with cafe < 0.50 veto penalty.
    """
    rank_scorers = [k for k in ("waifu_v3", "waifu_v4", "dbaes", "nafcsd") if k in scores]
    if len(rank_scorers) < 2:
        return {}

    pcts = {k: per_bucket_percentiles(scores[k], buckets) for k in rank_scorers}

    # Soft veto mask: penalize cafe < 0.50 or nafcsd watermark flag
    veto = np.zeros(len(buckets), dtype=np.float32)
    if "cafe" in scores:
        veto += (scores["cafe"] < 0.50).astype(np.float32) * 0.50
    if "nafcsd_wm_flag" in extra:
        veto += extra["nafcsd_wm_flag"].astype(np.float32) * 0.25

    ens = {}
    # Mean rank ensemble (give equal weight per backbone family so v3+v4 don't double-count CLIP)
    weights = {}
    has_both_waifu = ("waifu_v3" in pcts) and ("waifu_v4" in pcts)
    for k in rank_scorers:
        weights[k] = 0.5 if (has_both_waifu and k in ("waifu_v3", "waifu_v4")) else 1.0
    w_sum = sum(weights.values())
    mean_rank = sum(pcts[k] * (weights[k] / w_sum) for k in rank_scorers) - veto
    ens["ens_mean"] = mean_rank.astype(np.float32)

    # Intersection ensemble (Neta-Lumina style: pick two most orthogonal backbones)
    best_clip = "waifu_v4" if "waifu_v4" in pcts else ("waifu_v3" if "waifu_v3" in pcts else None)
    best_other = "nafcsd" if "nafcsd" in pcts else ("dbaes" if "dbaes" in pcts else None)
    if best_clip and best_other:
        ens["ens_intersect"] = (np.minimum(pcts[best_clip], pcts[best_other]) - veto).astype(np.float32)

    return ens


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION: CRISP ASPECT-PRESERVING CONTACT SHEETS
# ═══════════════════════════════════════════════════════════════════════════
def _load_font(size: int = 13):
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


def make_contact_sheet(
    items: list[tuple[str, str]],  # list of (img_path, label_text)
    out_path: Path,
    cols: int = 5,
    tile_max_side: int = 260,
    title: str | None = None,
):
    """
    Renders an aspect-ratio-preserving contact sheet with dark header strips
    showing exact score/bucket/idx on each tile.
    """
    if not items:
        return None

    rows = math.ceil(len(items) / cols)
    pad = 8
    header_h = 22
    title_h = 34 if title else 0

    # Determine uniform cell (cw, ch) that preserves aspect ratio of tiles
    first = Image.open(items[0][0])
    fw, fh = first.size
    all_same = True
    for p, _ in items[1:min(len(items), 10)]:
        if Image.open(p).size != (fw, fh):
            all_same = False
            break

    if all_same:
        scale = tile_max_side / max(fw, fh)
        cw, ch = max(64, int(round(fw * scale))), max(64, int(round(fh * scale)))
    else:
        cw, ch = tile_max_side, tile_max_side

    cell_h = ch + header_h
    W_tot = pad + cols * (cw + pad)
    H_tot = title_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (W_tot, H_tot), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    font_sm = _load_font(12)
    font_lg = _load_font(16)

    if title:
        draw.rectangle([0, 0, W_tot, title_h], fill=(32, 36, 44))
        draw.text((10, 8), title, fill=(240, 244, 250), font=font_lg)

    for i, (img_path, label) in enumerate(items):
        r, c = divmod(i, cols)
        x0 = pad + c * (cw + pad)
        y0 = title_h + pad + r * (cell_h + pad)

        # Header bar
        draw.rectangle([x0, y0, x0 + cw, y0 + header_h], fill=(38, 42, 52))
        draw.text((x0 + 4, y0 + 4), label[:36], fill=(235, 240, 248), font=font_sm)

        # Aspect-preserving thumbnail centered in (cw, ch)
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        ox = x0 + (cw - im.width) // 2
        oy = y0 + header_h + (ch - im.height) // 2
        draw.rectangle([x0, y0 + header_h, x0 + cw, y0 + cell_h], fill=(12, 13, 16))
        canvas.paste(im, (ox, oy))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return str(out_path)


# ═══════════════════════════════════════════════════════════════════════════
# HTML REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════
def build_html_report(
    out_dir: Path,
    meta: dict,
    filter_table_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    diversity_dfs: dict[str, pd.DataFrame],
    flux_corr_rows: list[dict],
    gallery_sections: list[tuple[str, list[tuple[str, str]]]],
):
    """Creates a clean, self-contained HTML report linking relative PNG sheets."""
    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           background: #101216; color: #e6ebf2; margin: 0; padding: 24px 32px; line-height: 1.5; }
    h1, h2, h3 { color: #ffffff; border-bottom: 1px solid #2a303c; padding-bottom: 6px; }
    .meta { background: #181c24; padding: 14px 18px; border-radius: 8px; margin-bottom: 20px; font-size: 14px; }
    table { border-collapse: collapse; margin: 14px 0 24px 0; font-size: 13px; background: #161a22; }
    th, td { border: 1px solid #2b3240; padding: 6px 10px; text-align: right; }
    th { background: #202633; color: #d8e2f0; }
    td:first-child, th:first-child { text-align: left; font-weight: 600; }
    .warn { color: #ff8a80; font-weight: 700; }
    .ok   { color: #80e27e; font-weight: 600; }
    .grid { display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 28px; }
    .card { background: #181c24; border: 1px solid #2a303c; border-radius: 8px; padding: 10px; max-width: 100%; }
    .card h4 { margin: 0 0 8px 0; font-size: 14px; color: #cbd6e6; }
    .card img { max-width: 100%; height: auto; border-radius: 4px; display: block; }
    """
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>Aesthetic & 5-Bucket Audit Report</title><style>{css}</style></head><body>",
        "<h1>Aesthetic Scorer & 5-Bucket Data Audit Report</h1>",
        "<div class='meta'>",
        f"<b>Dataset:</b> {html.escape(meta['hf_repo'])} &nbsp;|&nbsp; "
        f"<b>Seed:</b> {meta['seed']} &nbsp;|&nbsp; "
        f"<b>Total Raw Sampled:</b> {meta['n_raw']:,} &nbsp;|&nbsp; "
        f"<b>Tag-Clean Survivors:</b> {meta['n_clean']:,} ({100*meta['n_clean']/max(1,meta['n_raw']):.1f}%)<br>",
        f"<b>Selected Shards:</b> {html.escape(json.dumps(meta['chosen_shards']))}<br>",
        f"<b>Active Scorers:</b> {html.escape(', '.join(meta['scorers']))}",
        "</div>",
    ]

    parts.append("<h2>1. Tag Banlist A/B Audit (Original 248 vs. Cleaned vs. No-Signature)</h2>")
    parts.append(filter_table_df.to_html(index=False, escape=False))

    parts.append("<h2>2. Inter-Scorer Spearman Rank Correlation Matrix</h2>")
    parts.append(corr_df.round(3).to_html(escape=False))

    if flux_corr_rows:
        parts.append("<h2>3. Test 3 — TAEF1 vs. Full FLUX.1 VAE Fidelity Audit</h2>")
        parts.append(pd.DataFrame(flux_corr_rows).to_html(index=False, escape=False))
    else:
        parts.append("<h2>3. Test 3 — TAEF1 vs. Full FLUX.1 VAE Fidelity Audit</h2>")
        parts.append("<p><i>Skipped (no accessible full FLUX VAE token/repo passed).</i></p>")

    parts.append("<h2>4. Test 4 — Subject & Style Diversity Retention in Top 15% (Per-Bucket Cutoff)</h2>")
    parts.append("<p>Values show <b>Retention Ratio = (% in Top 15%) / (% in Tag-Clean Pool)</b>. "
                 "1.00× = perfectly neutral; <span class='warn'>&lt; 0.55×</span> = scorer is starving this category!</p>")
    for sname, df_div in diversity_dfs.items():
        parts.append(f"<h3>Scorer: {html.escape(sname)}</h3>")
        parts.append(df_div.to_html(index=False, escape=False))

    parts.append("<h2>5. Visual Contact Sheets & Disagreement Grids</h2>")
    for sec_title, cards in gallery_sections:
        parts.append(f"<h3>{html.escape(sec_title)}</h3><div class='grid'>")
        for caption, rel_path in cards:
            parts.append(
                f"<div class='card'><h4>{html.escape(caption)}</h4>"
                f"<a href='{html.escape(rel_path)}' target='_blank'>"
                f"<img src='{html.escape(rel_path)}' loading='lazy'></a></div>"
            )
        parts.append("</div>")

    parts.append("</body></html>")
    report_path = out_dir / "report.html"
    report_path.write_text("\n".join(parts), encoding="utf-8")
    return report_path


# ═══════════════════════════════════════════════════════════════════════════
# MAIN AUDIT PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser(description="5-Bucket Aesthetic Scorer Audit Suite")
    ap.add_argument("--hf_repo", default="dheeren-tejani/dit_latents")
    ap.add_argument("--hf_token", default=None, help="Optional HF token (else uses cached login)")
    ap.add_argument("--out_dir", default="/content/aesthetic_audit")
    ap.add_argument("--tmp_dir", default="/tmp/audit_shards")
    ap.add_argument("--samples_per_bucket", type=int, default=1000,
                    help="Raw latents per bucket (default 1000 -> ~500-600 tag-clean/bucket)")
    ap.add_argument("--min_tags", type=int, default=12,
                    help="Minimum tag count required for tag-clean survival")
    ap.add_argument("--ban_signatures", action="store_true",
                    help="Use CLEANED_BANNED_NO_SIG (also bans signature/artist_name/dated/twitter_username) "
                         "as the active filter for scoring")
    ap.add_argument("--vocab_path", default=None,
                    help="Optional path to tag_vocab.json to measure exact OOV tag rate across all 5 buckets")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--skip_nafcsd", action="store_true",
                    help="Skip ricecake/anime-aesthetic-nafcsd if transformers version is older")
    ap.add_argument("--flux_vae_repo", default="black-forest-labs/FLUX.1-schnell",
                    help="HF repo containing full FLUX.1 VAE for Test 3 (skips gracefully if gated/unlogged)")
    ap.add_argument("--n_vae_check_per_bucket", type=int, default=30,
                    help="Images per bucket for Test 3 TAEF1 vs Full FLUX VAE check (default 30 -> 150 total)")
    ap.add_argument("--skip_flux_vae_check", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    token = args.hf_token or get_token()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = out_dir / "sheets"
    imgs_dir = out_dir / "imgs_taef1"
    os.makedirs(args.tmp_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    vocab = None
    if args.vocab_path and os.path.exists(args.vocab_path):
        vocab = json.load(open(args.vocab_path))
        print(f"✓ Loaded tag_vocab.json ({len(vocab):,} entries) for OOV measurement.")

    # ── STEP 0: Sample 1 random non-empty shard per bucket ──
    sampled, chosen_shards = sample_one_shard_per_bucket(
        args.hf_repo, args.samples_per_bucket, args.tmp_dir, args.seed, token=token
    )

    # ── STEP 1: Decode all sampled latents with TAEF1 ──
    records = decode_all_with_taef1(sampled, imgs_dir, device, batch_size=16)

    # ── PRE-FLIGHT ORIENTATION SANITY GRIDS (16 raw images per bucket) ──
    gallery_sections = []
    sanity_cards = []
    for b in sorted(sampled.keys()):
        b_recs = [r for r in records if r["bucket"] == b][:16]
        items = [(r["img_path"], f"b{b} idx={r['idx']}") for r in b_recs]
        p = sheets_dir / f"00_sanity_raw_b{b}.png"
        make_contact_sheet(items, p, cols=4, tile_max_side=240,
                           title=f"PRE-FLIGHT RAW CHECK — {BUCKET_LABELS[b]} ({chosen_shards[b]})")
        sanity_cards.append((f"Raw Sanity {BUCKET_LABELS[b]}", f"sheets/{p.name}"))
    gallery_sections.append(("0. Pre-Flight Raw Bucket Orientation Sanity Grids", sanity_cards))

    # ── STEP 2: WD14 Tagging ──
    run_wd14_tagging(records, device, batch_size=args.batch_size)

    # ── STEP 2B: Audit Original 248 vs. Cleaned vs. No-Signature Banlists + OOV ──
    print("\n" + "=" * 78)
    print("STEP 2B: TAG BANLIST A/B & OOV AUDIT")
    print("=" * 78)

    active_banlist = CLEANED_BANNED_NO_SIG if args.ban_signatures else CLEANED_BANNED_ALLOW_SIG
    oov_counter = Counter()
    filter_rows = []

    for r in records:
        tset = set(r["tags_norm"])
        if vocab is not None:
            in_v = [t for t in r["tags_norm"] if t in vocab]
            oov  = [t for t in r["tags_norm"] if t not in vocab]
            for t in oov:
                oov_counter[t] += 1
            n_effective = len(in_v)
            r["n_oov"] = len(oov)
        else:
            n_effective = len(r["tags_norm"])
            r["n_oov"] = 0

        r["n_tags"] = n_effective
        r["pass_orig_248"]    = (n_effective >= args.min_tags) and tset.isdisjoint(ORIGINAL_248_BANNED)
        r["pass_clean_wsig"]  = (n_effective >= args.min_tags) and tset.isdisjoint(CLEANED_BANNED_ALLOW_SIG)
        r["pass_clean_nosig"] = (n_effective >= args.min_tags) and tset.isdisjoint(CLEANED_BANNED_NO_SIG)
        r["pass_active"]      = (n_effective >= args.min_tags) and tset.isdisjoint(active_banlist)
        r["hit_orig_only"]    = sorted(tset & UNBAN_FALSE_POSITIVES)
        r["hit_clean"]        = sorted(tset & active_banlist)

    for b in sorted(sampled.keys()):
        br = [r for r in records if r["bucket"] == b]
        n = len(br)
        p_orig = sum(r["pass_orig_248"] for r in br)
        p_wsig = sum(r["pass_clean_wsig"] for r in br)
        p_nosig = sum(r["pass_clean_nosig"] for r in br)
        avg_t = np.mean([r["n_tags"] for r in br])
        oov_pct = 100.0 * sum(r["n_oov"] > 0 for r in br) / max(1, n)
        filter_rows.append({
            "Bucket": BUCKET_LABELS[b],
            "Raw N": n,
            "Avg Tags": f"{avg_t:.1f}",
            "Orig 248 Pass": f"{p_orig} ({100*p_orig/n:.1f}%)",
            "Cleaned (Allow Sig)": f"{p_wsig} ({100*p_wsig/n:.1f}%)",
            "Cleaned (No Sig)": f"{p_nosig} ({100*p_nosig/n:.1f}%)",
            "Imgs w/ OOV Tag": f"{oov_pct:.2f}%" if vocab else "N/A",
        })

    n_all = len(records)
    filter_rows.append({
        "Bucket": "TOTAL",
        "Raw N": n_all,
        "Avg Tags": f"{np.mean([r['n_tags'] for r in records]):.1f}",
        "Orig 248 Pass": f"{sum(r['pass_orig_248'] for r in records)} ({100*sum(r['pass_orig_248'] for r in records)/n_all:.1f}%)",
        "Cleaned (Allow Sig)": f"{sum(r['pass_clean_wsig'] for r in records)} ({100*sum(r['pass_clean_wsig'] for r in records)/n_all:.1f}%)",
        "Cleaned (No Sig)": f"{sum(r['pass_clean_nosig'] for r in records)} ({100*sum(r['pass_clean_nosig'] for r in records)/n_all:.1f}%)",
        "Imgs w/ OOV Tag": f"{100*sum(r['n_oov']>0 for r in records)/n_all:.2f}%" if vocab else "N/A",
    })
    filter_table_df = pd.DataFrame(filter_rows)
    print(filter_table_df.to_string(index=False))
    if vocab and oov_counter:
        print(f"  Top OOV tags across all 5 buckets: {oov_counter.most_common(15)}")

    # Visual sheets: Rescued by cleaned banlist vs. Rejected by cleaned banlist
    rng = random.Random(args.seed + 1)
    rescued = [r for r in records if r["pass_active"] and not r["pass_orig_248"]]
    rejected = [r for r in records if not r["pass_active"]]
    rng.shuffle(rescued); rng.shuffle(rejected)

    ban_cards = []
    if rescued:
        p = sheets_dir / "01_rescued_by_cleaned_banlist.png"
        items = [(r["img_path"], f"b{r['bucket']} | {','.join(r['hit_orig_only'][:2])}") for r in rescued[:25]]
        make_contact_sheet(items, p, cols=5, tile_max_side=240,
                           title="RESCUED by Cleaned Banlist (Orig 248 would have THROWN THESE AWAY)")
        ban_cards.append(("Rescued by Cleaned Banlist (25 random)", f"sheets/{p.name}"))
    if rejected:
        p = sheets_dir / "01_rejected_by_cleaned_banlist.png"
        items = [(r["img_path"], f"b{r['bucket']} | {','.join(r['hit_clean'][:2]) or 'low_tags'}") for r in rejected[:25]]
        make_contact_sheet(items, p, cols=5, tile_max_side=240,
                           title="REJECTED by Cleaned Banlist (Verify this is genuine junk)")
        ban_cards.append(("Rejected by Cleaned Banlist (25 random)", f"sheets/{p.name}"))
    gallery_sections.append(("1. Tag Banlist A/B Visual Audit", ban_cards))

    # ── STEP 3: Run Aesthetic Scorers on ALL Tag-Clean Survivors ──
    clean_records = [r for r in records if r["pass_active"]]
    if len(clean_records) < 50:
        raise RuntimeError(f"Only {len(clean_records)} images survived tag filtering; check --min_tags or banlist!")

    print("\n" + "=" * 78)
    print(f"STEP 3: SCORING {len(clean_records):,} TAG-CLEAN SURVIVORS WITH AESTHETIC MODELS")
    print("=" * 78)

    clean_paths = [r["img_path"] for r in clean_records]
    clean_buckets = np.array([r["bucket"] for r in clean_records], dtype=np.int32)

    scores, extra = run_all_scorers(
        clean_paths, device, args.tmp_dir,
        enable_nafcsd=(not args.skip_nafcsd),
        batch_size=args.batch_size,
    )
    if not scores:
        raise RuntimeError("No aesthetic scorers succeeded! Check pip installations above.")

    ensembles = build_ensembles(scores, extra, clean_buckets)
    all_scores = {**scores, **ensembles}

    # Attach all scores back to clean_records
    for i, r in enumerate(clean_records):
        for sname, arr in all_scores.items():
            r[f"score_{sname}"] = float(arr[i])
        if "nafcsd_wm_flag" in extra:
            r["nafcsd_wm_flag"] = bool(extra["nafcsd_wm_flag"][i])
            r["nafcsd_wm_logit"] = float(extra["nafcsd_wm_logit"][i])

    # ── STEP 4 (TEST 1): PER-BUCKET PERCENTILE CONTACT SHEETS ──
    print("\n" + "=" * 78)
    print("TEST 1: GENERATING PER-BUCKET PERCENTILE CONTACT SHEETS")
    print("=" * 78)

    bands = [
        ("top05",    0.95, 1.00, "TOP 5% (95-100th pct — style bias check)"),
        ("edge85",   0.85, 0.90, "CUTOFF EDGE (85-90th pct — enters training)"),
        ("below75",  0.75, 0.80, "JUST BELOW (75-80th pct — rejected edge)"),
        ("bot10",    0.00, 0.10, "BOTTOM 10% (worst tag-clean images)"),
    ]

    for sname, arr in all_scores.items():
        pct = per_bucket_percentiles(arr, clean_buckets)
        sec_cards = []
        # Cross-bucket summary sheet (5 rows = b0..b4, 5 cols = 5 random samples in 85-90th cutoff edge!)
        edge_mix_items = []
        top_mix_items = []
        for b in sorted(sampled.keys()):
            b_idx = np.where(clean_buckets == b)[0]
            if len(b_idx) == 0:
                continue
            b_order = b_idx[np.argsort(arr[b_idx])]  # ascending
            n_b = len(b_order)

            # Pick 5 evenly spaced in top 5% and 5 in cutoff edge 85-90% for the compact 5-bucket overview
            t_lo, t_hi = int(0.95 * n_b), n_b
            e_lo, e_hi = int(0.85 * n_b), max(int(0.85 * n_b) + 1, int(0.90 * n_b))
            for idx_pick in np.linspace(t_hi - 1, max(t_lo, 0), min(5, max(1, t_hi - t_lo)), dtype=int):
                ii = b_order[idx_pick]
                r = clean_records[ii]
                top_mix_items.append((r["img_path"], f"b{b} {sname}={arr[ii]:.3f} (p{pct[ii]*100:.0f})"))
            for idx_pick in np.linspace(e_hi - 1, max(e_lo, 0), min(5, max(1, e_hi - e_lo)), dtype=int):
                ii = b_order[idx_pick]
                r = clean_records[ii]
                edge_mix_items.append((r["img_path"], f"b{b} {sname}={arr[ii]:.3f} (p{pct[ii]*100:.0f})"))

            # Full per-bucket 5x5 grids for every band
            for btag, lo, hi, desc in bands:
                i_lo = int(lo * n_b)
                i_hi = max(i_lo + 1, int(hi * n_b))
                pool = b_order[i_lo:i_hi]
                pick = pool[np.linspace(len(pool) - 1, 0, min(25, len(pool)), dtype=int)]
                items = [
                    (clean_records[ii]["img_path"], f"p{pct[ii]*100:.1f} | {arr[ii]:.3f} | #{clean_records[ii]['idx']}")
                    for ii in pick
                ]
                p = sheets_dir / f"t1_{sname}_b{b}_{btag}.png"
                make_contact_sheet(items, p, cols=5, tile_max_side=220,
                                   title=f"{sname.upper()} | {BUCKET_LABELS[b]} | {desc}")
                sec_cards.append((f"b{b} {btag}", f"sheets/{p.name}"))

        p_top_ov = sheets_dir / f"t1_{sname}_ALL_BUCKETS_top05.png"
        make_contact_sheet(top_mix_items, p_top_ov, cols=5, tile_max_side=230,
                           title=f"{sname.upper()} — ALL 5 BUCKETS OVERVIEW (Top 5%: rows = b0..b4)")
        p_edge_ov = sheets_dir / f"t1_{sname}_ALL_BUCKETS_edge85.png"
        make_contact_sheet(edge_mix_items, p_edge_ov, cols=5, tile_max_side=230,
                           title=f"{sname.upper()} — ALL 5 BUCKETS OVERVIEW (Cutoff Edge 85-90%: rows = b0..b4)")

        # Put the two overview sheets first in the HTML gallery for fast inspection
        sec_cards = [
            ("ALL 5 BUCKETS: Top 5% Overview", f"sheets/{p_top_ov.name}"),
            ("ALL 5 BUCKETS: Cutoff Edge 85-90% Overview", f"sheets/{p_edge_ov.name}"),
        ] + sec_cards
        gallery_sections.append((f"Test 1 — Percentile Strips: {sname}", sec_cards))

    # ── STEP 5 (TEST 2): CORRELATION MATRIX & PAIRWISE DISAGREEMENT GRIDS ──
    print("\n" + "=" * 78)
    print("TEST 2: INTER-SCORER CORRELATIONS & DISAGREEMENT GRIDS")
    print("=" * 78)

    snames = list(all_scores.keys())
    corr_mat = pd.DataFrame(index=snames, columns=snames, dtype=float)
    for a in snames:
        for b_name in snames:
            corr_mat.loc[a, b_name] = spearmanr(all_scores[a], all_scores[b_name]).statistic
    print(corr_mat.round(3).to_string())

    # Generate disagreement grids between raw base scorers
    base_names = list(scores.keys())
    disagree_cards = []
    base_pcts = {k: per_bucket_percentiles(scores[k], clean_buckets) for k in base_names}

    for i_a in range(len(base_names)):
        for i_b in range(i_a + 1, len(base_names)):
            sa, sb = base_names[i_a], base_names[i_b]
            pa, pb = base_pcts[sa], base_pcts[sb]

            # A loves (Top 20%), B dislikes (Bottom 50%) — sorted by largest (pa - pb)
            mask_ab = (pa >= 0.80) & (pb <= 0.50)
            idx_ab = np.where(mask_ab)[0]
            if len(idx_ab) > 0:
                idx_ab = idx_ab[np.argsort(-(pa[idx_ab] - pb[idx_ab]))][:25]
                items = [
                    (clean_records[ii]["img_path"],
                     f"b{clean_buckets[ii]} {sa}:p{pa[ii]*100:.0f} vs {sb}:p{pb[ii]*100:.0f}")
                    for ii in idx_ab
                ]
                p = sheets_dir / f"t2_disagree_{sa}_HI_vs_{sb}_LO.png"
                make_contact_sheet(items, p, cols=5, tile_max_side=230,
                                   title=f"DISAGREEMENT: {sa} LOVES (Top 20%) vs {sb} DISLIKES (Bot 50%)")
                disagree_cards.append((f"{sa} HI vs {sb} LO ({len(idx_ab)})", f"sheets/{p.name}"))

            # B loves (Top 20%), A dislikes (Bottom 50%)
            mask_ba = (pb >= 0.80) & (pa <= 0.50)
            idx_ba = np.where(mask_ba)[0]
            if len(idx_ba) > 0:
                idx_ba = idx_ba[np.argsort(-(pb[idx_ba] - pa[idx_ba]))][:25]
                items = [
                    (clean_records[ii]["img_path"],
                     f"b{clean_buckets[ii]} {sb}:p{pb[ii]*100:.0f} vs {sa}:p{pa[ii]*100:.0f}")
                    for ii in idx_ba
                ]
                p = sheets_dir / f"t2_disagree_{sb}_HI_vs_{sa}_LO.png"
                make_contact_sheet(items, p, cols=5, tile_max_side=230,
                                   title=f"DISAGREEMENT: {sb} LOVES (Top 20%) vs {sa} DISLIKES (Bot 50%)")
                disagree_cards.append((f"{sb} HI vs {sa} LO ({len(idx_ba)})", f"sheets/{p.name}"))

    if disagree_cards:
        gallery_sections.append(("Test 2 — Pairwise Scorer Disagreement Grids", disagree_cards))

    # ── STEP 6 (TEST 3): TAEF1 VS FULL FLUX VAE RANK CORRELATION ──
    flux_corr_rows = []
    if not args.skip_flux_vae_check:
        print("\n" + "=" * 78)
        print("TEST 3: TAEF1 vs. FULL FLUX.1 VAE RANK CORRELATION CHECK")
        print("=" * 78)
        sub_idx = []
        for b in sorted(sampled.keys()):
            b_idx = np.where(clean_buckets == b)[0]
            if len(b_idx) > 0:
                take = b_idx[:min(args.n_vae_check_per_bucket, len(b_idx))]
                sub_idx.extend(take.tolist())
        sub_recs = [clean_records[i] for i in sub_idx]

        flux_dir = out_dir / "imgs_flux_vae"
        flux_map = decode_subset_with_full_flux_vae(
            sub_recs, sampled, flux_dir, args.flux_vae_repo, device, token=token
        )
        if flux_map:
            flux_paths = [flux_map[r["uid"]] for r in sub_recs]
            flux_scores, _ = run_all_scorers(
                flux_paths, device, args.tmp_dir,
                enable_nafcsd=(not args.skip_nafcsd),
                batch_size=args.batch_size,
            )
            for sname in scores.keys():
                if sname not in flux_scores:
                    continue
                s_taef = scores[sname][sub_idx]
                s_flux = flux_scores[sname]
                rho = spearmanr(s_taef, s_flux).statistic
                pr  = pearsonr(s_taef, s_flux).statistic
                k15 = max(1, int(0.15 * len(sub_idx)))
                top_taef = set(np.argsort(s_taef)[-k15:])
                top_flux = set(np.argsort(s_flux)[-k15:])
                ov15 = 100.0 * len(top_taef & top_flux) / k15
                verdict = "<span class='ok'>SAFE</span>" if rho >= 0.90 else "<span class='warn'>CAUTION</span>"
                flux_corr_rows.append({
                    "Scorer": sname,
                    "N": len(sub_idx),
                    "Spearman rho": f"{rho:.4f}",
                    "Pearson r": f"{pr:.4f}",
                    "Mean Shift (TAEF1-FLUX)": f"{(s_taef - s_flux).mean():+.4f}",
                    "Top-15% Overlap": f"{ov15:.1f}%",
                    "Verdict": verdict,
                })
            print(pd.DataFrame(flux_corr_rows).to_string(index=False))

    # ── STEP 7 (TEST 4): SUBJECT & STYLE DIVERSITY BIAS AUDIT ──
    print("\n" + "=" * 78)
    print("TEST 4: SUBJECT & STYLE DIVERSITY RETENTION IN TOP 15% (PER-BUCKET CUTOFF)")
    print("=" * 78)

    diversity_dfs = {}
    tag_sets = [set(r["tags_norm"]) for r in clean_records]

    for sname, arr in all_scores.items():
        pct = per_bucket_percentiles(arr, clean_buckets)
        top15 = pct >= 0.85
        n_clean = len(clean_records)
        n_top = int(top15.sum())
        rows = []
        for gname, gtags in DIVERSITY_GROUPS.items():
            in_g = np.array([not ts.isdisjoint(gtags) for ts in tag_sets], dtype=bool)
            base_cnt = int(in_g.sum())
            top_cnt = int((in_g & top15).sum())
            base_pct = 100.0 * base_cnt / max(1, n_clean)
            top_pct = 100.0 * top_cnt / max(1, n_top)
            ratio = (top_pct / base_pct) if base_pct > 0 else float("nan")
            if math.isnan(ratio):
                r_str = "N/A"
            elif ratio < 0.55 and base_cnt >= 20:
                r_str = f"<span class='warn'>{ratio:.2f}x (STARVED)</span>"
            elif ratio > 1.50 and base_cnt >= 20:
                r_str = f"<span class='ok'>{ratio:.2f}x (BOOSTED)</span>"
            else:
                r_str = f"{ratio:.2f}x"
            rows.append({
                "Group": gname,
                "Base Count": base_cnt,
                "Base %": f"{base_pct:.1f}%",
                "Top-15% Count": top_cnt,
                "Top-15% %": f"{top_pct:.1f}%",
                "Retention Ratio": r_str,
            })
        df_div = pd.DataFrame(rows)
        diversity_dfs[sname] = df_div
        print(f"\n  [{sname}]")
        plain = df_div.copy()
        plain["Retention Ratio"] = plain["Retention Ratio"].str.replace(r"<[^>]+>", "", regex=True)
        print(plain.to_string(index=False))

    # ── STEP 8: SAVE JSON RECORDS & HTML REPORT ──
    json_path = out_dir / "audit_records.json"
    with open(json_path, "w") as f:
        json.dump(clean_records, f)

    report_path = build_html_report(
        out_dir=out_dir,
        meta={
            "hf_repo": args.hf_repo,
            "seed": args.seed,
            "n_raw": len(records),
            "n_clean": len(clean_records),
            "chosen_shards": chosen_shards,
            "scorers": list(all_scores.keys()),
        },
        filter_table_df=filter_table_df,
        corr_df=corr_mat,
        diversity_dfs=diversity_dfs,
        flux_corr_rows=flux_corr_rows,
        gallery_sections=gallery_sections,
    )

    print("\n" + "=" * 78)
    print("✓ AUDIT COMPLETE!")
    print(f"  HTML Report  : {report_path}")
    print(f"  Raw Records  : {json_path}")
    print(f"  Image Sheets : {sheets_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()