"""
curate_pass2_repack.py
===============================================================================
Phase 2: Subject-Stratified Aesthetic Selection + IID Compact Shard Repacker.
Runs 100% on CPU (Colab CPU or Kaggle CPU — saves your GPU quota!).

Step 1 (ALWAYS run first — ~60 seconds, zero .bin downloads!):
    python curate_pass2_repack.py \
        --src_repo dheeren-tejani/dit_latents \
        --dst_repo dheeren-tejani/dit_latents_aesthetic_5b \
        --dry_run

Step 2 (Full streaming repack + upload to dst_repo, resumable per bucket):
    python curate_pass2_repack.py \
        --src_repo dheeren-tejani/dit_latents \
        --dst_repo dheeren-tejani/dit_latents_aesthetic_5b \
        --repack
===============================================================================
"""
from __future__ import annotations

import os
import sys
import gc
import json
import time
import math
import struct
import shutil
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from tqdm.auto import tqdm
from huggingface_hub import (
    HfApi,
    hf_hub_download,
    hf_hub_url,
    get_hf_file_metadata,
    get_token,
)


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS (Bit-for-bit identical to train.py)
# ═══════════════════════════════════════════════════════════════════════════
LATENT_CHANNELS     = 16
SPATIAL_COMPRESSION = 8
ENTRY_FMT           = "<Q I H H B 3x I"
ENTRY_SIZE          = struct.calcsize(ENTRY_FMT)

BUCKET_DIMS = {
    0: (384, 704),
    1: (448, 576),
    2: (512, 512),
    3: (576, 448),
    4: (704, 384),
}

# Target TOTAL kept samples per bucket (includes 512 val samples carved out first)
DEFAULT_BUCKET_TARGETS = {
    0: 85_000,    # 9:16  (~17% of ~500k clean -> 4 train shards + 512 val)
    1: 110_000,   # 3:4   (~17% of ~645k clean -> 5-6 train shards + 512 val)
    2: 45_000,    # 1:1   (~11.5% of ~390k clean -> stricter floor! 2 shards + 512 val)
    3: 105_000,   # 4:3   (~17% of ~620k clean -> 5 train shards + 512 val)
    4: 85_000,    # 16:9  (~17% of ~490k clean -> 4 train shards + 512 val)
}

MALE_STRATUM_TAGS   = {"1boy", "2boys", "3boys", "multiple_boys", "male_focus"}
FEMALE_STRATUM_TAGS = {"1girl", "2girls", "3girls", "multiple_girls"}

HF_RANGE_WORKERS = 8
HF_CHUNK_SIZE    = 32 << 20


def normalize_tag_set(caption: str) -> set[str]:
    return {t.strip().lower().replace(" ", "_") for t in caption.split(",") if t.strip()}


def rank_percentiles(vals: np.ndarray) -> np.ndarray:
    """Rank-transforms finite values into [0, 1]; NaN values receive 0.0."""
    out = np.zeros(len(vals), dtype=np.float32)
    fin = np.isfinite(vals)
    idx = np.where(fin)[0]
    if len(idx) == 0:
        return out
    if len(idx) == 1:
        out[idx[0]] = 1.0
        return out
    order = np.argsort(vals[idx])
    ranks = np.empty(len(idx), dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, len(idx), dtype=np.float32)
    out[idx] = ranks
    return out


# ═══════════════════════════════════════════════════════════════════════════
# HF DOWNLOAD / UPLOAD HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def _resolve_cdn_url(repo_id: str, filename: str, token=None):
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    meta = get_hf_file_metadata(url, token=token)
    return meta.location, meta.size


def _download_range(cdn_url: str, start: int, end: int, dest_path: str, idx: int):
    headers = {"Range": f"bytes={start}-{end - 1}"}
    for attempt in range(5):
        try:
            r = requests.get(cdn_url, headers=headers, timeout=(15, 120), stream=True)
            r.raise_for_status()
            part = dest_path + f".part{idx}"
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            return part
        except Exception:
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 20))


def download_shard_fast(repo_id: str, filename: str, local_dir: str, token=None) -> str:
    local_path = os.path.join(local_dir, os.path.basename(filename))
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return local_path
    os.makedirs(local_dir, exist_ok=True)
    tmp_final = local_path + ".assembling"
    cdn_url, total_size = _resolve_cdn_url(repo_id, filename, token=token)

    if total_size < HF_CHUNK_SIZE * 2:
        for attempt in range(5):
            try:
                r = requests.get(cdn_url, timeout=(15, 120), stream=True)
                r.raise_for_status()
                with open(tmp_final, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp_final, local_path)
                return local_path
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(min(2 ** attempt, 20))

    ranges = [
        (start, min(start + HF_CHUNK_SIZE, total_size), i)
        for i, start in enumerate(range(0, total_size, HF_CHUNK_SIZE))
    ]
    parts = []
    with ThreadPoolExecutor(max_workers=HF_RANGE_WORKERS) as ex:
        futs = [ex.submit(_download_range, cdn_url, s, e, local_path, i) for s, e, i in ranges]
        for fut in as_completed(futs):
            parts.append(fut.result())

    parts.sort(key=lambda p: int(p.split(".part")[-1]))
    with open(tmp_final, "wb") as out_f:
        for p in parts:
            with open(p, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
            os.remove(p)

    if os.path.getsize(tmp_final) != total_size:
        raise IOError(f"Size mismatch downloading {filename}")
    os.replace(tmp_final, local_path)
    return local_path


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD METADATA & SUBJECT-STRATIFIED SELECTION
# ═══════════════════════════════════════════════════════════════════════════
def fetch_all_meta_files(src_repo: str, meta_dir: str, buckets: list[int], token=None) -> dict[int, list[str]]:
    api = HfApi(token=token)
    files = sorted(api.list_repo_files(src_repo, repo_type="dataset"))
    os.makedirs(meta_dir, exist_ok=True)
    by_bucket: dict[int, list[str]] = {b: [] for b in buckets}

    for f in files:
        if not (f.startswith("curation_meta/meta_b") and f.endswith(".jsonl") and not f.endswith(".ckpt.jsonl")):
            continue
        base = os.path.basename(f)  # e.g. meta_b0_a.jsonl
        try:
            b = int(base.split("_")[1][1:])
        except (IndexError, ValueError):
            continue
        if b not in by_bucket:
            continue
        local_p = os.path.join(meta_dir, base)
        if not os.path.exists(local_p) or os.path.getsize(local_p) == 0:
            print(f"  ☁️ Downloading {f}...", flush=True)
            cached = hf_hub_download(repo_id=src_repo, filename=f, repo_type="dataset", token=token)
            shutil.copyfile(cached, local_p)
        by_bucket[b].append(local_p)
    return by_bucket


def select_for_bucket(
    bucket: int,
    meta_files: list[str],
    target_total: int,
    val_count: int,
    max_explicit_ratio: float,
    no_humans_min_ratio: float,
    seed: int,
):
    """
    Loads all scored metadata for `bucket`, deduplicates (shard, idx),
    filters ok==1 & wm!=1, runs subject-stratified ens_mean selection,
    shuffles winners globally across all source shards, and splits into
    (val_items, train_items, summary_stats).
    """
    if not meta_files:
        raise FileNotFoundError(f"No curation_meta/meta_b{bucket}_*.jsonl files found!")

    # Deduplicate by (shard, idx); keep only ok==1 & not watermark-flagged
    seen_all = set()
    shards_seen = set()
    n_raw, n_ok, n_wm_drop = 0, 0, 0
    rows = []  # tuples: (shard, idx, caption, w3, db, nf, pe, stratum)

    for mf in sorted(meta_files):
        with open(mf, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                key = (r["shard"], int(r["idx"]))
                if key in seen_all:
                    continue
                seen_all.add(key)
                shards_seen.add(r["shard"])
                n_raw += 1
                if r.get("ok") != 1:
                    continue
                n_ok += 1
                if r.get("wm") == 1:
                    n_wm_drop += 1
                    continue

                w3 = r.get("w3")
                db = r.get("db")
                if w3 is None or db is None:
                    continue
                nf = r.get("nf")
                pe = r.get("pe")
                cap = r.get("caption", "")

                tset = normalize_tag_set(cap)
                if "no_humans" in tset:
                    stratum = "no_humans"
                elif (not tset.isdisjoint(MALE_STRATUM_TAGS)) and tset.isdisjoint(FEMALE_STRATUM_TAGS):
                    stratum = "male_only"
                else:
                    stratum = "female_and_mixed"

                rows.append((
                    r["shard"],
                    int(r["idx"]),
                    cap,
                    float(w3),
                    float(db),
                    float(nf) if nf is not None else float("nan"),
                    float(pe) if pe is not None else float("nan"),
                    stratum,
                ))

    del seen_all
    n_avail = len(rows)
    if n_avail == 0:
        raise RuntimeError(f"Bucket {bucket}: 0 valid scored rows!")

    # Partition indices by stratum
    by_stratum = defaultdict(list)
    for i, row in enumerate(rows):
        by_stratum[row[7]].append(i)

    # Compute stratum quotas preserving natural proportions (with floor for no_humans)
    effective_target = min(target_total, n_avail)
    n_nh_avail = len(by_stratum["no_humans"])
    n_m_avail  = len(by_stratum["male_only"])
    n_f_avail  = len(by_stratum["female_and_mixed"])

    q_nh = min(n_nh_avail, max(int(round(effective_target * (n_nh_avail / n_avail))),
                               int(round(effective_target * no_humans_min_ratio))))
    rem = effective_target - q_nh
    denom_mf = max(1, n_m_avail + n_f_avail)
    q_m = min(n_m_avail, int(round(rem * (n_m_avail / denom_mf))))
    q_f = min(n_f_avail, effective_target - q_nh - q_m)

    # Top up if any stratum hit its cap
    shortfall = effective_target - (q_nh + q_m + q_f)
    if shortfall > 0:
        add_f = min(shortfall, n_f_avail - q_f)
        q_f += add_f
        shortfall -= add_f
    if shortfall > 0:
        add_m = min(shortfall, n_m_avail - q_m)
        q_m += add_m

    quotas = {"no_humans": q_nh, "male_only": q_m, "female_and_mixed": q_f}

    # Rank WITHIN each stratum using its audit-optimal formula!
    selected_indices = []
    stratum_diag = {}

    for st_name, idxs in by_stratum.items():
        q = quotas[st_name]
        if q <= 0 or not idxs:
            stratum_diag[st_name] = {"avail": len(idxs), "kept": 0, "has_nf_pct": 0.0}
            continue

        arr_w3 = np.array([rows[i][3] for i in idxs], dtype=np.float32)
        arr_db = np.array([rows[i][4] for i in idxs], dtype=np.float32)
        arr_nf = np.array([rows[i][5] for i in idxs], dtype=np.float32)
        arr_pe = np.array([rows[i][6] for i in idxs], dtype=np.float32)

        p_w3 = rank_percentiles(arr_w3)
        p_db = rank_percentiles(arr_db)
        p_nf = rank_percentiles(arr_nf)  # NaN -> 0.0 (gated-out low rows stay at bottom)

        if st_name == "no_humans":
            # Audit Test 4: nafcsd gives no_humans 0.00x -> rank via waifu_v3 + dbaes!
            comb = 0.75 * p_w3 + 0.25 * p_db
        elif st_name == "male_only":
            # Audit Test 4: protect 1boy from dbaes bias while keeping modern anime craft
            comb = 0.45 * p_w3 + 0.25 * p_db + 0.30 * p_nf
        else:
            # Visually verified #1 winner (ens_mean across all 3 orthogonal backbones!)
            comb = (p_w3 + p_db + p_nf) / 3.0

        order = np.argsort(-comb)  # descending

        # Optional explicit cap (default 1.0 = Option C unfiltered!)
        if max_explicit_ratio < 0.999 and np.isfinite(arr_pe).any():
            max_exp = int(round(q * max_explicit_ratio))
            chosen_local = []
            exp_used = 0
            for pos in order:
                is_exp = bool(np.isfinite(arr_pe[pos]) and arr_pe[pos] >= 0.50)
                if is_exp and exp_used >= max_exp:
                    continue
                chosen_local.append(pos)
                if is_exp:
                    exp_used += 1
                if len(chosen_local) >= q:
                    break
            chosen_local = np.array(chosen_local, dtype=np.int64)
        else:
            chosen_local = order[:q]

        picked_global = [idxs[int(p)] for p in chosen_local]
        selected_indices.extend(picked_global)

        has_nf_pct = float(np.isfinite(arr_nf[chosen_local]).mean() * 100.0) if len(chosen_local) else 0.0
        stratum_diag[st_name] = {
            "avail": len(idxs),
            "kept": len(picked_global),
            "pct_of_stratum": round(100.0 * len(picked_global) / max(1, len(idxs)), 1),
            "kept_had_nafcsd_pct": round(has_nf_pct, 1),
            "cutoff_w3_median": round(float(np.median(arr_w3[chosen_local])), 3),
            "cutoff_db_median": round(float(np.median(arr_db[chosen_local])), 3),
        }

    # Deterministic global shuffle across all source shards & strata (perfect IID!)
    rng = np.random.default_rng(seed + bucket * 1009)
    selected_indices = np.array(selected_indices, dtype=np.int64)
    rng.shuffle(selected_indices)

    selected_rows = [rows[int(i)] for i in selected_indices]

    # Measure % explicit among selected (where pe is known)
    pe_vals = [r[6] for r in selected_rows if math.isfinite(r[6])]
    exp_pct = (100.0 * sum(v >= 0.50 for v in pe_vals) / len(pe_vals)) if pe_vals else None

    # Carve out static validation set FIRST (zero train/val overlap!)
    v_n = min(val_count, len(selected_rows) // 10)
    val_rows   = selected_rows[:v_n]
    train_rows = selected_rows[v_n:]

    stats = {
        "bucket": bucket,
        "dims": BUCKET_DIMS[bucket],
        "source_shards_found": len(shards_seen),
        "raw_total": n_raw,
        "tag_clean": n_ok,
        "wm_dropped": n_wm_drop,
        "available_pool": n_avail,
        "selected_total": len(selected_rows),
        "val_count": len(val_rows),
        "train_count": len(train_rows),
        "overall_keep_pct_of_clean": round(100.0 * len(selected_rows) / max(1, n_avail), 1),
        "selected_explicit_pct": round(exp_pct, 1) if exp_pct is not None else "N/A (score_only)",
        "strata": stratum_diag,
    }
    return val_rows, train_rows, stats


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: STREAMING SCATTER-WRITE REPACKER (ZERO RAM BLOAT, ~20 GB PEAK /tmp)
# ═══════════════════════════════════════════════════════════════════════════
def repack_bucket_streaming(
    bucket: int,
    val_rows: list[tuple],
    train_rows: list[tuple],
    src_repo: str,
    dst_repo: str,
    work_dir: str,
    entries_per_shard: int,
    token=None,
    upload: bool = True,
):
    """
    Assigns every kept sample its final IID destination (dst_file_key, dst_idx),
    pre-allocates compact output .bin files, streams each source .bin shard
    EXACTLY ONCE (copying raw bfloat16 bytes verbatim -> zero precision loss!),
    writes exact ENTRY_FMT .mmap indices + tags JSONLs, uploads to dst_repo,
    and deletes local .bin files immediately.
    """
    W, H = BUCKET_DIMS[bucket]
    lw, lh = W // SPATIAL_COMPRESSION, H // SPATIAL_COMPRESSION
    bpl = LATENT_CHANNELS * lh * lw * 2  # exact bytes per latent

    b_dir = os.path.join(work_dir, f"pack_b{bucket}")
    dl_dir = os.path.join(work_dir, f"dl_b{bucket}")
    os.makedirs(b_dir, exist_ok=True)
    os.makedirs(dl_dir, exist_ok=True)

    # Plan destination files: "val" + "shard_0000", "shard_0001", ...
    n_train = len(train_rows)
    n_shards = max(1, math.ceil(n_train / entries_per_shard))
    # Balance entries evenly across n_shards so final shard isn't tiny
    shard_sizes = [n_train // n_shards + (1 if k < (n_train % n_shards) else 0) for k in range(n_shards)]

    # Build source_shard -> list of (src_idx, dst_key, dst_idx)
    by_src_shard: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    val_tags_lines = []
    train_tags_lines = []

    val_key = f"val_bucket_{bucket}"
    for di, row in enumerate(val_rows):
        src_shard, src_idx, cap = row[0], row[1], row[2]
        by_src_shard[src_shard].append((src_idx, val_key, di))
        val_tags_lines.append(json.dumps({
            "shard": val_key, "idx": di, "b": bucket, "caption": cap
        }, separators=(",", ":")))

    cursor = 0
    dst_counts = {val_key: len(val_rows)}
    for sid, sz in enumerate(shard_sizes):
        s_key = f"bucket_{bucket}_shard_{sid:04d}"
        dst_counts[s_key] = sz
        for di in range(sz):
            row = train_rows[cursor]
            cursor += 1
            src_shard, src_idx, cap = row[0], row[1], row[2]
            by_src_shard[src_shard].append((src_idx, s_key, di))
            train_tags_lines.append(json.dumps({
                "shard": s_key, "idx": di, "caption": cap
            }, separators=(",", ":")))

    # Pre-allocate output .bin files (fixed bpl -> O(1) scatter seek-write!)
    dst_bin_paths = {}
    dst_handles = {}
    for key, cnt in dst_counts.items():
        fname = f"{key}.bin" if key.startswith("val_") else f"latent_{key}.bin"
        bp = os.path.join(b_dir, fname)
        dst_bin_paths[key] = bp
        f = open(bp, "wb")
        f.truncate(cnt * bpl)
        dst_handles[key] = f

    # Stream each source shard ONCE, copy exact raw bfloat16 bytes, delete source immediately
    src_shards_sorted = sorted(by_src_shard.keys())
    print(f"\n[Repack b{bucket}] Streaming {len(src_shards_sorted)} source shards -> "
          f"{n_shards} train shards ({n_train:,}) + 1 val file ({len(val_rows):,})...", flush=True)

    copied = 0
    try:
        for src_shard in tqdm(src_shards_sorted, desc=f"  repack b{bucket}"):
            tasks = by_src_shard[src_shard]
            tasks.sort(key=lambda t: t[0])  # sequential disk reads in source .bin!

            src_mmap_name = f"latent_{src_shard}.mmap"
            src_bin_name  = f"latent_{src_shard}.bin"
            mp = download_shard_fast(src_repo, src_mmap_name, dl_dir, token=token)
            bp = download_shard_fast(src_repo, src_bin_name,  dl_dir, token=token)

            mm = np.memmap(mp, dtype=np.uint8, mode="r", shape=(os.path.getsize(mp),))
            with open(bp, "rb") as fb:
                for src_idx, dst_key, dst_idx in tasks:
                    raw_entry = mm[src_idx * ENTRY_SIZE:(src_idx + 1) * ENTRY_SIZE].tobytes()
                    off, ln, _, _, _, _ = struct.unpack(ENTRY_FMT, raw_entry)
                    if ln != bpl:
                        raise IOError(f"Byte length mismatch in {src_shard}[{src_idx}]: {ln} != {bpl}")
                    fb.seek(off)
                    payload = fb.read(bpl)
                    if len(payload) != bpl:
                        raise IOError(f"Short read in {src_shard}[{src_idx}]")
                    fh = dst_handles[dst_key]
                    fh.seek(dst_idx * bpl)
                    fh.write(payload)
                    copied += 1
            del mm
            # Immediately free 6.45 GB source shard!
            for p in (bp, mp):
                try:
                    os.remove(p)
                except OSError:
                    pass
    finally:
        for fh in dst_handles.values():
            fh.close()

    assert copied == len(val_rows) + n_train, f"Copied {copied} != expected {len(val_rows) + n_train}"

    # Write exact ENTRY_FMT .mmap index files for every output .bin
    dst_mmap_paths = {}
    for key, cnt in dst_counts.items():
        mname = f"{key}.mmap" if key.startswith("val_") else f"latent_{key}.mmap"
        mp = os.path.join(b_dir, mname)
        dst_mmap_paths[key] = mp
        with open(mp, "wb") as fm:
            for di in range(cnt):
                fm.write(struct.pack(ENTRY_FMT, di * bpl, bpl, lw, lh, bucket, 0))

    # Write per-bucket tags files (merged at the end into unified tags_aesthetic.jsonl & val_tags.jsonl)
    tr_tags_p = os.path.join(work_dir, f"tags_train_b{bucket}.jsonl")
    vl_tags_p = os.path.join(work_dir, f"tags_val_b{bucket}.jsonl")
    with open(tr_tags_p, "w") as f:
        f.write("\n".join(train_tags_lines) + "\n")
    with open(vl_tags_p, "w") as f:
        f.write("\n".join(val_tags_lines) + "\n")

    # Upload finished bucket shards to dst_repo & free local .bin disk immediately!
    if upload:
        api = HfApi(token=token)
        for key in dst_counts.keys():
            for p in (dst_mmap_paths[key], dst_bin_paths[key]):
                fname = os.path.basename(p)
                print(f"  ☁️ Uploading {fname} ({os.path.getsize(p)/1e9:.2f} GB) -> {dst_repo}...", flush=True)
                api.upload_file(
                    path_or_fileobj=p,
                    path_in_repo=fname,
                    repo_id=dst_repo,
                    repo_type="dataset",
                    commit_message=f"repack b{bucket}: {fname}",
                )
        # Upload per-bucket tag backup too (enables seamless resume if interrupted!)
        for p in (tr_tags_p, vl_tags_p):
            api.upload_file(
                path_or_fileobj=p,
                path_in_repo=f"meta/{os.path.basename(p)}",
                repo_id=dst_repo,
                repo_type="dataset",
                commit_message=f"repack b{bucket} tags",
            )
        # Clean local .bin/.mmap for this bucket so /tmp never fills up!
        shutil.rmtree(b_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)

    print(f"  ✓ Bucket {bucket} repacked & uploaded cleanly ({n_train:,} train + {len(val_rows):,} val)!", flush=True)
    return tr_tags_p, vl_tags_p


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser(description="Phase 2: Subject-Stratified Selector & Compact IID Repacker")
    ap.add_argument("--src_repo", default="dheeren-tejani/dit_latents")
    ap.add_argument("--dst_repo", default="dheeren-tejani/dit_latents_aesthetic_5b")
    ap.add_argument("--hf_token", default=None)
    ap.add_argument("--buckets", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--targets", type=int, nargs=5, default=[85000, 110000, 45000, 105000, 85000],
                    help="Target kept counts for buckets 0,1,2,3,4 (includes val_per_bucket)")
    ap.add_argument("--val_per_bucket", type=int, default=512)
    ap.add_argument("--entries_per_shard", type=int, default=20000,
                    help="~20k entries/shard = ~2.58 GB per shard (fits 5 active buckets in ~13 GB /tmp!)")
    ap.add_argument("--max_explicit_ratio", type=float, default=1.0,
                    help="1.0 = Option C unfiltered; e.g. 0.25 caps explicit to 25%% max per stratum")
    ap.add_argument("--no_humans_min_ratio", type=float, default=0.02,
                    help="Guarantee at least 2%% no_humans/scenery per bucket when available")
    ap.add_argument("--work_dir", default="/tmp/repack_work")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true",
                    help="Analyze all 5 buckets & print full stats WITHOUT downloading/repacking .bin files!")
    ap.add_argument("--repack", action="store_true",
                    help="Execute full streaming repack + upload to dst_repo")
    ap.add_argument("--no_upload", action="store_true", help="Keep repacked shards locally without HF upload")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.dry_run and not args.repack:
        raise SystemExit("Pass either --dry_run (test/inspect first!) or --repack.")

    token = args.hf_token or get_token()
    os.makedirs(args.work_dir, exist_ok=True)
    meta_dir = os.path.join(args.work_dir, "curation_meta")

    targets_map = {b: args.targets[b] for b in range(5)}
    print("\n" + "=" * 80)
    print("PHASE 2: FETCHING CURATION METADATA FROM HF")
    print("=" * 80)
    meta_by_b = fetch_all_meta_files(args.src_repo, meta_dir, args.buckets, token=token)

    all_val, all_train, all_stats = {}, {}, []
    print("\n" + "=" * 80)
    print("SUBJECT-STRATIFIED SELECTION AUDIT")
    print("=" * 80)
    for b in args.buckets:
        val_r, tr_r, st = select_for_bucket(
            bucket=b,
            meta_files=meta_by_b[b],
            target_total=targets_map[b],
            val_count=args.val_per_bucket,
            max_explicit_ratio=args.max_explicit_ratio,
            no_humans_min_ratio=args.no_humans_min_ratio,
            seed=args.seed,
        )
        all_val[b], all_train[b] = val_r, tr_r
        all_stats.append(st)

        print(f"\n[Bucket {b} {BUCKET_DIMS[b]}] shards={st['source_shards_found']} | "
              f"raw={st['raw_total']:,} | clean={st['tag_clean']:,} | wm_drop={st['wm_dropped']:,} | "
              f"KEPT={st['selected_total']:,} ({st['overall_keep_pct_of_clean']}% of clean) | "
              f"val={st['val_count']} | explicit={st['selected_explicit_pct']}%")
        for st_name, d in st["strata"].items():
            print(f"    {st_name:18s}: avail={d['avail']:7,} -> kept={d['kept']:6,} "
                  f"({d.get('pct_of_stratum', 0):4.1f}%) | "
                  f"had_nafcsd={d.get('kept_had_nafcsd_pct', 0):5.1f}% | "
                  f"med_w3={d.get('cutoff_w3_median', 0):.2f} med_db={d.get('cutoff_db_median', 0):.2f}")

    tot_tr = sum(s["train_count"] for s in all_stats)
    tot_vl = sum(s["val_count"] for s in all_stats)
    est_gb = (tot_tr + tot_vl) * 129_000 / 1e9
    print("\n" + "=" * 80)
    print(f"TOTAL CURATED: {tot_tr:,} train + {tot_vl:,} val = {tot_tr + tot_vl:,} latents (~{est_gb:.1f} GB packed)")
    print("=" * 80)

    manifest_path = os.path.join(args.work_dir, "curation_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({
            "src_repo": args.src_repo,
            "dst_repo": args.dst_repo,
            "seed": args.seed,
            "max_explicit_ratio": args.max_explicit_ratio,
            "buckets": all_stats,
        }, f, indent=2)
    print(f"✓ Saved manifest -> {manifest_path}")

    if args.dry_run:
        print("\n[DRY RUN COMPLETE] Inspect the table above (especially `kept_had_nafcsd_pct` and `explicit%`)")
        print("before running with --repack!")
        return

    # ── FULL REPACK & UPLOAD ──
    api = HfApi(token=token)
    existing_dst = set()
    if not args.no_upload:
        api.create_repo(repo_id=args.dst_repo, repo_type="dataset", private=True, exist_ok=True)
        existing_dst = set(api.list_repo_files(args.dst_repo, repo_type="dataset"))

    tr_tag_files, vl_tag_files = [], []
    for b in args.buckets:
        done_marker = f"meta/tags_train_b{b}.jsonl"
        if (not args.no_upload) and (done_marker in existing_dst):
            print(f"\n⏩ Bucket {b} already repacked & uploaded on {args.dst_repo} — pulling tag backup...", flush=True)
            for fn in (f"tags_train_b{b}.jsonl", f"tags_val_b{b}.jsonl"):
                lp = os.path.join(args.work_dir, fn)
                if not os.path.exists(lp):
                    c = hf_hub_download(args.dst_repo, f"meta/{fn}", repo_type="dataset", token=token)
                    shutil.copyfile(c, lp)
            tr_tag_files.append(os.path.join(args.work_dir, f"tags_train_b{b}.jsonl"))
            vl_tag_files.append(os.path.join(args.work_dir, f"tags_val_b{b}.jsonl"))
            continue

        tr_p, vl_p = repack_bucket_streaming(
            bucket=b,
            val_rows=all_val[b],
            train_rows=all_train[b],
            src_repo=args.src_repo,
            dst_repo=args.dst_repo,
            work_dir=args.work_dir,
            entries_per_shard=args.entries_per_shard,
            token=token,
            upload=(not args.no_upload),
        )
        tr_tag_files.append(tr_p)
        vl_tag_files.append(vl_p)

    # Merge unified tags_aesthetic.jsonl & val_tags.jsonl across all 5 buckets
    merged_tr = os.path.join(args.work_dir, "tags_aesthetic.jsonl")
    merged_vl = os.path.join(args.work_dir, "val_tags.jsonl")
    with open(merged_tr, "w") as out_f:
        for p in tr_tag_files:
            with open(p, "r") as in_f:
                shutil.copyfileobj(in_f, out_f)
    with open(merged_vl, "w") as out_f:
        for p in vl_tag_files:
            with open(p, "r") as in_f:
                shutil.copyfileobj(in_f, out_f)

    if not args.no_upload:
        for local_p, repo_p in [
            (merged_tr, "tags_aesthetic.jsonl"),
            (merged_vl, "val_tags.jsonl"),
            (manifest_path, "curation_manifest.json"),
        ]:
            print(f"  ☁️ Uploading {repo_p} -> {args.dst_repo}...", flush=True)
            api.upload_file(
                path_or_fileobj=local_p,
                path_in_repo=repo_p,
                repo_id=args.dst_repo,
                repo_type="dataset",
                commit_message=f"final {repo_p}",
            )

    print("\n" + "=" * 80)
    print(f"✓ PHASE 2 COMPLETE! Curated 5-bucket dataset ready at: {args.dst_repo}")
    print("=" * 80)


if __name__ == "__main__":
    main()