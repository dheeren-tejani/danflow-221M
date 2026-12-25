

"""
launch_kaggle_pass1.py
===============================================================================
Launches 2 independent GPU workers (GPU 0 & GPU 1) on Kaggle 2x T4 for
curate_pass1_score_and_tag.py with:
  1. Single pre-warm download of all model weights (zero multi-process race).
  2. Auto-pull of existing curation_meta/meta_b{B}_a.jsonl & _b.jsonl + ckpts
     from HF so every new 9-hour Kaggle session resumes seamlessly!
  3. Strict /tmp shard caching (never fills Kaggle's 20 GB /kaggle/working).

Usage:
  # Run Bucket 0 (14 shards, ~3.5h on 2x T4):
  python launch_kaggle_pass1.py --bucket 0

  # Run Buckets 0, 2, 4 back-to-back in one 9h Kaggle session!
  python launch_kaggle_pass1.py --buckets 0 2 4

  # Run Bucket 3 (25 shards, ~6.5-7.5h on 2x T4):
  python launch_kaggle_pass1.py --bucket 3

  # Run Bucket 1 in FAST score_only mode (uses your existing tags.jsonl!):
  python launch_kaggle_pass1.py --bucket 1 --mode score_only \
      --existing_tags /kaggle/working/tags.jsonl --max_shards 26
===============================================================================
"""
import os
import sys
import json
import time
import shutil
import argparse
import threading
import subprocess
from huggingface_hub import HfApi, hf_hub_download, snapshot_download, get_token


def prewarm_models(model_cache_dir: str, mode: str, skip_nafcsd: bool):
    """Downloads all model weights ONCE before spawning GPU 0 & GPU 1."""
    print("Pre-warming model weights once on main process (prevents 2-GPU download race)...", flush=True)
    from diffusers import AutoencoderTiny
    AutoencoderTiny.from_pretrained("madebyollin/taef1")

    if mode == "tag_and_score":
        import timm
        timm.create_model("hf-hub:SmilingWolf/wd-swinv2-tagger-v3")
        hf_hub_download("SmilingWolf/wd-swinv2-tagger-v3", "selected_tags.csv")

    from waifu_scorer.predict import WaifuScorer
    _ = WaifuScorer(device="cpu")

    hf_hub_download("deepghs/anime_aesthetic", "swinv2pv3_v0_448_ls0.2_x/model.ckpt")
    hf_hub_download("deepghs/anime_aesthetic", "swinv2pv3_v0_448_ls0.2_x/meta.json")
    hf_hub_download("deepghs/anime_aesthetic", "swinv2pv3_v0_448_ls0.2_x/samples.npz")

    if not skip_nafcsd:
        repo_dir = os.path.join(model_cache_dir, "nafcsd_repo")
        snapshot_download("ricecake/anime-aesthetic-nafcsd", local_dir=repo_dir)
        # Also trigger SigLIP2 backbone cache cleanly once
        from transformers import AutoImageProcessor, Siglip2VisionModel
        AutoImageProcessor.from_pretrained("google/siglip2-so400m-patch16-naflex")
        Siglip2VisionModel.from_pretrained("google/siglip2-so400m-patch16-naflex")

    print("✓ All model weights cached cleanly!\n", flush=True)


def sync_existing_progress_from_hf(api: HfApi, hf_files: set[str], repo_id: str,
                                   local_out: str, ckpt_dir: str, token):
    """Restores prior JSONL + checkpoint from HF if running in a fresh Kaggle session."""
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    base = os.path.basename(local_out)
    hf_out = f"curation_meta/{base}"
    hf_ckpt = f"curation_meta/{base}.ckpt.jsonl"
    local_ckpt = os.path.join(ckpt_dir, "checkpoint.jsonl")

    if (not os.path.exists(local_out) or os.path.getsize(local_out) == 0) and hf_out in hf_files:
        print(f"  ☁️ Restoring {hf_out} from HF...", flush=True)
        cached = hf_hub_download(repo_id=repo_id, filename=hf_out, repo_type="dataset", token=token)
        shutil.copyfile(cached, local_out)

    if (not os.path.exists(local_ckpt) or os.path.getsize(local_ckpt) == 0) and hf_ckpt in hf_files:
        print(f"  ☁️ Restoring {hf_ckpt} from HF...", flush=True)
        cached = hf_hub_download(repo_id=repo_id, filename=hf_ckpt, repo_type="dataset", token=token)
        shutil.copyfile(cached, local_ckpt)


def run_bucket(bucket: int, args, api: HfApi, hf_files: set[str], token):
    b_mmaps = sorted(
        f for f in hf_files
        if os.path.basename(f).endswith(".mmap")
        and os.path.basename(f).startswith(f"latent_bucket_{bucket}_shard_")
    )
    n_total = len(b_mmaps)
    if args.max_shards > 0:
        n_total = min(n_total, args.max_shards)
    mid = n_total // 2

    out_a = os.path.join(args.work_dir, f"meta_b{bucket}_a.jsonl")
    out_b = os.path.join(args.work_dir, f"meta_b{bucket}_b.jsonl")
    ckpt_a = os.path.join(args.work_dir, f"ckpt_b{bucket}_a")
    ckpt_b = os.path.join(args.work_dir, f"ckpt_b{bucket}_b")

    sync_existing_progress_from_hf(api, hf_files, args.hf_repo, out_a, ckpt_a, token)
    sync_existing_progress_from_hf(api, hf_files, args.hf_repo, out_b, ckpt_b, token)

    print(f"\n{'='*76}")
    print(f"BUCKET {bucket} | mode={args.mode} | shards={n_total} (GPU0:[0,{mid}), GPU1:[{mid},{n_total}))")
    print(f"{'='*76}", flush=True)

    shared = [
        sys.executable, "curate_pass1_score_and_tag.py",
        "--mode", args.mode,
        "--latent_dir", args.hf_repo,
        "--stream_from_hf",
        "--hf_upload_repo", args.hf_repo,
        "--hf_upload_every", str(args.hf_upload_every),
        "--bucket", str(bucket),
        "--batch_size", str(args.batch_size),
        "--model_cache_dir", args.model_cache_dir,
        "--nafcsd_patches", str(args.nafcsd_patches),
    ]
    if token:
        shared += ["--hf_token", token]
    if args.skip_nafcsd:
        shared += ["--skip_nafcsd"]
    if args.existing_tags:
        shared += ["--existing_tags"] + args.existing_tags

    cmd_a = shared + [
        "--output", out_a,
        "--checkpoint_dir", ckpt_a,
        "--tmp_dir", "/tmp/_curate_cache_a",
        "--shard_start", "0", "--shard_end", str(mid),
    ]
    cmd_b = shared + [
        "--output", out_b,
        "--checkpoint_dir", ckpt_b,
        "--tmp_dir", "/tmp/_curate_cache_b",
        "--shard_start", str(mid), "--shard_end", str(n_total),
    ]

    env_a = os.environ.copy(); env_a["CUDA_VISIBLE_DEVICES"] = "0"
    env_b = os.environ.copy(); env_b["CUDA_VISIBLE_DEVICES"] = "1"

    p_a = subprocess.Popen(cmd_a, env=env_a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    p_b = subprocess.Popen(cmd_b, env=env_b, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def _pipe(proc, tag):
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print(f"[{tag}] {line}", flush=True)

    ta = threading.Thread(target=_pipe, args=(p_a, f"b{bucket}-GPU0"), daemon=True)
    tb = threading.Thread(target=_pipe, args=(p_b, f"b{bucket}-GPU1"), daemon=True)
    ta.start(); tb.start()

    t0 = time.time()
    p_a.wait(); p_b.wait()
    ta.join(); tb.join()
    print(f"✓ Bucket {bucket} finished in {(time.time()-t0)/3600:.2f}h "
          f"(exit A={p_a.returncode}, B={p_b.returncode})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_repo", default="dheeren-tejani/dit_latents")
    ap.add_argument("--hf_token", default=None)
    ap.add_argument("--buckets", type=int, nargs="+", required=True,
                    help="Bucket(s) to process sequentially, e.g. --buckets 0 2 4")
    ap.add_argument("--mode", choices=["tag_and_score", "score_only"], default="tag_and_score")
    ap.add_argument("--existing_tags", nargs="*", default=[])
    ap.add_argument("--max_shards", type=int, default=0,
                    help="Optional cap on shard count (e.g. 26 for fast Bucket 1 sampling)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--hf_upload_every", type=int, default=2)
    ap.add_argument("--work_dir", default="/kaggle/working/curation_out")
    ap.add_argument("--model_cache_dir", default="/tmp/_curate_models")
    ap.add_argument("--skip_nafcsd", action="store_true")
    ap.add_argument("--nafcsd_patches", type=int, default=576)
    ap.add_argument("--skip_prewarm", action="store_true")
    args = ap.parse_args()

    token = args.hf_token or get_token()
    if not args.skip_prewarm:
        prewarm_models(args.model_cache_dir, args.mode, args.skip_nafcsd)

    api = HfApi(token=token)
    hf_files = set(api.list_repo_files(args.hf_repo, repo_type="dataset"))

    for b in args.buckets:
        run_bucket(b, args, api, hf_files, token)


if __name__ == "__main__":
    main()
