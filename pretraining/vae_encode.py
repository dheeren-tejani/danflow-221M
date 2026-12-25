"""
shard_vae_encode.py
───────────────────
Encodes closed shards from the C++ preprocessor in real-time.

A shard is SAFE to encode when the NEXT shard file exists,
meaning the C++ writer has rotated past it.
Final shard is safe when summary.json exists.

Shard naming (from C++ bin_writer):
  bucket_0_shard_0000.bin + bucket_0_shard_0000.mmap
  bucket_0_shard_0001.bin + bucket_0_shard_0001.mmap
  ...

Output latents:
  latent_bucket_0_shard_0000.bin + latent_bucket_0_shard_0000.mmap
  latent_bucket_0_shard_0001.bin + latent_bucket_0_shard_0001.mmap
  ...

Usage:
    python shard_vae_encode.py \
        --image_dir  /workspace/output \
        --latent_dir /workspace/latents \
        --batch_size 128 \
        --num_workers 8
"""

import os
import time
import struct
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKL

# Constants
ENTRY_FMT  = '<Q I H H B 3x I'   # 8+4+2+2+1+3pad+4 = 24 bytes
ENTRY_SIZE = struct.calcsize('<Q I H H B 3x I')  # = 24

BUCKET_DIMS = {
    0: (384, 704),
    1: (448, 576),
    2: (512, 512),
    3: (576, 448),
    4: (704, 384),
}

def shard_bin_path(image_dir, bucket_idx, shard_idx):
    return os.path.join(image_dir, f"bucket_{bucket_idx}_shard_{shard_idx:04d}.bin")

def shard_mmap_path(image_dir, bucket_idx, shard_idx):
    return os.path.join(image_dir, f"bucket_{bucket_idx}_shard_{shard_idx:04d}.mmap")

def latent_bin_path(latent_dir, bucket_idx, shard_idx):
    return os.path.join(latent_dir, f"latent_bucket_{bucket_idx}_shard_{shard_idx:04d}.bin")

def latent_mmap_path(latent_dir, bucket_idx, shard_idx):
    return os.path.join(latent_dir, f"latent_bucket_{bucket_idx}_shard_{shard_idx:04d}.mmap")

def is_shard_closed(image_dir, bucket_idx, shard_idx, summary_path):
    next_exists = os.path.exists(shard_bin_path(image_dir, bucket_idx, shard_idx + 1))
    done        = os.path.exists(summary_path)
    return next_exists or done

def is_shard_encoded(latent_dir, bucket_idx, shard_idx):
    return os.path.exists(latent_bin_path(latent_dir, bucket_idx, shard_idx))


class ShardDataset(Dataset):
    def __init__(self, bin_path, mmap_path, W, H):
        self.W = W
        self.H = H
        mmap_size       = os.path.getsize(mmap_path)
        self.num_images = mmap_size // ENTRY_SIZE
        self._idx = np.memmap(mmap_path, dtype=np.uint8, mode='r', shape=(mmap_size,))
        self._bin = open(bin_path, 'rb')

    def __len__(self):
        return self.num_images

    def __getitem__(self, i):
        byte_off = i * ENTRY_SIZE
        raw      = bytes(self._idx[byte_off: byte_off + ENTRY_SIZE])
        offset, length, width, height, bucket, _reserved = struct.unpack(ENTRY_FMT, raw)
        self._bin.seek(offset)
        pixels = self._bin.read(length)
        img    = np.frombuffer(pixels, dtype=np.uint8).copy().reshape(height, width, 3)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        return (tensor / 127.5) - 1.0

    def __del__(self):
        try: self._bin.close()
        except: pass


class ShardLatentWriter:
    def __init__(self, latent_dir, bucket_idx, shard_idx):
        os.makedirs(latent_dir, exist_ok=True)
        W, H        = BUCKET_DIMS[bucket_idx]
        self.lw     = W // 8
        self.lh     = H // 8
        self.bucket = bucket_idx
        self.bpl    = self.lw * self.lh * 16 * 2  # bf16 bytes per latent

        self._bin_fd  = os.open(latent_bin_path(latent_dir, bucket_idx, shard_idx),
                                os.O_WRONLY | os.O_CREAT, 0o644)
        self._mmap_fd = os.open(latent_mmap_path(latent_dir, bucket_idx, shard_idx),
                                os.O_WRONLY | os.O_CREAT, 0o644)
        self._bin_off  = 0
        self._mmap_off = 0

    def write_batch(self, latents: torch.Tensor):
        B   = latents.shape[0]
        raw = latents.contiguous().cpu().view(torch.uint16).numpy().tobytes()
        os.pwrite(self._bin_fd, raw, self._bin_off)

        idx_buf = bytearray(B * ENTRY_SIZE)
        for i in range(B):
            struct.pack_into(ENTRY_FMT, idx_buf, i * ENTRY_SIZE,
                self._bin_off + i * self.bpl,
                self.bpl, self.lw, self.lh, self.bucket, 0)
        os.pwrite(self._mmap_fd, bytes(idx_buf), self._mmap_off)

        self._bin_off  += len(raw)
        self._mmap_off += B * ENTRY_SIZE

    def close(self):
        os.fsync(self._bin_fd);  os.close(self._bin_fd)
        os.fsync(self._mmap_fd); os.close(self._mmap_fd)


def encode_shard(vae, image_dir, latent_dir, bucket_idx, shard_idx, batch_size, num_workers):
    W, H   = BUCKET_DIMS[bucket_idx]
    lw, lh = W // 8, H // 8

    dataset = ShardDataset(
        shard_bin_path(image_dir, bucket_idx, shard_idx),
        shard_mmap_path(image_dir, bucket_idx, shard_idx),
        W, H
    )
    print(f"     shard {shard_idx:04d}: {len(dataset):,} images → {lw}x{lh}x16")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
        shuffle=False,
    )

    writer    = ShardLatentWriter(latent_dir, bucket_idx, shard_idx)
    processed = 0
    t_start   = time.perf_counter()

    with torch.inference_mode():
        for batch in loader:
            B       = batch.shape[0]
            batch   = batch.to('cuda', dtype=torch.bfloat16, non_blocking=True)
            latents = vae.encode(batch).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            writer.write_batch(latents)
            processed += B
            elapsed = time.perf_counter() - t_start
            rate    = processed / elapsed if elapsed > 0 else 0
            print(f"\r     [{processed:>8,}/{len(dataset):,}] {rate:6.0f} img/s",
                  end="", flush=True)

    print()
    writer.close()
    print(f"     shard {shard_idx:04d}: done")


def get_all_closed_shards(image_dir, latent_dir, buckets, summary_path):
    """Scan all buckets and return list of (bucket_idx, shard_idx) that are
    closed and not yet encoded, in order of shard_idx."""
    ready = []
    for b in buckets:
        shard_idx = 0
        while True:
            bin_path = shard_bin_path(image_dir, b, shard_idx)
            if not os.path.exists(bin_path):
                break  # no more shards for this bucket yet
            if not is_shard_encoded(latent_dir, b, shard_idx):
                if is_shard_closed(image_dir, b, shard_idx, summary_path):
                    ready.append((b, shard_idx))
            shard_idx += 1
    return ready


def all_buckets_done(image_dir, latent_dir, buckets, summary_path):
    """Returns True only when preprocessor is done AND all shards encoded."""
    if not os.path.exists(summary_path):
        return False
    for b in buckets:
        shard_idx = 0
        while True:
            bin_path = shard_bin_path(image_dir, b, shard_idx)
            if not os.path.exists(bin_path):
                break
            if not is_shard_encoded(latent_dir, b, shard_idx):
                return False
            shard_idx += 1
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir",      required=True)
    parser.add_argument("--latent_dir",     required=True)
    parser.add_argument("--model",          default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--batch_size",     type=int,   default=32)
    parser.add_argument("--num_workers",    type=int,   default=4)
    parser.add_argument("--check_interval", type=float, default=5.0)
    parser.add_argument("--buckets",        type=str,   default="0,1,2,3,4")
    args = parser.parse_args()

    buckets      = [int(b) for b in args.buckets.split(",")]
    summary_path = os.path.join(args.image_dir, "summary.json")

    print("=" * 50)
    print(" Flux VAE Encoder - Shard Mode (Multi-Bucket)")
    print(f" image_dir:      {args.image_dir}")
    print(f" latent_dir:     {args.latent_dir}")
    print(f" batch_size:     {args.batch_size}")
    print(f" num_workers:    {args.num_workers}")
    print(f" check_interval: {args.check_interval}s")
    print(f" done signal:    {summary_path}")
    print("=" * 50 + "\n")

    print("Loading Flux VAE...")
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.bfloat16,
    ).cuda().eval()
    vae.requires_grad_(False)
    print("VAE loaded.\n")

    t0 = time.perf_counter()

    # ── Single unified work loop across all buckets ───────────────────────
    while True:
        ready = get_all_closed_shards(image_dir=args.image_dir,
                                      latent_dir=args.latent_dir,
                                      buckets=buckets,
                                      summary_path=summary_path)

        if ready:
            for (bucket_idx, shard_idx) in ready:
                W, H = BUCKET_DIMS[bucket_idx]
                print(f"\n[bucket {bucket_idx} | shard {shard_idx:04d}] "
                      f"{W}x{H} → encoding...")
                encode_shard(vae, args.image_dir, args.latent_dir,
                             bucket_idx, shard_idx,
                             args.batch_size, args.num_workers)
        else:
            if all_buckets_done(args.image_dir, args.latent_dir,
                                buckets, summary_path):
                break
            print(f"\r  no closed shards ready, waiting {args.check_interval}s...",
                  end="", flush=True)
            time.sleep(args.check_interval)

    elapsed = time.perf_counter() - t0
    print(f"\n{'='*50}")
    print(f" All buckets done in {elapsed/3600:.2f} hours")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()