"""
step2_build_trt_engine.py
Builds a single strongly-typed TensorRT 11.5 engine with 5 Optimization Profiles
(one per aspect-ratio bucket) — zero 88x88 VRAM waste, optimal per-bucket tactics.

NOTE: Intentionally does NOT import torch so PyTorch's CUDA context does not
consume VRAM on a 4 GB RTX 3050 during TensorRT tactic search.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import tensorrt as trt

BUCKET_LATENT_HW = {
    0: (88, 48),  # 9:16  (384x704)
    1: (72, 56),  # 3:4   (448x576)
    2: (64, 64),  # 1:1   (512x512)
    3: (56, 72),  # 4:3   (576x448)
    4: (48, 88),  # 16:9  (704x384)
}
BUCKET_TO_AR = {0: "9:16", 1: "3:4", 2: "1:1", 3: "4:3", 4: "16:9"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Path to strongly-typed unet_mixed_fp16.onnx")
    ap.add_argument("--engine", required=True, help="Output .engine path")
    ap.add_argument("--max_batch", type=int, default=8)
    ap.add_argument("--opt_batch", type=int, default=8)
    ap.add_argument("--workspace_mb", type=int, default=2048)
    ap.add_argument("--opt_level", type=int, default=5)
    ap.add_argument("--timing_cache", default="trt_artifacts_ft5b/trt_timing.cache")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    logger = trt.Logger(trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO)
    builder = trt.Builder(logger)

    # CRITICAL: STRONGLY_TYPED strictly preserves ONNX FP16/FP32 boundaries (prevents melted blobs)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(f"[ONNX Parser Error {i}] {parser.get_error(i)}")
        raise RuntimeError(f"Failed to parse ONNX: {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mb * 1024 * 1024)
    config.builder_optimization_level = args.opt_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    # Load or initialize timing cache
    tc_path = Path(args.timing_cache)
    tc_path.parent.mkdir(parents=True, exist_ok=True)
    tc_bytes = tc_path.read_bytes() if tc_path.exists() else b""
    timing_cache = config.create_timing_cache(tc_bytes)
    config.set_timing_cache(timing_cache, ignore_mismatch=False)

    # Register 5 optimization profiles (Profile idx == Bucket idx 0..4), static (H, W) per profile
    for b, (lh, lw) in sorted(BUCKET_LATENT_HW.items()):
        prof = builder.create_optimization_profile()
        prof.set_shape("x",         (1, 16, lh, lw), (args.opt_batch, 16, lh, lw), (args.max_batch, 16, lh, lw))
        prof.set_shape("t",         (1,),            (args.opt_batch,),            (args.max_batch,))
        prof.set_shape("context",   (1, 8, 768),     (args.opt_batch, 64, 768),    (args.max_batch, 96, 768))
        prof.set_shape("attn_bias", (1, 1, 1, 8),    (args.opt_batch, 1, 1, 64),   (args.max_batch, 1, 1, 96))
        idx = config.add_optimization_profile(prof)
        print(f"[build] Profile {idx} -> b{b} ({BUCKET_TO_AR[b]}): latent=({lh}, {lw}), batch=1..{args.max_batch}")

    print(f"[build] Compiling 5-profile strongly-typed engine (opt_level={args.opt_level}, workspace={args.workspace_mb} MB)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed!")

    out_path = Path(args.engine)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(serialized))
    tc_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    print(f"[build] Saved engine -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    # Post-build audit: verify 5 profiles, activation footprint, and FP16/FP32 layer split
    try:
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(bytes(serialized))
        mem_bytes = getattr(engine, "device_memory_size_v2", getattr(engine, "device_memory_size", 0))
        info = json.loads(
            engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        )
        prec_counts = Counter(layer.get("Precision", "?") for layer in info.get("Layers", []))
        print(f"[audit] Engine profiles     : {engine.num_optimization_profiles}")
        print(f"[audit] Activation pool VRAM: {mem_bytes / 1e6:.1f} MB")
        print(f"[audit] Layer precisions    : {dict(prec_counts)}")
    except Exception as e:
        print(f"[audit] Engine saved, but post-build inspector skipped ({e})")


if __name__ == "__main__":
    main()
