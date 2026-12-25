"""
step1_export_onnx.py
Exports EMA UNet weights into a strongly-typed mixed-precision ONNX graph
tailored for TensorRT 11.5 (no weak-typing flags needed).

Usage:
    python step1_export_onnx.py ^
        --ckpt unet_final.pt ^
        --vocab tag_vocab.json ^
        --out_dir trt_artifacts ^
        --precision fp16 ^
        --max_batch 2
"""
from __future__ import annotations

import argparse
import gc
from collections import Counter
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F
from torch.amp import autocast

from model_export_def import (
    BUCKET_LATENT_HW,
    BUCKET_TO_AR,
    LATENT_CHANNELS,
    LATENT_H,
    LATENT_W,
    ModelConfig,
    UNetReference,
    UNetTRTExport,
    encode_prompts_cpu,
    load_tag_encoder_and_vocab,
)


def audit_onnx_precisions(onnx_path: Path):
    print("\n[audit] Inspecting exported ONNX graph...")
    onnx.checker.check_model(str(onnx_path))
    model = onnx.load(str(onnx_path), load_external_data=False)

    dtype_names = {
        onnx.TensorProto.FLOAT:    "FP32",
        onnx.TensorProto.FLOAT16:  "FP16",
        onnx.TensorProto.BFLOAT16: "BF16",
        onnx.TensorProto.INT32:    "INT32",
        onnx.TensorProto.INT64:    "INT64",
        onnx.TensorProto.BOOL:     "BOOL",
    }

    init_counts = Counter()
    init_bytes = Counter()
    for init in model.graph.initializer:
        dt = dtype_names.get(init.data_type, str(init.data_type))
        numel = 1
        for d in init.dims:
            numel *= d
        bpe = 2 if dt in ("FP16", "BF16") else (8 if dt == "INT64" else 4)
        init_counts[dt] += 1
        init_bytes[dt] += numel * bpe

    op_counts = Counter(n.op_type for n in model.graph.node)

    print("[audit] ONNX check_model: PASSED")
    print("[audit] Graph inputs:")
    for inp in model.graph.input:
        dt = dtype_names.get(inp.type.tensor_type.elem_type, "?")
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"    {inp.name:12s}  dtype={dt:5s}  shape={dims}")
    print("[audit] Graph outputs:")
    for out in model.graph.output:
        dt = dtype_names.get(out.type.tensor_type.elem_type, "?")
        dims = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"    {out.name:12s}  dtype={dt:5s}  shape={dims}")

    print("[audit] Initializers by dtype:")
    for dt, cnt in init_counts.items():
        print(f"    {dt:6s}: {cnt:4d} tensors  ({init_bytes[dt] / 1e6:7.2f} MB)")

    print("[audit] Key op counts:",
          {k: op_counts[k] for k in ("Conv", "ConvTranspose", "MatMul", "Gemm", "GroupNormalization", "Softmax", "Cast") if k in op_counts})

    x_inp = next(inp for inp in model.graph.input if inp.name == "x")
    x_dims = [d.dim_param or d.dim_value for d in x_inp.type.tensor_type.shape.dim]
    if not (isinstance(x_dims[2], str) and isinstance(x_dims[3], str) and x_dims[2] != x_dims[3]):
        raise RuntimeError(
            f"ONNX input 'x' spatial dims are not distinct dynamic symbols: {x_dims}! "
            "Check dynamic_shapes / dynamic_axes."
        )
    print(f"[audit] Dynamic spatial axes verified: x={x_dims}")


@torch.no_grad()
def pre_export_parity_check(unet_sd, export_unet, ctx, bmask, bias, device):
    """Compare UNetReference (FP32 & AMP FP16) vs UNetTRTExport across ALL 5 buckets."""
    print("\n[parity] Running pre-export PyTorch parity check across all 5 buckets...")
    cfg = ModelConfig()
    ref_unet = UNetReference(cfg)
    ref_unet.load_state_dict(unet_sd, strict=True)
    ref_unet.eval().to(device)

    t_long = torch.tensor([500, 500], device=device, dtype=torch.long)
    t_flt  = t_long.float()
    ctx_g  = ctx.to(device)
    bmask_g = bmask.to(device)
    bias_g  = bias.to(device)

    xs_cpu, ref_fp32, ref_amp = {}, {}, {}
    for b, (lh, lw) in sorted(BUCKET_LATENT_HW.items()):
        torch.manual_seed(123 + b)
        x_cpu = torch.randn(2, LATENT_CHANNELS, lh, lw, dtype=torch.float32)
        xs_cpu[b] = x_cpu
        x = x_cpu.to(device)
        ref_fp32[b] = ref_unet(x, t_long, ctx_g, bmask_g).float().cpu()
        with autocast("cuda", enabled=True, dtype=torch.float16):
            ref_amp[b] = ref_unet(x, t_long, ctx_g, bmask_g).float().cpu()
        del x

    # Free ref_unet immediately (4 GB VRAM hygiene)
    del ref_unet, bmask_g
    gc.collect()
    torch.cuda.empty_cache()

    export_unet.to(device).eval()

    def stats(name, a, b):
        diff = (a - b).abs()
        cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        print(f"    {name:30s}  max={diff.max():.6f}  mean={diff.mean():.6f}  cos={cos:.7f}")
        assert torch.isfinite(b).all(), f"{name} produced NaN/Inf!"
        return cos

    min_cos_exp = 1.0
    for b, (lh, lw) in sorted(BUCKET_LATENT_HW.items()):
        x = xs_cpu[b].to(device)
        v_exp = export_unet(x, t_flt, ctx_g, bias_g).float().cpu()
        del x
        print(f"  [b{b} {BUCKET_TO_AR[b]} latent={lh}x{lw}]")
        stats("Ref FP32 vs Ref AMP(FP16)", ref_fp32[b], ref_amp[b])
        cos_exp = stats("Ref FP32 vs Export(Mixed)", ref_fp32[b], v_exp)
        stats("Ref AMP  vs Export(Mixed)", ref_amp[b], v_exp)
        min_cos_exp = min(min_cos_exp, cos_exp)

    if min_cos_exp < 0.9995:
        raise RuntimeError(f"Pre-export cosine similarity too low ({min_cos_exp:.6f})! Aborting export.")
    print(f"[parity] Pre-export 5-bucket parity PASSED! (min_cos={min_cos_exp:.7f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to unet_final.pt or unet_best.pt")
    ap.add_argument("--vocab", required=True, help="Path to tag_vocab.json")
    ap.add_argument("--out_dir", default="trt_artifacts")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--max_batch", type=int, default=2,
                    help="Max batch size (2 = 1 image with CFG; 4 = 2 images with CFG)")
    ap.add_argument("--opset", type=int, default=20)
    ap.add_argument("--legacy_export", action="store_true",
                    help="Fallback to legacy TorchScript ONNX exporter (dynamo=False)")
    ap.add_argument("--no_ema", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for FP16 export."

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    low_dtype = dtype_map[args.precision]

    # 1. Load EMA weights & save standalone TagEncoder weights for fast inference
    unet_sd, tag_encoder, vocab, step = load_tag_encoder_and_vocab(
        args.ckpt, args.vocab, use_ema=not args.no_ema
    )
    tag_out = out_dir / "tag_encoder_ema.pt"
    torch.save({
        "state_dict": tag_encoder.state_dict(),
        "vocab_size": len(vocab),
        "step": step,
    }, tag_out)
    print(f"[save] Saved standalone TagEncoder -> {tag_out}")

    # Real conditioning tensor for parity check & dummy trace
    test_prompt = (
        "1girl, solo, looking at viewer, smile, blush, long hair, black hair, "
        "blue eyes, dress, outdoors, blue sky, cloud, day, upper body"
    )
    ctx_cpu, bmask_cpu, bias_cpu = encode_prompts_cpu(tag_encoder, vocab, [test_prompt], guidance_scale=5.0)
    del tag_encoder
    gc.collect()

    # 2. Build strongly-typed mixed-precision export UNet
    cfg = ModelConfig()
    export_unet = UNetTRTExport(cfg, low_dtype=low_dtype)
    export_unet.load_state_dict(unet_sd, strict=True)
    export_unet.cast_mixed_precision()
    export_unet.eval()

    # 3. Verify numerical parity BEFORE exporting ONNX
    pre_export_parity_check(unet_sd, export_unet, ctx_cpu, bmask_cpu, bias_cpu, device)
    del unet_sd
    gc.collect()

    # 4. Prepare dummy inputs (batch=2, seq_len=32 — both >= 2 avoids 0/1 broadcast specialization)
    dummy_x    = torch.randn(2, LATENT_CHANNELS, LATENT_H, LATENT_W, device=device, dtype=torch.float32)
    dummy_t    = torch.tensor([500.0, 500.0], device=device, dtype=torch.float32)
    dummy_ctx  = torch.randn(2, 32, cfg.context_dim, device=device, dtype=torch.float32)
    dummy_bias = torch.zeros(2, 1, 1, 32, device=device, dtype=torch.float32)
    dummy_bias[:, :, :, 16:] = -1e9

    onnx_path = out_dir / f"unet_mixed_{args.precision}.onnx"
    print(f"\n[export] Exporting strongly-typed mixed-{args.precision.upper()} ONNX -> {onnx_path}")

    with torch.inference_mode():
        if not args.legacy_export:
            batch_dim = torch.export.Dim("batch", min=1, max=args.max_batch)
            seq_dim   = torch.export.Dim("seq_len", min=8, max=cfg.tag_max_len)
            h_div8    = torch.export.Dim("h_div8", min=6, max=11)  # 48..88 (step 8)
            w_div8    = torch.export.Dim("w_div8", min=6, max=11)  # 48..88 (step 8)
            dynamic_shapes = {
                "x":         {0: batch_dim, 2: 8 * h_div8, 3: 8 * w_div8},
                "t":         {0: batch_dim},
                "context":   {0: batch_dim, 1: seq_dim},
                "attn_bias": {0: batch_dim, 3: seq_dim},
            }
            torch.onnx.export(
                export_unet,
                (dummy_x, dummy_t, dummy_ctx, dummy_bias),
                f=str(onnx_path),
                input_names=["x", "t", "context", "attn_bias"],
                output_names=["v_pred"],
                opset_version=args.opset,
                dynamo=True,
                dynamic_shapes=dynamic_shapes,
                external_data=False,
                optimize=True,
            )
        else:
            torch.onnx.export(
                export_unet,
                (dummy_x, dummy_t, dummy_ctx, dummy_bias),
                f=str(onnx_path),
                input_names=["x", "t", "context", "attn_bias"],
                output_names=["v_pred"],
                opset_version=18,
                dynamo=False,
                do_constant_folding=True,
                dynamic_axes={
                    "x":         {0: "batch", 2: "latent_h", 3: "latent_w"},
                    "t":         {0: "batch"},
                    "context":   {0: "batch", 1: "seq_len"},
                    "attn_bias": {0: "batch", 3: "seq_len"},
                    "v_pred":    {0: "batch", 2: "latent_h", 3: "latent_w"},
                },
            )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[export] Done! File size: {size_mb:.1f} MB")

    # Free GPU before ONNX checker loads CPU protobuf
    del export_unet, dummy_x, dummy_t, dummy_ctx, dummy_bias
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Audit ONNX precision map
    audit_onnx_precisions(onnx_path)


if __name__ == "__main__":
    main()