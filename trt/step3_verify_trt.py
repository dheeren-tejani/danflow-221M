"""
step3_verify_trt.py
Comprehensive numerical & visual parity test:
  Test A: Single-step v_pred parity at t = [50, 250, 500, 750, 950]
          (PyTorch FP32 vs PyTorch AMP FP16 vs TensorRT 11.5)
  Test B: Full 50-step Flow Matching generation comparison
          Outputs side-by-side PNG: [PyTorch AMP | TensorRT | 10x Abs Diff]

Usage:
    python step3_verify_trt.py ^
        --ckpt unet_final.pt ^
        --engine trt_artifacts/unet_mixed_fp16.engine ^
        --vocab tag_vocab.json ^
        --stats latent_stats.pt ^
        --out_dir trt_artifacts/verify
"""
from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from torch.amp import autocast
from torchvision.utils import save_image

from model_export_def import (
    BUCKET_LATENT_HW,
    BUCKET_TO_AR,
    LATENT_CHANNELS,
    LATENT_H,
    LATENT_W,
    NUM_TRAIN_TIMESTEPS,
    TIME_SHIFT,
    ModelConfig,
    UNetReference,
    encode_prompts_cpu,
    load_tag_encoder_and_vocab,
)
from trt_infer import TRTUNetRunner, decode_latents_taef1, sample_flow_matching_trt


@torch.no_grad()
def sample_flow_matching_pytorch(
    ref_unet: UNetReference,
    ctx_g: torch.Tensor,
    bmask_g: torch.Tensor,
    num_steps: int = 50,
    guidance_scale: float = 4.5,
    seed: int = 100,
    latent_hw: tuple = (LATENT_H, LATENT_W),
    time_shift: float = TIME_SHIFT,
    use_amp: bool = True,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, LATENT_CHANNELS, latent_hw[0], latent_hw[1]), generator=gen, device=device, dtype=torch.float32)

    u = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
    if time_shift != 1.0:
        u = u / (time_shift - (time_shift - 1.0) * u)
    ts_float = u * NUM_TRAIN_TIMESTEPS

    for step_idx in range(num_steps):
        t_int = int(ts_float[step_idx].item())
        dt = u[step_idx + 1] - u[step_idx]
        t_batch = torch.full((2 if guidance_scale > 1.0 else 1,), t_int, device=device, dtype=torch.long)

        if guidance_scale > 1.0:
            x_in = torch.cat([x, x], dim=0)
            with autocast("cuda", enabled=use_amp, dtype=torch.float16):
                v = ref_unet(x_in, t_batch, ctx_g, bmask_g)
            v_u, v_c = v.float().chunk(2, dim=0)
            v = v_u + guidance_scale * (v_c - v_u)
        else:
            with autocast("cuda", enabled=use_amp, dtype=torch.float16):
                v = ref_unet(x, t_batch, ctx_g, bmask_g).float()

        x = x + v * dt
    return x


def psnr(img_a: torch.Tensor, img_b: torch.Tensor) -> float:
    mse = F.mse_loss(img_a, img_b).item()
    if mse < 1e-12:
        return 99.99
    return 10.0 * math.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out_dir", default="trt_artifacts/verify")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--time_shift", type=float, default=TIME_SHIFT)
    ap.add_argument("--bucket", default="all", choices=["all", "0", "1", "2", "3", "4"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--neg", type=str, default=None, help="Optional negative prompt for parity verification")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    buckets = sorted(BUCKET_LATENT_HW.keys()) if args.bucket == "all" else [int(args.bucket)]

    prompt = (
        "solo, 1girl, upper_body, medium_hair, red_hair, ponytail, green_eyes, smile, looking_up, science_fiction, white_shorts, blue_bodysuit, jacket, lying, outdoors, sky, from_above, hair_over_one_eye, ahoge, open_mouth, blush, one_eye_closed, star-shaped_pupils, glowing_eyes, black-framed_eyewear, round_eyewear, gloves, headset, belt, rifle, earpiece, bone_hair_ornament, arm_support, arms_behind_head, arms_up, wind, sunset, cityscape, blurry_background, floating_hair, depth_of_field, hair_ornament, asymmetrical_bangs, fingernails, brooch, pocket"
    )

    unet_sd, tag_encoder, vocab, _ = load_tag_encoder_and_vocab(args.ckpt, args.vocab, use_ema=True)
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    neg_list = [args.neg] if (args.neg and args.neg.strip()) else None
    ctx_cpu, bmask_cpu, bias_cpu = encode_prompts_cpu(tag_encoder, vocab, [prompt], guidance_scale=args.cfg, negative_prompts=neg_list)

    timesteps = [50, 250, 500, 750, 950]
    probe_x_cpu = {}
    for b in buckets:
        lh, lw = BUCKET_LATENT_HW[b]
        torch.manual_seed(999 + b)
        probe_x_cpu[b] = torch.randn(2, LATENT_CHANNELS, lh, lw, dtype=torch.float32)

    # -------------------------------------------------------------------------
    # PHASE 1: PyTorch Reference (FP32 + AMP FP16) -> then free 100% of VRAM
    # -------------------------------------------------------------------------
    print(f"\n=== PHASE 1: PyTorch Reference (buckets={buckets}, shift={args.time_shift}, cfg={args.cfg}) ===")
    ref_unet = UNetReference(ModelConfig())
    ref_unet.load_state_dict(unet_sd, strict=True)
    del unet_sd
    gc.collect()
    ref_unet.eval().to(device)

    ctx_g   = ctx_cpu.to(device)
    bmask_g = bmask_cpu.to(device)

    pt_fp32_outs, pt_amp_outs = {}, {}
    lat_pt, t_pt = {}, {}
    with torch.no_grad():
        for b in buckets:
            hw = BUCKET_LATENT_HW[b]
            probe_x = probe_x_cpu[b].to(device)
            for t_val in timesteps:
                t_long = torch.tensor([t_val, t_val], device=device, dtype=torch.long)
                pt_fp32_outs[(b, t_val)] = ref_unet(probe_x, t_long, ctx_g, bmask_g).float().cpu()
                with autocast("cuda", enabled=True, dtype=torch.float16):
                    pt_amp_outs[(b, t_val)] = ref_unet(probe_x, t_long, ctx_g, bmask_g).float().cpu()
            del probe_x

            _ = sample_flow_matching_pytorch(
                ref_unet, ctx_g, bmask_g, num_steps=2, guidance_scale=args.cfg,
                seed=0, latent_hw=hw, time_shift=args.time_shift, use_amp=True, device=device,
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lat_pt[b] = sample_flow_matching_pytorch(
                ref_unet, ctx_g, bmask_g, num_steps=args.steps, guidance_scale=args.cfg,
                seed=args.seed + b, latent_hw=hw, time_shift=args.time_shift, use_amp=True, device=device,
            ).cpu()
            torch.cuda.synchronize()
            t_pt[b] = time.perf_counter() - t0
            print(f"  [PT] b{b} ({BUCKET_TO_AR[b]} {hw[0]}x{hw[1]}): {t_pt[b]:.2f}s")

    del ref_unet, ctx_g, bmask_g
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PHASE 2: TensorRT 11.5 Engine
    # -------------------------------------------------------------------------
    print("\n=== PHASE 2: TensorRT 11.5 Engine ===")
    trt_unet = TRTUNetRunner(args.engine, device=device)
    ctx_g  = ctx_cpu.to(device)
    bias_g = bias_cpu.to(device)

    trt_outs = {}
    lat_trt, t_trt = {}, {}
    with torch.no_grad():
        for b in buckets:
            hw = BUCKET_LATENT_HW[b]
            probe_x = probe_x_cpu[b].to(device)
            for t_val in timesteps:
                t_flt = torch.tensor([float(t_val), float(t_val)], device=device, dtype=torch.float32)
                out = trt_unet(probe_x, t_flt, ctx_g, bias_g).clone()
                torch.cuda.synchronize()
                trt_outs[(b, t_val)] = out.cpu()
            del probe_x

            _ = sample_flow_matching_trt(
                trt_unet, tag_encoder, vocab, [prompt], num_steps=2, guidance_scale=args.cfg,
                seed=0, time_shift=args.time_shift, latent_hw=hw, device=device, negative_prompts=neg_list
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lat_trt[b] = sample_flow_matching_trt(
                trt_unet, tag_encoder, vocab, [prompt], num_steps=args.steps, guidance_scale=args.cfg,
                seed=args.seed + b, time_shift=args.time_shift, latent_hw=hw, device=device, negative_prompts=neg_list
            ).cpu()
            torch.cuda.synchronize()
            t_trt[b] = time.perf_counter() - t0
            print(f"  [TRT] b{b} ({BUCKET_TO_AR[b]} {hw[0]}x{hw[1]}): {t_trt[b]:.2f}s")

    del trt_unet, ctx_g, bias_g
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PHASE 3: Numerical Report & Visual Comparison
    # -------------------------------------------------------------------------
    print("\n=== TEST A: Single-Step Velocity Parity (All Requested Buckets) ===")
    global_min_cos = 1.0
    for b in buckets:
        hw = BUCKET_LATENT_HW[b]
        print(f"\n[Bucket {b} | {BUCKET_TO_AR[b]} | latent={hw[0]}x{hw[1]}]")
        print(f"{'t':>5s} | {'TRT vs FP32 MAE':>15s} | {'TRT vs FP32 Max':>15s} | {'TRT vs FP32 Cos':>15s} | {'TRT vs AMP MAE':>14s}")
        print("-" * 76)
        for t_val in timesteps:
            a = pt_fp32_outs[(b, t_val)]
            m = pt_amp_outs[(b, t_val)]
            o = trt_outs[(b, t_val)]
            assert torch.isfinite(o).all(), f"FAIL: NaN/Inf detected in TRT output at b={b}, t={t_val}!"
            mae_fp32 = (a - o).abs().mean().item()
            max_fp32 = (a - o).abs().max().item()
            cos_fp32 = F.cosine_similarity(a.flatten(), o.flatten(), dim=0).item()
            mae_amp  = (m - o).abs().mean().item()
            global_min_cos = min(global_min_cos, cos_fp32)
            print(f"{t_val:5d} | {mae_fp32:15.6f} | {max_fp32:15.6f} | {cos_fp32:15.7f} | {mae_amp:14.6f}")

    # Decode 50-step latents with TAEF1
    vae = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.float16).to(device).eval()
    print("\n=== TEST B: Full 50-Step Image Parity & Speed ===")
    global_min_lat_cos = 1.0
    for b in buckets:
        img_pt  = decode_latents_taef1(lat_pt[b].to(device), vae, stats).cpu()
        img_trt = decode_latents_taef1(lat_trt[b].to(device), vae, stats).cpu()
        diff_10x = ((img_pt - img_trt).abs() * 10.0).clamp(0.0, 1.0)

        lat_cos = F.cosine_similarity(lat_pt[b].flatten(), lat_trt[b].flatten(), dim=0).item()
        img_mae_255 = (img_pt - img_trt).abs().mean().item() * 255.0
        img_psnr = psnr(img_pt, img_trt)
        global_min_lat_cos = min(global_min_lat_cos, lat_cos)

        save_image(img_pt,  out_dir / f"pytorch_amp_b{b}.png")
        save_image(img_trt, out_dir / f"tensorrt_b{b}.png")
        save_image(torch.cat([img_pt, img_trt, diff_10x], dim=0), out_dir / f"compare_pt_vs_trt_b{b}.png", nrow=3)

        print(f"  b{b} ({BUCKET_TO_AR[b]:4s}) | lat_cos={lat_cos:.6f} | MAE={img_mae_255:.2f}/255 | "
              f"PSNR={img_psnr:.2f} dB | PT={t_pt[b]:.2f}s | TRT={t_trt[b]:.2f}s ({t_pt[b]/t_trt[b]:.2f}x) "
              f"-> compare_pt_vs_trt_b{b}.png")

    if global_min_cos > 0.9998 and global_min_lat_cos > 0.99:
        print(f"\nVERDICT: PASS — All {len(buckets)} bucket(s) numerically healthy with zero melting! "
              f"(min_step_cos={global_min_cos:.7f}, min_50step_cos={global_min_lat_cos:.6f})")
    elif global_min_cos > 0.999:
        print(f"\nVERDICT: ACCEPTABLE — Inspect compare_pt_vs_trt_b*.png visually. "
              f"(min_step_cos={global_min_cos:.7f}, min_50step_cos={global_min_lat_cos:.6f})")
    else:
        print(f"\nVERDICT: WARNING — Drift detected (min_step_cos={global_min_cos:.7f})! "
              "Re-export with --precision bf16 (zero overflow risk on RTX 3050).")


if __name__ == "__main__":
    main()