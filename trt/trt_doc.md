### `trt/README.md`

```markdown
[← Back to Main README](../README.md)

# Local Deployment — Strongly-Typed 5-Profile TensorRT 11.5 Pipeline

Running a 221M-parameter 5-bucket Flow Matching UNet locally on a **4 GB VRAM consumer GPU** (such as a laptop RTX 3050) without melting outputs or OOMing requires more than flipping `--fp16` on an ONNX export. Standard weak-typed TensorRT FP16 builds aggressively fuse and downcast `GroupNorm`, `RMSNorm`, `Softmax`, and attention `QK^T` matmuls—which routinely causes FP16 overflow and "melted blob" generations on diffusion models.

This pipeline solves both **numerical stability** and **4 GB VRAM hygiene** end-to-end across four scripts:

| File | Role |
| :--- | :--- |
| [`model_export_def.py`](model_export_def.py) | Exact `TagEncoder` (CPU FP32), `UNetReference` (ground truth), and strongly-typed mixed-precision `UNetTRTExport`. |
| [`step1_export_onnx.py`](step1_export_onnx.py) | Extracts EMA weights, runs a 5-bucket PyTorch parity check, exports dynamic-shape mixed-precision ONNX, and audits graph dtypes. |
| [`step2_build_trt_engine.py`](step2_build_trt_engine.py) | Compiles a single strongly-typed TensorRT 11.5 `.engine` with **5 dedicated Optimization Profiles** (one per aspect-ratio bucket). |
| [`step3_verify_trt.py`](step3_verify_trt.py) | Verifies single-step velocity parity (`t = 50..950`) and full 50-step image parity (`PSNR`, `MAE`, `10×` diff PNGs) + speedup vs. PyTorch. |
| [`trt_infer.py`](trt_infer.py) | Zero-copy `execute_async_v3` inference runner with one-shot batch CLI, interactive REPL, `--split_cfg`, and JSON metadata sidecars. |

---

## Key Engineering Decisions

### 1. Strongly-Typed Mixed Precision (Zero Melted Blobs)
Instead of relying on TensorRT's legacy weak-typing heuristics, precision boundaries are baked directly into `UNetTRTExport.cast_mixed_precision()` and enforced via `trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED`:

* **FP16 / BF16 (Tensor Cores):** All `Conv2d`, `ConvTranspose2d`, and `Linear` layers inside the UNet trunk (`conv_in`, `down_blocks`, `mid1/mid_attn/mid2`, `up_blocks`), plus attention `QK^T` and `P·V` matmuls.
* **FP32 (Double-Locked):**
  * `time_embed` and the final `out` velocity head (keeps Euler ODE integration in full FP32).
  * All `GroupNorm(32)` layers.
  * Explicit `RMSNorm` (`x * rsqrt(mean(x²) + 1e-6) * w`) using universal ONNX ops—avoiding FP16 `x²` overflow—with `1/√d` pre-scaling applied to `q` in FP32 *before* casting to FP16 so `QK^T` never overflows.
  * Attention `Softmax` and the additive cross-attention padding mask (`attn_bias`: `0.0` valid, `-1e9` pad, replacing boolean masks for clean ONNX/TRT lowering).
* **BF16 Fallback:** If a checkpoint ever has weights near FP16's `65,504` ceiling, `step1_export_onnx.py` flags it automatically and supports `--precision bf16` out of the box.

### 2. Five Optimization Profiles (No `88×88` VRAM Waste)
A single dynamic profile spanning `H ∈ [48, 88]` and `W ∈ [48, 88]` forces TensorRT to size scratchpads for an `88×88` worst-case canvas—nearly **2×** the actual latent area of every bucket. Instead, `step2_build_trt_engine.py` compiles **five static-`(H, W)` profiles** inside one `.engine` file (`Profile idx == Bucket idx 0..4`):

| Profile / Bucket | Aspect Ratio | Latent `(H, W)` | Batch Range (`1..max_batch`) | Tag `seq_len` (`min / opt / max`) |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `9:16` | `(88, 48)` | `1 .. 8` (up to 4 imgs w/ CFG) | `8 / 64 / 96` |
| `1` | `3:4` | `(72, 56)` | `1 .. 8` | `8 / 64 / 96` |
| `2` | `1:1` | `(64, 64)` | `1 .. 8` | `8 / 64 / 96` |
| `3` | `4:3` | `(56, 72)` | `1 .. 8` | `8 / 64 / 96` |
| `4` | `16:9` | `(48, 88)` | `1 .. 8` | `8 / 64 / 96` |

At runtime, `TRTUNetRunner` inspects `(latent_h, latent_w)` and switches profiles automatically via `set_optimization_profile_async`.

### 3. 4 GB VRAM Hygiene Throughout
* **Zero-PyTorch Engine Build:** `step2_build_trt_engine.py` intentionally **never imports `torch`** so PyTorch's CUDA context does not consume VRAM during TensorRT tactic search (`opt_level=5`, `workspace=2048 MB`, persistent `trt_timing.cache`).
* **CPU Tag Encoding (`0 MB` VRAM):** `TagEncoder` is split out into `tag_encoder_ema.pt` and runs once per prompt on CPU in FP32 (`<3 ms`).
* **Zero-Copy Execution & 1-by-1 VAE Decode:** `TRTUNetRunner` binds PyTorch CUDA tensor `data_ptr()` pointers directly into `execute_async_v3` on a dedicated CUDA stream. `decode_latents_taef1` decodes latents one image at a time through FP16 `madebyollin/taef1` so 4-image batches never spike VRAM.
* **Sequential CFG Fallback (`--split_cfg`):** Runs uncond and cond passes sequentially to halve UNet batch VRAM on tight GPUs.

---

## End-to-End Build & Verification

*(Assumes you have installed the `trt` extra via `uv sync --extra trt` and downloaded a checkpoint + `tag_vocab.json` + `latent_stats.pt` into `./model`.)*

### Step 1 — Export Strongly-Typed Mixed-FP16 ONNX
Exports `tag_encoder_ema.pt` and `unet_mixed_fp16.onnx`, runs a 5-bucket PyTorch parity gate (`min_cos >= 0.9995`), and audits the ONNX graph's precisions and dynamic axes:

```bash
uv run python trt/step1_export_onnx.py \
    --ckpt model/danflow-221M-rl.pt \
    --vocab model/tag_vocab.json \
    --out_dir trt_artifacts \
    --precision fp16 \
    --max_batch 8

```

*(Pass `--legacy_export` if you need the TorchScript opset-18 exporter fallback instead of `dynamo=True` opset-20.)*

### Step 2 — Build the 5-Profile TensorRT Engine

Compiles the ONNX graph into a single multi-profile `.engine` and prints a post-build layer precision and activation-pool audit:

```bash
uv run python trt/step2_build_trt_engine.py \
    --onnx trt_artifacts/unet_mixed_fp16.onnx \
    --engine trt_artifacts/unet_mixed_fp16_b8.engine \
    --max_batch 8 \
    --opt_batch 8 \
    --workspace_mb 2048 \
    --opt_level 5

```

### Step 3 — Verify Numerical & Visual Parity vs. PyTorch

Runs PyTorch first (then frees 100% of VRAM) and TensorRT second, checking single-step velocity parity at `t = [50, 250, 500, 750, 950]` and full 50-step Flow Matching generation across all 5 buckets:

```bash
uv run python trt/step3_verify_trt.py \
    --ckpt model/danflow-221M-rl.pt \
    --engine trt_artifacts/unet_mixed_fp16_b8.engine \
    --vocab model/tag_vocab.json \
    --stats model/latent_stats.pt \
    --out_dir trt_artifacts/verify \
    --steps 50 \
    --cfg 4.5 \
    --bucket all

```

Outputs `compare_pt_vs_trt_b{0..4}.png` (`[PyTorch AMP | TensorRT | 10× Abs Diff]`) along with per-bucket cosine similarity, pixel MAE (`/255`), PSNR, and wall-clock speedup. Passes when `min_step_cos > 0.9998` and `min_50step_cos > 0.99`.

---

## Running Inference (`trt_infer.py`)

### One-Shot Generation

```bash
uv run python trt/trt_infer.py \
    --engine trt_artifacts/unet_mixed_fp16_b8.engine \
    --tag_encoder trt_artifacts/tag_encoder_ema.pt \
    --vocab model/tag_vocab.json \
    --stats model/latent_stats.pt \
    --prompt "1girl, solo, smile, long hair, black hair, blue eyes, outdoors, blue sky" \
    --neg "blurry, bad_anatomy, bad_feet, extra_arms" \
    --ar 3:4 --steps 50 --cfg 4.5 --num_images 4 --seed 42 \
    --timestamped --out_dir ./inference_outputs

```

### Interactive REPL Mode

Omit `--prompt` (or pass `--interactive`) to keep the engine and TAEF1 warm in VRAM while iterating on tags and settings live:

```bash
uv run python trt/trt_infer.py \
    --engine trt_artifacts/unet_mixed_fp16_b8.engine \
    --tag_encoder trt_artifacts/tag_encoder_ema.pt \
    --vocab model/tag_vocab.json \
    --stats model/latent_stats.pt \
    --interactive --out_dir ./inference_outputs

```

Inside the REPL, type any comma-separated Danbooru tags to generate, or adjust parameters on the fly: `ar=16:9` (or `b=0..4`), `shift=1.5`, `cfg=4.5`, `steps=50`, `seed=42` (`-1` for random), `n=4`, `neg=<tags>`, `split_cfg=1|0`, `save_dir=<path>`. Every generation reports dropped out-of-vocab tags upfront and saves individual PNGs, a grid PNG, and a JSON sidecar with hardware, timing, VRAM, and tag metadata.

---

## Notes & Caveats

* **GPU-Specific Engines:** TensorRT `.engine` files are tied to the exact GPU architecture (SM version) and TensorRT version they were built on—never share `.engine` binaries across different GPUs; always build locally via Steps 1–2.
* **Checkpoint Format:** `step1_export_onnx.py` and `step3_verify_trt.py` load `.pt` checkpoints containing `ema_state_dict` / `model_state_dict` (if using the `.safetensors` weights from Hugging Face, load them directly or convert via `safetensors.torch.load_file`).