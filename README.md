# danflow-221M

A **221M-parameter** Danbooru-tag-conditioned Flow Matching UNet trained completely from scratch on 16-channel FLUX VAE latents—entirely on Kaggle's free `2× NVIDIA Tesla T4` GPUs (`~369` active training hours / `~738` T4 GPU-hours across four phases).

No pretrained diffusion backbone. No runtime CLIP text encoder. Just random weights, a native `10,832`-tag Transformer trained end-to-end inside the UNet, five native aspect ratios (`9:16`, `3:4`, `1:1`, `4:3`, `16:9`), post-training with DiffusionNFT RL and Path A SCFM distillation, a mixed-FP16 TensorRT inference pipeline, and a local FastAPI + React studio UI.

* **Model Weights, Logs & Training Samples:** [Hugging Face — dheeren-tejani/danflow-221M](https://huggingface.co/dheeren-tejani/danflow-221M)
* **Pretraining Dataset (Public):** [Hugging Face — dheeren-tejani/dit_latents](https://huggingface.co/datasets/dheeren-tejani/dit_latents)
* **License:** [Apache-2.0](LICENSE)

<!-- Replace with a local image path in this repo or the HF resolve URL -->
![danflow-221M 5-Bucket Showcase](https://huggingface.co/dheeren-tejani/danflow-221M/resolve/main/assets/showcase.png)
*Curated outputs across all five aspect-ratio buckets (`50` Euler steps, `cfg=4.5`, `time_shift=1.5`, with negative prompting).*

---

## Training Pipeline & Phase Write-Ups

Each stage lives in its own folder with its training scripts, diagnostic plots, and a full engineering write-up. Raw training logs, checkpoints, and step-by-step sample grids are hosted on [Hugging Face](https://huggingface.co/dheeren-tejani/danflow-221M) to keep this repository lightweight.

| Phase | Folder & Write-Up | Data & Compute (`2× T4`) | Headline Result |
| :--- | :--- | :--- | :--- |
| **1. Pretraining** | [`pretraining/`](pretraining/phase1.md) | `2.65M` `3:4` FLUX latents · `1M` micro-steps (`500k` opt) · `328.0 h` | Val loss **`0.5573`** (`0.5503` train-matched), clean `-0.48` power-law slope; `time_shift 2.0 → 1.5` at `800k` tripled late marginal gain. |
| **2. Aesthetic + 5-AR FT** | [`finetune/`](finetune/phase2.md) | `427,440` curated 5-AR latents · `80k` micro-steps (`20k` opt) · `26.6 h` | Macro val **`0.56399 → 0.56205`** monotonically across all 5 buckets; `~2×` larger relative gains on unseen ARs (`9:16`, `4:3`, `16:9`) with zero `3:4` forgetting. |
| **3. DiffusionNFT (RL)** | [`diffusion_nft/`](diffusion_nft/phase3.md) | `14,400` online ODE rollouts (FP32 FLUX VAE) · `300` iters · `5.4 h` | Held-out PickScore **`18.995 → 19.256`** at step `250` (released Pareto point), artifacts **`-16.3%`**, DINOv2 diversity preserved (`0.182 → 0.181`). |
| **4. SCFM Distillation** | [`scfm/`](scfm/phase4.md) | 5-AR latents + 25-step CFG trajectories · `5k` opt steps · `9.1 h` | 4-step cos **`0.845 → 0.891`** (HF `0.64 → 0.89`), 3-step cos **`0.818 → 0.882`**, peak VRAM **`4.65 GB`** per T4; external CFG & negative prompts preserved. |
| **5. Local Deployment** | [`trt/`](trt/) · [`backend/`](backend/) · [`frontend/`](frontend/) | Mixed-FP16 5-profile TensorRT engine + FastAPI + React UI | Runs across all 5 buckets on a 4 GB VRAM laptop GPU with verified 50-step parity and `~2.7–2.9×` speedup over PyTorch. |

---

## Architecture at a Glance

The denoiser and tag encoder live inside a single self-contained `UNet` module (`221,272,720` parameters) so DDP, EMA, checkpointing, and export stay simple:

* **UNet Backbone:** Operates directly on 16-channel FLUX VAE latents (`8×` spatial compression). `model_channels=192`, `channel_mult=(1, 2, 2, 4)`, 2 ResBlocks per level, `GroupNorm(32)`, SiLU, stride-2 `Conv2d` downsampling, `ConvTranspose2d` upsampling. Self- and cross-attention run at levels `(1, 2, 3)` plus the bottleneck (`8` heads, `context_dim=768`) with per-head QK-`RMSNorm` (`eps=1e-6`), which prevented FP16 attention logit blowups across the entire 1M-step pretrain.
* **Native `TagEncoder`:** `nn.Embedding(10832, 768)` + 2-layer, 8-head pre-norm GELU Transformer (`max_len=96`), initialized from centered embeddings (`tag_init.safetensors`) with zero-initialized residual projections. Eliminates runtime CLIP overhead and 77-token truncation.
* **Flow Matching Objective (Convention B):** Linear path $x_t = (1-t)\epsilon + t x_{\text{data}}$ ($t=0$ noise $\to t=1$ data) with velocity target $v = x_{\text{data}} - \epsilon$ and warped time schedule $t' = \frac{t}{s - (s - 1)t}$.
* **Area-Matched 5-Bucket Canvas:** Every bucket stays within `4.8%` of the same spatial token count (`4,032–4,224` tokens) so compute and VRAM stay uniform across shapes:

| Bucket | Aspect Ratio | Resolution `(W×H)` | Latent Shape `(C, H, W)` |
| :---: | :---: | :---: | :---: |
| `0` | `9:16` | `384 × 704` | `(16, 88, 48)` |
| `1` | `3:4` | `448 × 576` | `(16, 72, 56)` |
| `2` | `1:1` | `512 × 512` | `(16, 64, 64)` |
| `3` | `4:3` | `576 × 448` | `(16, 56, 72)` |
| `4` | `16:9` | `704 × 384` | `(16, 48, 88)` |

---

## Checkpoints & Honest Trade-Offs

All checkpoints on [Hugging Face](https://huggingface.co/dheeren-tejani/danflow-221M) are drop-in compatible `float32` EMA weights in `.safetensors` format:

| Checkpoint | Path on Hugging Face | Recommended Use | Sampling Defaults |
| :--- | :--- | :--- | :--- |
| **RL (DiffusionNFT)** | `diffusion_nft/danflow-221M-rl.safetensors` | **Default (Best Overall)** | `25–50` steps, `cfg=4.5`, `shift=1.5` |
| **Finetuned (5-Bucket)** | `finetune/danflow-221M-finetuned.safetensors` | **Co-Recommended Baseline** | `25–50` steps, `cfg=4.5`, `shift=1.5` |
| **SCFM (Few-Step)** | `scfm/danflow-221M-scfm.safetensors` | **Fast / Experimental Mode** | `8` steps (`shift=1.75–2.0`) or `4` steps (`shift=2.0–2.5`), `cfg=4.5` |
| **Base (Pretrained)** | `pretraining/danflow-221M-base.safetensors` | Research / Custom Fine-Tuning | `50` steps, `cfg=5.0`, `shift=1.5` (`3:4` only) |

A few upfront notes on what worked well and where the ceilings are:

* **RL vs. Aesthetic FT is subtle:** DiffusionNFT moved held-out PickScore (`18.995 → 19.256`), reduced count errors (`0.224 → 0.191`), and cut artifacts (`-16.3%`) without collapsing diversity, but matched-seed pixel shifts stay modest (`pixMAE ~0.02–0.04`). The server defaults to the RL checkpoint, though either `rl` or `finetuned` is a solid daily driver.
* **SCFM trades fine detail for speed:** Path A SCFM cuts inference from 50 steps down to 3–8 steps while keeping composition, lighting, and negative prompts intact, and FP32 task-vector blending (`α=0.50` @ 8 steps, `α=0.85` @ 4 steps, `α=1.15` @ 3 steps) sharpens it noticeably. Still, it is visibly softer on faces, hair strands, and high-frequency textures than the 50-step teacher—so it is kept as an optional fast mode rather than the default.
* **Domain & scale limits:** Conditioning is strictly limited to the `10,832` Danbooru tags in `tag_vocab.json` (natural-language prose is not supported). At `221M` parameters, complex multi-character poses, hands, and legible text remain harder than on multi-billion-parameter models.
* **Unfiltered dataset / no built-in safety checker:** The training set was not NSFW-filtered and no safety classifier is bundled. Anyone deploying this publicly should add tag filtering and an output-side rating classifier.

---

## Quickstart

### 1. Clone & Install Environment (`uv`)

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/). The lockfile pins the tested environment (including PyTorch CUDA 13.0 wheels on Windows/Linux).

```bash
git clone [https://github.com/dheeren-tejani/danflow-221M.git](https://github.com/dheeren-tejani/danflow-221M.git)
cd danflow-221M

# Install everything (inference + backend server + TensorRT + training scripts)
uv sync --all-extras

# Or install only what you need:
uv sync                                # Core inference only
uv sync --extra server --extra trt     # Backend server + TensorRT export/runtime
uv sync --extra train                  # Pretraining, fine-tuning, RL, SCFM & plotting

```

### 2. Download Weights & Shared Artifacts

Download the flagship RL checkpoint along with the required root artifacts (`latent_stats.safetensors` and `tag_vocab.json`) into `./model`:

```bash
hf download dheeren-tejani/danflow-221M \
  diffusion_nft/danflow-221M-rl.safetensors \
  latent_stats.safetensors \
  tag_vocab.json \
  --local-dir ./model

```

*(Swap the checkpoint path for `finetune/danflow-221M-finetuned.safetensors`, `scfm/danflow-221M-scfm.safetensors`, or `pretraining/danflow-221M-base.safetensors` as needed.)*

### 3. Run Standalone Inference or Generate Test Prompts

```bash
# Run standalone image generation
uv run python scripts/standalone_inference.py

# Need sample Danbooru tag prompts to test with?
uv run python scripts/generate_prompts.py

```

### 4. Launch DanFlow Studio (Backend + Frontend)

Start the FastAPI backend server:

```bash
uv run danflow-serve

```

In a second terminal, launch the React + Vite frontend:

```bash
cd frontend
npm install
npm run dev

```

### Local TensorRT Acceleration (Optional, 4 GB VRAM Ready)

For faster local inference on consumer NVIDIA GPUs, [`trt/`](trt/trt_doc.md) provides a strongly-typed mixed-FP16 TensorRT 11.5 pipeline with **5 dedicated Optimization Profiles** (one per aspect-ratio bucket, avoiding `88×88` worst-case VRAM waste) and locked FP32 `GroupNorm` / `RMSNorm` / `Softmax` boundaries to prevent FP16 overflow.

```bash
# 1. Export strongly-typed mixed-FP16 ONNX + standalone CPU TagEncoder
uv run python trt/step1_export_onnx.py --ckpt model/danflow-221M-rl.pt --vocab model/tag_vocab.json --out_dir trt_artifacts --max_batch 8

# 2. Build the 5-profile TensorRT engine (no torch import during tactic search)
uv run python trt/step2_build_trt_engine.py --onnx trt_artifacts/unet_mixed_fp16.onnx --engine trt_artifacts/unet_mixed_fp16_b8.engine --max_batch 8

# 3. Verify 5-bucket numerical & 50-step visual parity vs. PyTorch
uv run python trt/step3_verify_trt.py --ckpt model/danflow-221M-rl.pt --engine trt_artifacts/unet_mixed_fp16_b8.engine --vocab model/tag_vocab.json --stats model/latent_stats.pt
```

## Prompting Tips

* **Format:** Comma-separated Danbooru tags (spaces or underscores both work; out-of-vocabulary tags are ignored).
* **Example positive prompt:**
```text
1girl, solo, looking at viewer, smile, blush, short hair, pink hair, blue eyes, hair ornament, school uniform, serafuku, cherry blossoms, petals, falling petals, outdoors, blue sky, sunlight, lens flare, depth of field, cowboy shot

```


* **Recommended negative prompt:**
```text
blurry, motion_blur, pixelated, bad_anatomy, bad_feet, bad_perspective, extra_arms, missing_limb

```



---

## Repository Structure

```text
danflow-221M/
├── pretraining/        # Phase 1: 1M-step from-scratch Flow Matching UNet + README & plots
├── finetune/           # Phase 2: Empirical curation, 5-AR bucket expansion + README & plots
├── diffusion_nft/      # Phase 3: Online DiffusionNFT LoRA RL + README & plots
├── scfm/               # Phase 4: Path A SCFM distillation & α-sweep + README & plots
├── trt/                # ONNX export, mixed-FP16 5-profile TensorRT build & parity checks
├── backend/            # FastAPI inference server (`danflow-serve`)
├── frontend/           # React + Vite web UI (DanFlow Studio)
├── scripts/            # Standalone CLI utilities (`standalone_inference.py`, `generate_prompts.py`)
├── pyproject.toml      # Project metadata, extras & CLI entrypoints
├── uv.lock             # Pinned dependency lockfile
├── .python-version     # Python 3.12.13
└── LICENSE             # Apache-2.0

```

---

## License & Citation

Released under the [Apache License 2.0](LICENSE).

```bibtex
@misc{tejani2026danflow221m,
  title  = {danflow-221M: A 221M Conditional Flow-Matching UNet Trained from Scratch on 2x T4},
  author = {Dheeren Tejani},
  year   = {2026},
  url    = {[https://github.com/dheeren-tejani/danflow-221M](https://github.com/dheeren-tejani/danflow-221M)}
}

```