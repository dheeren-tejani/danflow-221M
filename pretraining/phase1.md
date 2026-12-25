# Phase 1 — Pretraining (221M Conditional Flow-Matching UNet)

Pretraining a 221M-parameter conditional flow-matching UNet completely from random weights on 2.65M `3:4` Danbooru-style FLUX VAE latents, using Kaggle's free `2× Tesla T4` setup. No pretrained diffusion backbone, no frozen CLIP text encoder at runtime—just raw weights, a native tag transformer, and 1,000,000 micro-steps (`500,000` optimizer steps) of rectified flow matching.

---

## Run Summary

| Parameter | Value |
| :--- | :--- |
| **Script** | `train.py` |
| **Hardware** | `2× NVIDIA Tesla T4` (15 GB VRAM each, FP16 AMP + `GradScaler`) |
| **Parameters** | `221M` trainable (`UNet` + native `TagEncoder`) |
| **Dataset** | `2.65M` FLUX VAE latents (`dheeren-tejani/dit_latents`), single `3:4` bucket (`448×576`, latent `16×72×56`) |
| **Steps** | `1,000,000` micro-steps (`500,000` optimizer steps, `≈ 12.1` epochs) |
| **Effective Batch Size** | `64` (`16` per GPU × `2` DDP × `2` grad accumulation) |
| **Optimizer & LR** | `AdamW8bit`, `1e-4` peak (`10k` micro-step warmup) → cosine to `1e-5`, `betas=(0.9, 0.99)`, `wd=0.01` (`0.0` on embeddings), `clip=0.5` |
| **Flow Schedule** | Convention B ($t=0$ noise $\to t=1$ data), logit-normal $t$, `time_shift = 2.0` (`0–800k`) $\to$ `1.5` (`800k–1M`) |
| **Regularization & EMA** | `cfg_dropout = 0.15`, `tag_dropout_per_tag = 0.05`, EMA `decay = 0.9995` (fused every 2 opt steps, warmup active) |
| **Final Validation Loss** | **`0.5573`** uniform 5-bin EMA (`0.5503` train-matched; train EMA `0.5383–0.5390`) |
| **Compute Time** | `328 h` active training (`463 h` wall-clock across sessions, median `113 s / 100` micro-steps $\approx 28.3$ img/s) |

---

## Architecture & Conditioning Design

The whole model is self-contained inside `UNet` in `train.py` so DDP, EMA, and checkpointing treat the denoiser and conditioning encoder as a single unit:

* **UNet Backbone:** Operates directly on 16-channel FLUX latents (`model_channels = 192`, `channel_mult = (1, 2, 2, 4)` $\to$ `192 / 384 / 384 / 768`, 2 ResBlocks per level, `GroupNorm(32)`, SiLU). Spatial self-attention and cross-attention run at levels `(1, 2, 3)` plus the bottleneck with `8` heads and `context_dim = 768`. Every attention block applies per-head QK-`RMSNorm` (`eps=1e-6`) before PyTorch SDPA, which completely prevented FP16 attention logit blowups across the entire 1M-step run. Downsampling uses stride-2 `Conv2d`; upsampling uses `ConvTranspose2d(4, stride=2, padding=1)`.
* **Native `TagEncoder` (No Runtime CLIP):** Instead of burning VRAM and token budget pushing comma-separated Danbooru tags through a 77-token CLIP text encoder, conditioning goes through a dedicated `nn.Embedding(V, 768, padding_idx=0)` (`0 = pad`, `1 = null`) followed by a 2-layer, 8-head pre-norm GELU `TransformerEncoder` and `LayerNorm`. Up to `96` unique tags are kept per sample (`drop_common_first=True`), and `collate_tag_ids` pads sequences to multiples of `8` for Cutlass/SDPA alignment.
  * *Why CLIP-centered init with zeroed residuals:* The embedding table is initialized from centered CLIP vectors (`tag_init.pt`, per-dim std `≈ 1.0`), and the Transformer's output projections (`linear2` and `self_attn.out_proj`) are zero-initialized. At step 0 the encoder behaves like a clean semantic lookup table rather than random noise, and weight decay is disabled on `tag_encoder.emb.weight` so rare tags don't decay away between appearances.
* **Latent Normalization:** Raw `bfloat16` FLUX latents are standardized channel-wise using `latent_stats.pt` (computed once over 20,000 samples). That exact stats file stays frozen across Phases 1–4. Decoding via `madebyollin/taef1` reverses standardization and subtracts `FLUX_SHIFT_FACTOR * FLUX_SCALING_FACTOR` (`0.1159 * 0.3611`).

---

## Objective & Data Pipeline Engineering

* **Flow Matching (Convention B):** Given normalized latent $x_{\text{data}}$ and Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, the forward path is linear:
  $$x_t = (1 - t)\,\epsilon + t\,x_{\text{data}}, \qquad v_{\text{target}} = x_{\text{data}} - \epsilon$$
  Timesteps are drawn from a standard logit-normal distribution and warped toward higher noise via $t' = \frac{t}{s - (s - 1)t}$. From `0–800k`, `time_shift = 2.0` focused gradient budget on global anatomy and composition; at `800k`, switching to `time_shift = 1.5` shifted probability mass toward fine-detail timesteps (`t = 0.7, 0.9`).
* **Streaming 2.65M Latents on Kaggle's 20 GB Disk:** Shards are stored as paired `.bin` / `.mmap` files (`ENTRY_FMT = '<Q I H H B 3x I'`). At startup, Rank 0 downloads all lightweight `.mmap` indices and pins Shard 0 locally—which holds the entire `0.3%` validation split (`~7,950` samples). During training, `HubShardPrefetcher` streams `.bin` shards directly into `/tmp` (`max_keep = 2`), and eviction is intentionally delayed by `accumulation_steps + 1` steps past each shard transition so an NCCL sync guarantees Rank 1 has finished reading before Rank 0 unlinks the file.
* **Zero-Leakage Deterministic Validation:** Every `5k` micro-steps, both ranks evaluate disjoint slices of Shard 0's held-out split (`all_reduce` summed) using RNG seeds derived from the global batch index across five fixed timestep centers (`t = 0.1, 0.3, 0.5, 0.7, 0.9`). Validation automatically switches from raw weights to EMA weights once `ema_converged_at` (`≈ 18.4k` micro-steps) is crossed, and RNG states are saved/restored around every eval and sample pass so evaluation never perturbs the training noise stream.

---

## Key Results & Empirical Analysis

### 1. Clean Power-Law Scaling & Why Pretraining Stopped at 1M

![Validation loss and power-law scaling fit](./plots/02_validation_scaling.png)

Validation loss dropped smoothly from `0.686` at `20k` steps to **`0.5573`** at `1M`, hugging an empirical power law across nearly two orders of magnitude:

$$L(s) = 0.534 + 0.072 \cdot (s / 100\text{k})^{-0.48}$$

In velocity flow matching, MSE cannot reach zero: given a noisy latent $x_t$ and a tag list, many valid $(x_{\text{data}}, \epsilon)$ pairs map to the exact same $x_t$, leaving an irreducible conditional variance floor around `0.534`. By 1M steps, the model had already eliminated **~85%** of the reducible loss above that floor. Extrapolating the `-0.48` slope out to `2M` steps predicts `0.5506`—spending another `328` GPU-hours just to buy `0.0067` val loss made no sense compared to moving into aesthetic curation and multi-AR expansion.

### 2. Coarse-to-Fine Learning & The `800k` Time-Shift Switch

![Validation loss by timestep bin](./plots/03_val_by_timestep.png)

Splitting validation into the five fixed timestep bins makes the hierarchy of diffusion learning immediately visible:
* **`t = 0.3` is the easiest regime (`0.5271`), not `t = 0.1` (`0.5428`):** At `t = 0.1` (90% noise), almost no image structure exists yet, keeping conditional uncertainty slightly higher. By `t = 0.3`, pose and layout have snapped into place without yet demanding pixel-sharp lineart.
* **`t = 0.9` carries almost all of the late-stage work:** Between `100k` and `1M`, `t = 0.1` improved by `-0.0130` and `t = 0.3` by `-0.0162`, while `t = 0.9` dropped **`-0.1472`** (`0.7271 → 0.5799`), shrinking the `t=0.9 − t=0.1` gap from `0.62` at `5k` down to `0.037` at `1M`.

![Causal effect of the 800k time-shift switch](./plots/12_timeshift_effect.png)

Switching `time_shift` from `2.0` to `1.5` at `800k` worked exactly as intended. Shifting sampling density rightward gave the `t = 0.9` bin **`1.9×` more training mass** (`1.9% → 3.7%`) and pulled mass out of already-converged low-$t$ bins (`t = 0.1`: `24.4% → 16.3%`). Even with the cosine LR near its floor, `t = 0.9`'s improvement rate jumped **`1.7×`** (`3.4 → 5.7 × 10⁻³` per 100k steps), snapping overall 100k marginal gain from `-0.0011` (`700–800k`) back up to `-0.0031` (`800–900k`) without regressing `t = 0.1` or `t = 0.3`. Because `t = 0.9` has higher raw MSE than `t = 0.1`, average training batch loss mechanically stepped up by `+0.0039`—a textbook reminder not to confuse sampling-distribution changes with model degradation.

### 3. Generalization Without Overfitting (Apples-to-Apples Train vs. Val)

![Train EMA vs uniform and train-matched validation loss](./plots/08_train_vs_val.png)

At `1M` steps, raw training EMA sits at `0.5383` versus uniform validation at `0.5573` (`+0.0190`). Most of that apparent gap is simply timestep weighting: re-weighting the five validation bins by the exact probability mass of the shifted logit-normal training schedule brings train-matched validation to **`0.5503`**, leaving a true generalization gap of just **`0.0120`** after ~12.1 epochs.

Even better, the curve catches the exact 1-epoch boundary (`2.65M / 32 ≈ 82.8k` micro-steps): before `~80k` (unseen data), training loss sits *above* train-matched val because training uses raw weights plus `15%` CFG dropout and `5%` per-tag dropout, while validation uses EMA weights and zero dropout. Once epoch 2 begins, a tiny, stable gap opens while validation keeps dropping monotonically at every single checkpoint.

### 4. Checkpoint Scorecard

![Checkpoint scorecard every 100k steps](./plots/11_checkpoint_scorecard.png)

Every column—overall validation loss and all five individual timestep bins—hits its best value at the final **`1M`** checkpoint (`0.5573` macro; `0.5428 / 0.5271 / 0.5652 / 0.5716 / 0.5799`), confirming clean convergence with zero late-stage overfitting or forgetting.

---

<details>
<summary><strong>Diagnostic Plots (Training Loss, Heatmap, Gradients, Marginal Gains, Noise &amp; Throughput)</strong></summary>

### Raw Training Loss &amp; Zoom (`100k → 1M`)
![Training loss curve](./plots/01_training_loss.png)
Single-batch MSE swings between `~0.46` and `~0.64` because each logged micro-batch draws 16 random `(image, t, ε)` tuples on Rank 0. At `800k`, the pink validation curve bends downward right as the cyan training EMA ticks upward from the shift `2.0 → 1.5` re-weighting.

### Validation Loss Heatmap Across Timesteps
![Validation loss heatmap](./plots/04_val_heatmap.png)
Power-scaled across `0 → 1M`. Low-$t$ structure (`t = 0.1, 0.3`) cools into dark navy inside the first `100k` steps, while `t = 0.9` cools gradually across the entire run. Both the `18.4k` raw-to-EMA switch and the `800k` time-shift transition are visibly marked.

### Diminishing Returns per 100k Micro-Steps
![Diminishing returns per 100k steps](./plots/06_marginal_gains.png)
`5–100k` bought `-0.2481` (>10× the `100–200k` gain of `-0.0230`), decaying smoothly down to `-0.0011` in `700–800k`. The `800k` time-shift switch spiked productivity nearly `3×` to `-0.0031` before settling at `-0.0010` in the final `900–1000k` window.

### Learning Rate vs. Gradient Norm &amp; Distribution
![Learning rate vs gradient norm](./plots/05_lr_vs_gradnorm.png)
![Gradient norm distribution](./plots/07_gradnorm_distribution.png)
After the initial warmup spike, rolling median gradient norm dropped from `0.62 → 0.13`, tracking the cosine LR schedule closely (`corr = 0.77` after `50k`). `gradient_clip = 0.5` fired on `59%` of the first `50k` steps and only **`0.2%`** after; past `100k`, even `p99` stayed below `0.5` (`p50 ≈ 0.13`, `p90 ≈ 0.16`, `p99 ≈ 0.19` at 1M), with clean unimodal log-normal distributions across all three eras.

### Loss Noise, Spikes &amp; Gaussian Residual Check
![Loss noise and spikes](./plots/10_loss_noise.png)
Per-batch residual std drops sharply at the end of warmup (`10k`) and holds completely flat at **`≈ 0.027`** through `1M`. Standardized residuals (`steps > 50k`) match $\mathcal{N}(0, 1)$ (`skew = -0.07`, max upward excursion **`3.9σ`**—below the expected random extreme of `~4.3σ` over ~9.5k logged windows), confirming zero divergence or corrupt batches.

### Wall-Clock &amp; Throughput Across Kaggle Sessions
![Wall-clock and throughput](./plots/09_wallclock_throughput.png)
Total wall-clock time was `463 h`: `328 h` of active training plus `135 h` of idle gaps between sessions (`29%`). Active ramps maintain a uniform slope throughout (no memory leaks or slowdowns), running at a median **`113 s / 100` micro-steps** (`≈ 0.88 steps/s`, `≈ 28.3 img/s`). Secondary humps in the `118–140 s` range reflect Kaggle VM variance, periodic 6.45 GB HF shard fetches, and 5k eval/sample boundaries.

</details>

---

## Reproducing Phase 1

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --latent_dir /kaggle/input/datasets/dheerentejani/latents \
    --tags_file /kaggle/working/tags.jsonl \
    --batch_size 16 \
    --max_steps 1000000
```

*(At step `800,000`, `Config.time_shift` was lowered from `2.0` to `1.5` and resumed from the latest checkpoint for the final `200,000` micro-steps.)*
