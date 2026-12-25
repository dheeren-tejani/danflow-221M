# Phase 4 — Few-Step Distillation (5-Bucket Path A SCFM)

A 50-step Euler ODE sampler produces clean images, but running 100 UNet forward passes per generation (with CFG) is painfully slow for interactive use. Phase 4 distills the 5-bucket teacher into a fast **8-step, 4-step, and 3-step** shortcut generator using **SCFM Algorithm 2 (Fast-Slow Dual EMA)** under **Path A**—meaning external CFG scale and real negative prompts stay 100% intact at inference time, with zero architecture changes.

The entire `5,000`-optimizer-step multi-bucket distillation run finished in **`9.1 hours`** on Kaggle `2× T4` while holding per-GPU VRAM completely flat at **`4.65 GB`**.

---

## Run Summary

| Parameter | Value |
| :--- | :--- |
| **Script** | `scfm.py` |
| **Distillation Mode** | Path A SCFM Algorithm 2 (external CFG + negative prompts preserved, drop-in UNet weights) |
| **Grid & Shortcuts** | `n_grid = 32`, `max_skip = 4` (self-distill skips `{2, 4}`), `teacher_ratio = 0.40` (`k = 2` of `B = 5`), `shift ∈ [1.5, 3.0]` |
| **Dual EMA & Loss** | `mu_fast = 0.97`, `mu_slow = 0.995`; variance-normalized Pseudo-Huber (`huber_c = 0.50`, ref `w = 4.5`) |
| **Path A CFG Fixes** | `cfg_train ∈ [2.0, 5.5]`, `15%` teacher anchoring at `w ∈ {0.0, 1.0}`, `20%` real negative tags, `20%` on-manifold 25-step CFG trajectories (`256/bucket`) |
| **Steps & Batch** | `5,000` optimizer steps (`25,000` micro-steps), `eff_batch = 50` (`5 × 2 DDP × 5` lockstep round-robin buckets) |
| **Optimizer & LR** | `AdamW8bit`, `1.5e-5` (`200`-step warmup) $\to$ cosine to `4e-6`, `wd = 0.0`, `clip = 1.0`, FP16 AMP |
| **Few-Step Gains** | 4-step cos **`0.845 → 0.891`** (HF `0.64 → 0.89`, **87%** of gap to 8-step closed) · 3-step cos **`0.818 → 0.882`** (beats old 4-step) |
| **Tuned Sweep Scores** | 8-step (`α=0.50, s=2.0`): **`0.9157`** · 4-step (`α=0.85, s=2.5`): **`0.8949`** · 3-step (`α=1.15, s=2.5`): **`0.8855`** |
| **Compute & Memory** | `9.1 h` total (`6.7 s / opt step`), `1` FP16 overflow skip (step `2,725`), VRAM **`4.62 → 4.65 GB`** per T4 |

---

## Engineering Path A SCFM on 2× T4

* **Why Path A Needed Four Specific Fixes:** Standard consistency/shortcut distillation breaks down when CFG is left external because the linear combination $(1-w)v_u + w v_c$ amplifies variance by $1 - 2w + 2w^2$ (32.5× at $w=4.5$) and suffers from an ill-conditioned $(v_u, v_c)$ separation if $w$ only varies in a narrow band:
  1. **Widened `cfg_train ∈ [2.0, 5.5]` + `15%` `w ∈ {0.0, 1.0}` anchoring:** Directly pins the unconditional and conditional branches on teacher-grounded pairs, cutting condition number by orders of magnitude.
  2. **Variance-Normalized Pseudo-Huber Loss:** Scales per-sample MSE by `32.5 / (1 - 2w + 2w²)` before applying Pseudo-Huber (`huber_c = 0.50`), giving exact MSE slope near zero while clipping noisy `m = 4` self-distillation outliers.
  3. **On-Manifold CFG Trajectory Mixing (`20%`):** Before training starts, both GPUs collaboratively cache `256` coupled `(noise, x1_cfg, tags, w)` pairs per bucket via 25-step teacher rollouts, reducing exposure bias between linear data interpolants and actual CFG ODE paths.
  4. **Cleaned Negative-Tag Training (`20%`):** Replaces the null token with `2–6` in-vocab negative tags (drawn from a cleaned 46-tag artifact/quality pool with aesthetic positives like `film_grain` and `chromatic_aberration` stripped out) so negative prompting remains crisp at 3–8 steps.
* **4 UNets in `4.65 GB` VRAM:** SCFM Algorithm 2 needs four UNet instances simultaneously (`teacher`, `ema_fast_net`, `ema_slow_net`, and trainable `student`). Detaching `TagEncoder` into **one shared frozen FP32 instance**, keeping the three eval bodies in FP16, wrapping only `student` in DDP (`no_sync()` across all 5 buckets), and using 8-bit AdamW kept allocated memory at just **`4.65 GB`** per GPU. Cross-rank FP16 overflow synchronization (`all_reduce(MIN)`) ensures ranks never diverge if an overflow fires.
* **Sharpness-Aware Evaluation:** Plain cosine similarity or latent MSE rewards L2 mean-averaging blur. Every `500` steps, both ranks evaluate `80` static 5-bucket validation prompts (`16/bucket`) against 50-step teacher references and track **2D discrete Laplacian high-frequency energy (`hf_ratio` $\to 1.0$)** alongside cosine and MSE, ranking checkpoints via $\text{score} = \text{cos} - 0.15\max(0, 0.85 - \text{hf})$.

---

## Key Results & Post-Hoc Inference Tuning

### 1. Massive 3-Step & 4-Step Leap

![Few-step quality before vs after SCFM](./plots/01_few_step_before_after.png)

Measured against the 50-step teacher on `80` held-out prompts across all five aspect ratios:
* **4-step:** Cosine jumped **`0.845 → 0.891`** (closing **87%** of the fidelity gap to 8-step `0.897`), Laplacian sharpness climbed **`0.64 → 0.89`** (clearing the `0.85` blur threshold across every bucket), and latent MSE dropped **`0.371 → 0.268`**—practically tied with 8-step (`0.266`).
* **3-step:** Cosine jumped **`0.818 → 0.882`** (beating the un-distilled 4-step teacher's `0.845`), sharpness rose **`0.50 → 0.73`**, and MSE fell **`0.427 → 0.281`**.
* **8-step:** Cosine edged up (`0.895 → 0.897`), while HF sharpness crossed *above* teacher level to **`1.08×`**—slightly over-sharpened at full student weights (`α = 1.0`), which immediately motivates task-vector blending.

### 2. Front-Loaded Learning & Sharpness Dynamics

![Evaluation trajectories across 5000 steps](./plots/02_eval_trajectories.png)

Most of the shortcut geometry lands remarkably fast: for 4-step generation, **71%** of the cosine gain, **59%** of the HF sharpness gain, and **78%** of the MSE reduction arrive in the first **`500`** optimizer steps, and **`93–97%`** of all 4-step progress is already in place by step **`2,500`**. Meanwhile, 4-step latent contrast (`std ratio`) calibrates right onto teacher level (`0.95 → 1.01`).

### 3. Uniform Gains Across All Five Aspect Ratios

![Per-aspect-ratio SCFM breakdown](./plots/03_per_bucket_heatmaps.png)

Lockstep 5-bucket round-robin training (`b = micro_step % 5`) distilled every aspect ratio evenly: 4-step cosine gained `+0.039` to `+0.057` across all five buckets (`4:3` best at `0.906`, `9:16` hardest at `0.874`), 3-step gained `+0.055` to `+0.078`, and **all five buckets** cleared the `0.85` sharpness floor at 4 steps (`HF = 0.88–0.91`).

### 4. FP32 Task-Vector Sweep (`α × shift × last-step CFG`)

![Weight interpolation, shift, and last-step CFG sweep](./plots/09_alpha_shift_sweep.png)
![Tuning the shortcut at inference](./plots/10_inference_tuning.png)

Because `scfm.py` exports exact **FP32** checkpoints, we can linearly blend the distillation task vector $\theta(\alpha) = \theta_{\text{teacher}} + \alpha(\theta_{\text{SCFM}} - \theta_{\text{teacher}})$ with zero quantization noise. Two clean, directly actionable findings came out of the sweep:

1. **`α` acts as a continuous step-count & sharpness dial:** High-frequency sharpness scales nearly linearly with $\alpha$. Dialing down to **`α = 0.50`** (`shift = 2.0`) for **8 steps** pulls sharpness right back onto teacher level (`~0.96–1.00`) while jumping 8-step score from `0.897` to **`0.9157`** (`+0.018`). At **4 steps**, **`α = 0.85, shift = 2.5`** hits **`0.8949`**, and at **3 steps**, slight extrapolation (**`α = 1.15, shift = 2.5`**) pushes the score up **`+0.022`** to **`0.8855`**.
2. **Keep `last-step CFG 2.5` turned OFF:** Lowering CFG on the final denoising step consistently hurt sharpness (`-0.038` HF at 4 steps, `-0.089` HF at 3 steps) and lowered overall score across every setting tested.

| Inference Preset | Blend `α` | Sampler `time_shift` | `last_step_cfg` | Sharpness-Aware Score |
| :--- | :---: | :---: | :---: | :---: |
| **8 steps (Highest Quality)** | `0.50` | `2.00` | `None` (full CFG `4.5`) | **`0.9157`** |
| **4 steps (Sweet Spot)** | `0.85` | `2.50` | `None` (full CFG `4.5`) | **`0.8949`** |
| **3 steps (Ultra-Fast)** | `1.15` | `2.50` | `None` (full CFG `4.5`) | **`0.8855`** |

---

<details>
<summary><strong>Diagnostic Plots (Per-Bucket Curves, Training Dynamics, Run Health, Fidelity vs. Sharpness &amp; Scorecard)</strong></summary>

### Per-Bucket Fidelity Trajectories
![Per-bucket fidelity over training](./plots/04_per_bucket_trajectories.png)
All five buckets climb in parallel at 4 and 3 steps; small `±0.005–0.01` wiggles (such as `4:3` around `3.5k–4k`) reflect the `16`-prompt-per-bucket eval size rather than instability.

### Training Dynamics &amp; Weight Drift
![SCFM training dynamics](./plots/05_training_dynamics.png)
`loss_teacher` starts near zero at step 0 (when student == teacher) and rises cleanly to a plateau around `~0.047` as the student bends its velocity field to satisfy `m = 2, 4` shortcuts, while `loss_self` settles near `~0.033` (`total ≈ 0.039`). Gradient norm tracks the cosine LR smoothly (`max 0.85`, never hitting `clip = 1.0`), and Slow-EMA weight drift saturates gently at **`1.97%`** (half reached by step `925`).

### Fidelity vs. Sharpness Phase Portrait
![Fidelity vs sharpness](./plots/07_fidelity_vs_sharpness.png)
Joint `(HF ratio, cosine)` paths show the core pattern: fewer steps reap the largest gains (`+0.098` at 3 steps, `+0.078` at 4 steps, `+0.003` at 8 steps), while 8-step crosses `HF = 1.0` by step `500` and drifts rightward to `1.08×` until tempered with `α = 0.50`.

### Run Health, Scaler &amp; Memory
![SCFM run health and throughput](./plots/06_run_health.png)
Completed `5,000` optimizer steps in `~9.1 h` at a steady `6.7 s / opt step` (`~67 s` per 5-bucket eval), with just **1** FP16 overflow skip (step `2,725`, cleanly synchronized across ranks) and ruler-flat memory at **`4.62 → 4.65 GB`** per GPU.

### Full Eval Scorecard (`base → 5,000`)
![SCFM eval scorecard](./plots/08_eval_scorecard.png)
Step `5,000` wins `4s cos/score` (`0.8908`, `HF = 0.8875`) and `3s cos/score` (`0.8818 / 0.8633`, `HF = 0.7266`); step `4,500` edges `8s cos` (`0.8982`); step `500` hits `8s HF = 1.0001`.

</details>

---

## Reproducing Phase 4

```bash
# 1. Full 5,000-step 5-bucket DDP SCFM distillation on Kaggle 2x T4 (~9.1 hrs)
torchrun --standalone --nproc_per_node=2 scfm.py \
    --mode train \
    --teacher_ckpt /kaggle/working/unet_teacher.pt \
    --dataset_repo dheeren-tejani/dit_latents_aesthetic_5b \
    --latent_stats_path /kaggle/working/latent_stats.pt \
    --tag_vocab_path /kaggle/working/tag_vocab.json \
    --max_opt_steps 5000

# 2. Run post-hoc FP32 task-vector alpha x shift x last-step CFG sweep
python scfm.py \
    --mode alpha_sweep \
    --teacher_ckpt /kaggle/working/unet_teacher.pt \
    --scfm_ckpt /kaggle/working/scfm_5b_out/ckpts/scfm_final_infer.pt \
    --latent_stats_path /kaggle/working/latent_stats.pt \
    --tag_vocab_path /kaggle/working/tag_vocab.json
```
