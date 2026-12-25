# Phase 3 — Forward-Process Online RL (5-Bucket DiffusionNFT)

Supervised flow matching gets you a strong base model, but it treats every tag error, extra limb, or awkward `16:9` split-screen crop as just another few pixels of MSE. Phase 3 adds an online reinforcement learning pass using **DiffusionNFT** (forward-process preference optimization) across all five aspect ratios—aiming to tighten prompt adherence, fix multi-AR artifacts, and lift overall visual preference without collapsing diversity or letting the model reward-hack a single scorer.

The entire 300-iteration run (`14,400` online rollouts decoded through the **full FP32 FLUX VAE**) completed in **`5.4 hours`** inside a single Kaggle `2× T4` session.

---

## Run Summary

| Parameter | Value |
| :--- | :--- |
| **Script** | `train_diffusion_nft_5b.py` |
| **Base Model & Adaptation** | Phase 2 EMA UNet + LoRA (`r = 32, α = 32`) on attention (`qkv/proj/to_q/to_k/to_v/to_out`) & ResBlock `conv1/conv2`; `TagEncoder` 100% frozen |
| **Iterations & Rollouts** | `300` iterations × `48` rollouts/step (`2` prompts/GPU × `12` seeds × `2` GPUs = `14,400` total) |
| **Rollout Sampler** | `20`-step deterministic Euler ODE (`time_shift = 1.5`, `cfg_scale = 4.5`, soft-EMA `old_ema_decay = 0.50`) |
| **VAE & Reward Ensemble** | Full `FLUX.1-schnell` FP32 decoder-only VAE (`~196 MB`) $\to$ `0.55 WD-EVA02-v3` + `0.30 HPSv2.1` + `0.15 Aesthetic-Shadow-v2` |
| **NFT Objective** | $K = 4$ stratified shifted logit-normal timesteps, $\beta = 1.0$, `train_cfg = True`, dual-branch KL `beta_kl = 0.04` (`1.25×` for $t < 0.35$) |
| **Optimizer & Eval EMA** | FP32 `AdamW`, `lr = 1e-4 → 2e-5` (`9`-step warmup, cosine), `clip = 1.0`, `ema_decay = 0.95` |
| **Held-Out Gold Eval** | `PickScore_v1`: **`18.995 → 19.298`** (`+1.6%`, up at every eval) · `DINOv2` diversity: `0.182 → 0.176` (`-3.5%`) · `WD artifact`: **`-16.3%`** |
| **Compute Time** | `5.4 h` wall-clock (`57 s / iteration`, `64 iter/h`, `6.7 min` per 5-bucket Gold Eval) |

---

## Why Forward-Process DiffusionNFT & Anti-Hacking Guardrails

* **Zero SDE Haze:** Unlike reverse-SDE policy-gradient methods (which inject stochastic noise into sampling to compute log-probs), DiffusionNFT generates crisp **deterministic 20-step Euler ODE** rollouts under a soft-updated `old_ema` policy (`0.50`), then trains purely on the forward flow-matching path $x_t = (1-t)\epsilon + t x_1$ over $K = 4$ stratified shifted logit-normal timesteps.
* **Strictly Convex Contrastive Objective + Dual-Branch KL:** Per-reward group-normalized advantages (with std floors `0.05 / 0.50 / 0.50` so near-tied groups never explode) are mapped to centered optimality probabilities $r \in [0, 1]$. For each sample, implicit positive and negative velocities $v_+ = (1-\beta)v_{\text{old}} + \beta v_\theta$ and $v_- = (1+\beta)v_{\text{old}} - \beta v_\theta$ are weighted by a detached shared anchor $\max(\text{MSE}(v_{\text{old}}, v), 0.05)^{-1/2}$, keeping the loss strictly convex for every $r \in [0, 1]$. Training directly on the CFG-composed velocity (`train_cfg = True`) while anchoring *both* conditional and unconditional branches to the frozen base (`disable_lora()`, zero extra VRAM) via `0.5 * beta_kl * (kl_c + kl_u)` closes the CFG null-space loophole where a model shifts $v_u$ and $v_c$ in lockstep.
* **Full FLUX VAE + Orthogonal Rewards:** Decoding rollouts through TAEF1 invites high-frequency VAE-mismatch exploits, so rollouts decode through the full `FLUX.1-schnell` `AutoencoderKL` (encoder dropped to save half the RAM/VRAM). The three rewards cover complementary failure modes:
  * **WD-EVA02-large-tagger-v3 (`0.55`):** Exact Danbooru tag recall minus `0.50 ×` wrong character-count penalty and `0.50 ×` multi-AR artifact penalty (`split_screen`, `comic`, `multiple_views`, `border`, `bad_anatomy`, with a bokeh exemption when blur tags are requested).
  * **HPSv2.1 (`0.30`):** OpenCLIP ViT-H/14 scored with an AR-aware 2-view crop (`0.65` full letterbox + `0.35` upper-center/center crop) so `9:16` and `16:9` never lose 45% of the canvas to square center-cropping.
  * **Aesthetic-Shadow-v2 (`0.15`):** Clamped log-odds `[-6, 6]` kept intentionally light to avoid double-dipping on Phase 2's aesthetic curation.
* **Zero-Leakage Held-Out Evaluation:** Prompts are drawn from `tags_aesthetic.jsonl` (`10–60` tags, strictly excluding `val_tags.jsonl` and all eval grids) via a weighted `BucketDeck` (`15%` cross-AR neutral prompts). Every `50` steps, Rank 0 runs 50-step ODE generation on held-out prompts and scores with two models the RL loop **never sees**: `PickScore_v1` (preference) and `DINOv2-base` intra-prompt cosine distance (mode-collapse alarm if diversity drops `>15%`).

---

## Key Results & Honest Trade-Offs

### 1. Held-Out Generalization (No Reward Hacking)

![Held-out Gold Evaluation across 300 iterations](./plots/02_heldout_eval.png)

The clearest proof that DiffusionNFT improved actual visual quality—rather than gaming the three training rewards—is held-out **`PickScore_v1`**, which climbed monotonically at **every single eval** from `18.995` to **`19.298`** (`+1.6%`), improving in all five aspect ratios. Across the 5-bucket macro suite:
* `WD artifact` fell **`-16.3%`** (`0.046 → 0.039`), led by `16:9` dropping from `0.095 → 0.054`.
* `WD pos` (prompt tag adherence) rose **`+2.5%`** (`0.573 → 0.587`).
* `WD count error` edged down `-2.3%` overall (`0.224 → 0.219`), hitting its lowest point (`0.186`) at step `200`.
* Macro `DINOv2` diversity dipped just **`-3.5%`** (`0.182 → 0.176`), staying safely clear of mode collapse.

### 2. Quality vs. Diversity Pareto Frontier

![KL drift and quality-diversity trade-off](./plots/03_kl_and_tradeoff.png)

Velocity KL drift $\|v_\theta - v_{\text{ref}}\|^2$ grew smoothly as $t^{1.16}$ to `0.0043` (`4.47 × 10⁻³` at step 300), with conditional and unconditional branch drift staying tightly anchored around `~0.001` (`4.1×` smaller than CFG-composed drift). Plotting held-out metrics directly against drift reveals a sharp practical takeaway: `gold pick` climbs almost linearly all the way to step `300`, whereas `gold diversity` holds completely flat (`0.181–0.187`) through step **`250`** and only takes its first real dip between `250` and `300` (`0.181 → 0.176`). Using step `250`—or merging step `300`'s LoRA EMA at `merge_alpha = 0.80–0.85`—captures almost all of the quality gain at nearly zero diversity cost.

### 3. Per-Bucket Scoreboard (Wins & Candid Caveats)

![Per-bucket scoreboard](./plots/04_per_bucket_scoreboard.png)

White dots mark statistically significant linear trends (`p < 0.05`) across the 7 evals:
* **Clear wins:** `gold pick` is statistically significant in **all 5 buckets and macro** (`+0.5%` to `+2.8%`). Extreme aspect ratios saw the biggest structural fixes: `9:16` cut count errors by **`-40.6%*`** and gained **`+6.9%*`** on `WD pos`; `16:9` cut artifacts by **`-43.9%*`**; `3:4` cut artifacts by **`-20.8%*`**.
* **Two honest caveats:** `1:1` diversity dropped **`-17.7%*`** (`0.25 → 0.205`)—the only bucket to cross the 15% warning line, likely because square framing had fewer degrees of freedom under `cfg = 4.5`. And `4:3` shows `+112.8%` on `WD artifact` (not significant), which is a small-denominator swing on 9 prompts (`0.014 → 0.030`) rather than a systemic artifact spike.

### 4. Bucket-Adjusted Online Rewards & Effect Sizes

![Training rewards](./plots/01_training_rewards.png)

After controlling for which bucket was drawn each step, online **HPSv2.1** climbed **`+0.271 / 100 steps`** (`p = 0.001`, `+0.75σ` total effect size) and **`WD pos`** rose **`+0.00704 / 100 steps`** (`p = 0.034`, overall WD `+0.42σ`), while **Aesthetic-Shadow-v2** stayed essentially flat (`+0.020 / 100 steps`, `p = 0.368`, `+0.14σ`)—confirming the `0.15` weight kept aesthetic polish intact without over-cooking textures.

---

<details>
<summary><strong>Diagnostic Plots (Signal Quality, Optimization Health, Bucket Confound, Correlations, Timing &amp; Scorecard)</strong></summary>

### Learning-Signal Quality &amp; Effect Sizes
![Learning-signal quality](./plots/05_signal_quality.png)
Zero dead updates across the entire run: `0/300` zero-variance groups and `0/300` skipped steps. Within-group reward spread remained within `±25%` of early levels, `mean |advantage|` held steady around `0.47–0.50`, and `reward-prob σ` stayed flat at `~0.23` (no saturation of $r \in [0, 1]$).

### Optimization Health
![Optimization health](./plots/06_optimisation_health.png)
Gradient norm stayed flat at **`≈ 0.0088`** (`max 0.019` vs. `clip = 1.0`—zero clips). Per-iteration policy movement `d_old` tracked the cosine LR cleanly (`corr = 0.53`, easing from `2.25e-5 → 1.88e-5`). Raw `NFT loss` tracks `1.37 × MSE(old)` (`corr = 0.998`) by design because the anchor-normalized contrastive objective measures batch difficulty rather than decaying to zero.

### Why Raw Training Curves Look Flat (Bucket Confound)
![Bucket confound across RL metrics](./plots/07_bucket_confound.png)
Because each iteration draws one bucket (`n = 48–72` draws each), bucket identity alone explains **`35%`** of HPS variance (`3:4` averages `~26.4` vs. `16:9` at `~23.6`), **`28%`** of `WD pos`, **`26%`** of `WD reward`, and **`21%`** of `NFT loss`. Bucket adjustment is mandatory to read online RL logs accurately.

### Residual Metric Co-Movement
![Residual metric correlations](./plots/08_metric_correlations.png)
After removing bucket identity and the linear time trend, cross-reward correlations remain modest and positive (`HPS ↔ WD: 0.38`, `HPS ↔ aes: 0.20`, `aes ↔ WD: 0.19`)—genuinely orthogonal signals that reinforce rather than fight each other. `grad norm` correlates `+0.34` with `|advantage|` as expected.

### Pipeline Timing Breakdown
![Pipeline timing](./plots/09_pipeline_timing.png)
Steady-state speed held flat at **`57 s / iteration`** (`64 iter/h`, `5.4 h` total): `19.7 s` (`34%`) ODE rollout sampling, `18.7 s` (`32%`) forward NFT optimization, `16.6 s` (`29%`) full FP32 FLUX VAE decode, and just `3.3 s` (`6%`) for all three reward models combined.

### Full Eval Scorecard (`base → 300`)
![DiffusionNFT eval scorecard](./plots/10_eval_scorecard.png)
Step `300` wins `gold pick` (`19.30`, `+0.304`) and ties `WD artifact` (`0.039`); step `200` achieves the lowest `WD cnt err` (`0.186`); step `250` wins `WD pos` (`0.590`) while holding `gold div` at `0.181`.

</details>

---

## Reproducing Phase 3

```bash
# 1. Phase-0 Preflight (~3 min: 5-AR ODE50 vs ODE20 + r=0.5 zero-grad check + T4 bench)
python train_diffusion_nft_5b.py --verify_preflight \
    --init_from /kaggle/working/unet_ft_final.pt \
    --stats_path /kaggle/working/latent_stats.pt \
    --tag_vocab /kaggle/working/tag_vocab.json

# 2. Full 300-step 2x T4 DDP DiffusionNFT run (~5.4 hrs)
torchrun --standalone --nproc_per_node=2 train_diffusion_nft_5b.py \
    --init_from /kaggle/working/unet_ft_final.pt \
    --stats_path /kaggle/working/latent_stats.pt \
    --tag_vocab /kaggle/working/tag_vocab.json \
    --dataset_repo dheeren-tejani/dit_latents_aesthetic_5b \
    --hf_repo dheeren-tejani/unet-conditional-5b-nft \
    --max_steps 300 --eval_every 50 --save_every 50

# 3. Export merged standalone checkpoint at chosen LoRA alpha (e.g. 0.85 or 1.0)
python train_diffusion_nft_5b.py --export_merged \
    --init_from /kaggle/working/unet_ft_final.pt \
    --lora_ckpt /kaggle/working/nft_output/checkpoints/lora_nft_step_000300.pt \
    --merge_alpha 0.85 \
    --tag_vocab /kaggle/working/tag_vocab.json \
    --export_out /kaggle/working/unet_nft_merged_a085.pt
```
