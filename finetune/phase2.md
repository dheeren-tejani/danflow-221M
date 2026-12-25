# Phase 2 — Aesthetic Curation & 5-Bucket Aspect-Ratio Expansion

Coming out of Phase 1, the 221M UNet had a solid grasp of anime anatomy, lighting, and tags, but it had two obvious ceilings: it only spoke a single aspect ratio (`3:4`), and it was trained on unfiltered Danbooru—meaning every clean illustration sat next to rough sketches, comic panels, watermarks, and dated 2008 uploads.

Phase 2 fixed both in two stages: first building an empirically audited, subject-stratified 5-bucket aesthetic dataset (`~430k` latents), then fine-tuning the pretrained EMA weights across all five aspect ratios for `80,000` micro-steps (`20,000` optimizer steps) on `2× T4`.

---

## Aspect-Ratio Buckets & Run Summary

Every bucket was sized to keep latent token area within `4.8%` of `3:4` (`4,032–4,224` spatial tokens), keeping compute and VRAM nearly identical across shapes:

| Bucket | Ratio | Pixel Dims `(W×H)` | Latent Shape `(C, H, W)` | Curated Target (incl. 512 val) | Sampler Weight |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `9:16` | `384 × 704` | `(16, 88, 48)` | `85,000` | `0.22` |
| `1` | `3:4` | `448 × 576` | `(16, 72, 56)` | `110,000` | `0.16` |
| `2` | `1:1` | `512 × 512` | `(16, 64, 64)` | `45,000` | `0.16` |
| `3` | `4:3` | `576 × 448` | `(16, 56, 72)` | `105,000` | `0.22` |
| `4` | `16:9` | `704 × 384` | `(16, 48, 88)` | `85,000` | `0.24` |

| Training Parameter | Value |
| :--- | :--- |
| **Scripts** | `audit_aesthetic_buckets.py`, `curate_pass1_score_and_tag.py`, `launch_kaggle_pass1.py`, `curate_pass2_repack.py`, `train_finetune.py` |
| **Initialization** | Phase 1 1M-step **EMA** weights $\to$ fresh fixed-decay EMA (`decay = 0.999`), exact pretraining `latent_stats.pt` preserved |
| **Steps & Batch** | `80,000` micro-steps (`20,000` opt steps, `≈ 5.9` epochs on `~427.4k` train), `eff_batch = 128` (`16 × 2 DDP × 4 accum`) |
| **Split Learning Rates** | UNet: `2.5e-5 → 2.5e-6` (`2.4k` warmup); `TagEncoder`: `0.25×` (`6.25e-6 → 6.25e-7`, `0.0` WD on embeddings) |
| **Schedule & Dropout** | `time_shift = 1.5`, `cfg_dropout = 0.12`, `tag_dropout_per_tag = 0.05`, `gradient_clip = 0.5` |
| **Macro Validation Loss** | **`0.56399 → 0.56205`** (`-0.00193`, `-0.34%`, improved at every `8k` eval on `2,560` static 5-bucket val samples) |
| **Compute Time** | `26.6 h` active training across 4 Kaggle sessions (`38.9 h` wall-clock, `110–123 s / 100` micro-steps) |

---

## Stage A — Empirical Data Audit & Curation Pipeline

Blindly applying a single aesthetic scorer and a copy-pasted tag banlist is one of the fastest ways to ruin a fine-tune (you end up wiping out scenery, male characters, and painterly art while keeping glossy plastic portraits). Before scoring millions of latents, we ran a systematic 3-script curation pipeline:

1. **5,000-Image Pre-Curation Audit (`audit_aesthetic_buckets.py`):** Sampled `1,000` raw latents per bucket (`5,000` total) and generated visual contact sheets, banlist A/B diffs, pairwise scorer disagreement grids, a TAEF1 vs. full FLUX AutoencoderKL rank-correlation check, and a subject diversity retention audit across 5 orthogonal scorers (`waifu_v3`, `waifu_v4`, `cafe_aesthetic`, `anime_dbaesthetic`, and `anime-aesthetic-nafcsd`). Three findings directly shaped production:
   * *Banlist cleanup:* A naive 248-tag banlist throws away high-craft images tagged with `blurry_background`, `chromatic_aberration`, `painting_(medium)`, `faux_traditional_media`, and normal framing (`feet_out_of_frame`, `cropped_legs`). Unbanning those false positives while keeping real junk (`sketch`, `4koma`, `watermark`, `signature`, `dated`, `bad_anatomy`, `text_focus`) rescued thousands of clean illustrations.
   * *Scorer blind spots:* `nafcsd` gave `no_humans` scenery a `0.00×` top-15% retention rate, and `dbaes` systematically penalized `1boy` / male-only art.
   * *Bucket 2 (`1:1`) quality distribution:* Raw square samples skewed lower quality on average, justifying a tighter selection floor (`45k` target vs. `85k–110k` on other buckets).
2. **FP16 Cascade Scoring & Tagging (`curate_pass1_score_and_tag.py` + `launch_kaggle_pass1.py`):** Ran two independent single-GPU workers on Kaggle `2× T4` (pre-warmed weights, auto-restored HF progress, atomic per-shard JSONL append). To make multi-million-image scoring viable on T4s, every stage was parity-verified in FP16: TAEF1 channels-last decode, constant-folded SDPA SwinV2 for both WD14 v3 and PyTorch-loaded `dbaes` (`swinv2pv3_v0_448_ls0.2_x`, startup parity `<0.015`), one shared GPU-native `224×224` CLIP tensor feeding both FP16 `waifu_v3` and SDPA-patched `nafcsd.csd`, and a subject-aware linear Sum-Gate that skips heavy SigLIP2-naflex (`576` patches, `prep=False` skipping CPU WebP) on low-probability rows and `no_humans` images. Bucket 1 reused existing Phase 1 tags via `--mode score_only`.
3. **CPU Subject-Stratified Selection & Compact Repack (`curate_pass2_repack.py`):** Filtered `ok == 1` and `wm != 1`, then ranked *within* three subject strata using audit-calibrated blends:
   * `no_humans`: `0.75 * rank(waifu_v3) + 0.25 * rank(dbaes)` (with a `>= 2%` floor per bucket)
   * `male_only`: `0.45 * rank(waifu_v3) + 0.25 * rank(dbaes) + 0.30 * rank(nafcsd)`
   * `female_and_mixed`: equal 3-backbone mean `(waifu_v3 + dbaes + nafcsd) / 3`
   
   Winners were globally shuffled across all source shards, `512` static validation latents per bucket (`2,560` total) were carved out first, and raw `bfloat16` bytes were scatter-copied verbatim in a single streaming pass into `~20k`-entry (`~2.58 GB`) IID shards pushed to `dheeren-tejani/dit_latents_aesthetic_5b`.

---

## Stage B — Multi-Bucket Fine-Tuning (`train_finetune.py`)

* **Protected Conditioning & Anchored EMA:** Loaded Phase 1's 1M-step EMA weights directly into the model and anchored a fresh fixed-decay EMA (`0.999`, `ema_converged_at = 0`) so validation and samples used EMA from step 0. Running `TagEncoder` at `0.25×` the UNet LR (`6.25e-6` vs. `2.5e-5`) prevented rare Danbooru tags from drifting on the smaller `430k` dataset.
* **Lockstep Interleaved Multi-Bucket DDP:** `MultiBucketInterleavedSampler` drains one shard per bucket at a time while interleaving buckets across every 4-step accumulation window according to `bucket_weights` (up-weighting the hardest unseen ratios `16:9`, `4:3`, `9:16`). Both T4 ranks always process the exact same bucket shape on every micro-step, eliminating NCCL straggler stalls.
* **Deadlock-Free Prefetching:** `VisitBasedShardPrefetcher` decomposes the epoch's bucket stream into exact contiguous shard visits sorted by first use, keeping up to `9` shards (`~23 GB`) in `/tmp` alongside an OrderedDict LRU mmap handle cache (`max_open_handles = 6`).

---

## Key Results & Empirical Analysis

### 1. Monotonic 5-Bucket Validation Progress

![Phase 2 macro validation loss and per-eval gains](./plots/02_validation_loss.png)

Macro EMA validation loss improved at **every single checkpoint** from `0.56399` at Step 0 down to **`0.56205`** at `80k` (`-0.00193`, `-0.34%`). Starting higher than Phase 1's `0.5573` is completely expected: four of the five buckets were unseen during pretraining, and the aesthetic subset has denser visual detail than raw Danbooru. Exactly **35%** of the gain (`6.8 × 10⁻⁴`) landed in the very first `8k` micro-steps (`2k` optimizer steps) as the UNet snapped onto the new canvas shapes, tapering cleanly to `0.4 × 10⁻⁴` in the final `72k → 80k` window as the cosine LR bottomed out at `2.5e-6`.

### 2. Unseen Aspect Ratios Gained Nearly `2×` More—Without Hurting `3:4`

![Validation loss improvement by aspect-ratio bucket](./plots/03_val_by_bucket.png)

The per-bucket curves split cleanly into two geometric tiers:
* **Familiar shapes (`1:1` at `-0.22%`, `3:4` at `-0.23%`):** `3:4` (`72×56`) already had 1M steps of pretraining, so its steady `-0.23%` drop is pure aesthetic adaptation with **zero catastrophic forgetting**. Square `1:1` (`64×64`) sits only ±8 latent pixels away from `3:4` and naturally tracks right beside it.
* **Extreme / landscape shapes (`9:16` at `-0.41%`, `4:3` at `-0.41%`, `16:9` at `-0.43%`):** Flipping the pretrained portrait prior (`H > W → W > H`) or stretching tall `9:16` framing had far more headroom, delivering nearly `2×` the relative reduction (`-2.28` to `-2.58 × 10⁻³`). Up-weighting `b0/b3/b4` in `bucket_weights` put gradient budget exactly where the model needed it.

### 3. The U-Shaped Timestep Profile Separates Framing from Polish

![Validation loss improvement by timestep bin](./plots/04_val_by_timestep.png)

Tracking `8k → 80k` gains across the five timestep bins (per-`t` JSONL logging began at `8k`) cleanly separates Phase 2's two jobs:
* **`t = 0.9` improved `3.0×` faster than the other bins (`-2.67 × 10⁻³` vs. `-0.90 × 10⁻³` avg):** Aesthetic curation mostly upgrades crisp eyes, shading, and fine lineart—high-frequency rendering that lives at `t = 0.9`.
* **`t = 0.1` finished second (`-1.19 × 10⁻³`), beating `t = 0.3` (`0.67`), `t = 0.5` (`0.69`), and `t = 0.7` (`1.04`):** High-noise `t = 0.1` governs global layout and framing. Learning wide `16:9` / `4:3` and tall `9:16` compositions forced big updates at `t = 0.1`, while mid-level anatomy (`t = 0.3, 0.5`) transferred cleanly out of the box.

### 4. Why Raw Training Loss Looks Flat & Complete Eval Scorecard

![Phase 2 eval scorecard](./plots/11_eval_scorecard.png)

Every single column in the scorecard—macro val, all five aspect ratios, and all five timestep bins—peaks at **`80k`**. Notice the **`0.093` intrinsic spread** across buckets (`1:1` sits at `0.5134`, `9:16` and `3:4` near `0.5576–0.5579`, `4:3` at `0.5746`, and detailed wide `16:9` scenes at `0.6067`). That spread directly explains why raw single-batch training loss (`σ ≈ 0.036`) looks flat on its own: ~67% of its step-to-step variance is just which bucket was drawn, drowning out a `0.0019` macro shift unless you evaluate on a fixed 5-bucket holdout.

---

<details>
<summary><strong>Diagnostic Plots (Training Loss, Improvement Heatmap, Gradients, Train vs. Val, Noise &amp; Throughput)</strong></summary>

### Raw Training Loss &amp; 10k-Block Confidence Intervals
![Phase 2 training loss](./plots/01_training_loss.png)
Batch-loss `σ ≈ 0.036` with an overall linear slope of `-0.0002 ± 0.0006` per 10k steps (`p = 0.79`); every 10k block's 95% CI overlaps the grand mean (`≈ 0.5605`). Because bucket identity accounts for ~67% of batch variance, deterministic 5-bucket validation—not raw batch loss—is the real progress gauge.

### Cumulative Improvement Heatmap (`8k → 80k`)
![Improvement heatmap across buckets and timesteps](./plots/05_improvement_heatmap.png)
Every single cell across all 5 buckets (`b0..b4`) and all 5 timestep bins (`t = 0.1..0.9`) increases strictly monotonically from `8k` to `80k`, confirming zero trade-offs between new aspect ratios and the pretrained `3:4` distribution.

### Learning Rate vs. Gradient Norm &amp; Distribution
![Learning rate vs gradient norm](./plots/06_lr_vs_gradnorm.png)
![Gradient norm distribution](./plots/07_gradnorm_distribution.png)
Starting from converged pretrained EMA weights at `eff_batch = 128` kept optimization extraordinarily calm: rolling median gradient norm eased from `0.118 → 0.074` (`corr = 0.70` with LR), and the single largest gradient norm across all `20,000` optimizer steps was **`0.21`** (at step `44,600`)—**zero** hits against `gradient_clip = 0.5`. Session boundaries (`S2`, `S3`, `S4`) restored seamlessly with zero spikes.

### Train EMA vs. Static 5-Bucket Validation
![Train vs validation](./plots/08_train_vs_val.png)
Over `~5.9` epochs on the curated split, training EMA wanders randomly `±0.005` *around* the validation line with zero downward separation—confirming the model adapted to the aesthetic and multi-AR distribution without memorizing the `427k` training set.

### Loss Noise &amp; Residual Distribution
![Loss noise and spikes](./plots/10_loss_noise.png)
Residual std stays near `σ ≈ 0.035` (wider than Phase 1's `0.027` due to the 5-bucket mixture), with a clean standardized residual histogram (`skew = -0.07`) and a maximum upward excursion of just **`3.2σ`**—zero corrupt shards or FP16 instabilities.

### Sessions &amp; Throughput Across Kaggle Runs
![Sessions and throughput](./plots/09_sessions_throughput.png)
Finished in `26.6 h` active training across 4 Kaggle sessions (`38.9 h` wall-clock, `12.4 h` idle gaps). Per-session medians (`123 s`, `116 s`, `110 s`, `121 s` per `100` micro-steps, `11%` spread) stay within ~4% of single-bucket Phase 1 (`113 s`), validating the area-matched bucket dimensions and lockstep DDP sampling.

</details>

---

## Reproducing Phase 2

```bash
# 1. Empirical 5,000-image audit (optional, run once on Colab/T4)
python audit_aesthetic_buckets.py --hf_repo dheeren-tejani/dit_latents --out_dir /content/aesthetic_audit

# 2. Multi-GPU FP16 tagging + cascade scoring on Kaggle 2x T4
python launch_kaggle_pass1.py --buckets 0 2 4
python launch_kaggle_pass1.py --buckets 3
python launch_kaggle_pass1.py --buckets 1 --mode score_only --existing_tags /kaggle/working/tags.jsonl

# 3. CPU subject-stratified selection & compact IID shard repack
python curate_pass2_repack.py --src_repo dheeren-tejani/dit_latents --dst_repo dheeren-tejani/dit_latents_aesthetic_5b --dry_run
python curate_pass2_repack.py --src_repo dheeren-tejani/dit_latents --dst_repo dheeren-tejani/dit_latents_aesthetic_5b --repack

# 4. 5-bucket aesthetic fine-tuning on Kaggle 2x T4
torchrun --standalone --nproc_per_node=2 train_finetune.py \
    --dataset_repo dheeren-tejani/dit_latents_aesthetic_5b \
    --hf_repo dheeren-tejani/unet-conditional-5b-aesthetic \
    --init_from /kaggle/working/unet_step_1000000.pt \
    --stats_path /kaggle/working/latent_stats.pt \
    --tag_vocab /kaggle/working/tag_vocab.json \
    --tag_init /kaggle/working/tag_init.pt
```
