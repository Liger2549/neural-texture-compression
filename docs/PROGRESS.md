# Progress Log

## 2026-12-27 — M5: Mipmaps ✅

**Done**
- Branch `m5-mipmaps`. Step plan in `docs/milestones/M5-STEPS.md`; decisions D15 (hybrid: latent pyramid + LOD input) and D16 (latent grids wrap at tile edges when rendering)
- `train/ntc/mips.py`: target mip chain (albedo averaged in linear space, normals renormalized), mip sampling chances, LOD per screen pixel. `downsample_2x`, `normalize`, `mip_probs` and `lod_from_uv` written by me; sRGB conversion, storage ↔ working layout and `build_mip_chain` by the AI
- `train/ntc/latent.py`: `latent_mip`, `level_of`, `level_sizes`, `MipPyramid.forward` and the LOD input in `NTCModel.forward` written by me; the `MipPyramid` setup, `pyramid_bpt`, `NTCModel(mips=...)` and `LatentGrid.wrap` by the AI
- `train_ntc.py --mips`: picking the mip and the training step written by me; the mip chain on the GPU and per-mip logging by the AI
- Scripts (AI): `build_mips.py` (mip chain pictures), `bc_mips.py` (BC per mip), `eval_mips.py` (per-mip table: BC / decoded-then-averaged / naive / hybrid), `render_plane.py` (receding-plane render)
- 28 new tests, 63 in total, all passing
- Deleted the concept docs (`docs/concepts/`): I'm not writing any more of them

**Results: PSNR over all channels per mip, `c8f4` 4-bit (`results/Metal016/m5/`)**

| Mip | Size | BC, all mips (32 bpt) | Decoded, then averaged (upper bound) | Naive (M4b grids averaged) | Hybrid 40k | **Hybrid 60k (4.82 bpt)** |
|---|---|---|---|---|---|---|
| 0 | 2048² | 46.10 | 34.99 | 34.99 | 34.46 | **34.55** |
| 1 | 1024² | 44.84 | 40.47 | 26.59 | 37.69 | **38.01** |
| 2 | 512² | 43.78 | 44.72 | 31.97 | 38.45 | **38.85** |
| 3 | 256² | 42.90 | 48.43 | 29.88 | 40.86 | **41.63** |
| 4 | 128² | 42.31 | 51.52 | 31.51 | 42.36 | **43.47** |
| 5 | 64² | 41.76 | 53.72 | 30.71 | 39.28 | **39.43** |
| 6 | 32² | 41.70 | 55.14 | 29.45 | 42.10 | **42.18** |
| 7 | 16² | 42.96 | 55.43 | 28.14 | 37.55 | **40.51** |
| 8 | 8² | 46.49 | 55.61 | 26.31 | 39.23 | **44.05** |

"Decoded, then averaged" = the M4b model decoded at mip 0, then averaged: the right answer for that model, but 4^m decodes per pixel.

**Findings**
1. **Averaging latent codes doesn't give mips.** Naive is 12–29 dB below "decoded, then averaged" at mips 1–8, and the gap grows the further out. Metalness stays black/white instead of turning grey: the MLP ends in a sigmoid, so an averaged code still decodes to "metal" or "not metal".
2. **The hybrid fixes it for +6.7% storage** (4.52 → 4.82 bpt): 7–18 dB better than naive at mips 1–8, and metalness turns grey at a distance like the target.
3. **Mip 0 costs 0.44 dB** (34.99 → 34.55). Not too few steps: at 60k, mip 0 gets ~43k steps, more than M4b's 40k, and gained only +0.09 over the 40k run. The cause is sharing: F0's grids and the MLP also serve mips 1–2, which are also furthest below the upper bound.
4. Against full BC with all its mips (32 bpt, 6.6× more memory): ahead at mips 4 and 6, behind elsewhere.
5. **Render:** no mips sparkles near the horizon; reference, BC and hybrid are smooth; naive is streaky. The hybrid has faint horizontal streaks in the last ~20 rows (mips 9–11, the tiniest level).
6. The small mips are noisy: mips 7–8 swing ±2 dB between training checkpoints, so their numbers from one run aren't reliable.

**Decisions (mine)**
- The hybrid (D15) instead of a full pyramid (+33% storage) or the LOD input alone
- Keep the 60k model; don't grow the pyramid (F0 serving only mips 0–1, ~+25% storage) to win back mip 0
- Skip the other configs (step 9): the final config is picked in M7 once decode cost is measured
- No more concept docs

**Open issues**
- Mip 0 is 0.44 dB below M4b; F0 serving fewer mips not tried
- The smallest levels (F3, F4) get few steps: noisy numbers, streaks at the horizon
- Training clamps at grid borders, rendering wraps (D16); decide in M6 when the export format fixes the sampler mode
- Trilinear filtering decodes 2 mips per pixel (2 MLP runs); M7 decides how to filter (the paper uses stochastic filtering)

**Next step**
- M6: export format + reference decoder, and 2–3 more materials

## 2026-12-11 — M4b steps 1–6: training ablations, fixed quantization range, sweep with the new recipe

**Done**
- `train_ntc.py`: new flags, defaults unchanged so M4 runs still reproduce
  - `--lr-schedule cosine`: scheduler and its step written by me
  - `--sampling stratified`: idea mine (block corners + random offset per block), code by the AI after I explained it
  - `--finetune`: round + freeze + mode off written by me (first try missed the `for` loop and set `g.grid.mode`; both silent bugs, found in review)
  - `--grid-range`: clamp after each step written by me; `--loss-weights` by the AI
- `latent.py`: `quant_range` written by me (fixed range or min/max); the three quantize functions use it (AI). 2 new tests, 35 in total, all passing
- `sweep_m4b.py`, `plot_m4b.py` (AI): the 6 M4 configs × 4/8-bit with the new recipe, chart and table in `results/Metal016/m4b/sweep/`. The M4 sweep in `m4/sweep` is kept as it was
- Decisions: D13 (fixed range [−1, 1]), D14 (loss weights normal 2, roughness 3); D10's min/max range marked superseded
- Ablation table with every run: `docs/milestones/M4B-STEPS.md`

**Results 1: ablations on `c8f4` 4-bit (seed 42)**

| Change | PSNR all (dB) | Kept? |
|---|---|---|
| M4 starting point (5k steps, min/max range) | 32.26 | – |
| Cosine LR decay (5k / 20k) | 32.08 / 32.66 | No |
| **20k steps** | **32.78** | **Yes** (+0.52) |
| Batch 4× / stratified sampling / freeze + fine-tune | 32.74 / 32.76 / 32.74 | No (all within noise) |
| **Fixed range [−1, 1]** (20k) | **34.68** | **Yes** (+1.90) |
| **40k steps** (with fixed range) | **35.08** | **Yes** (+0.40) |
| **Roughness weight 3** (40k) | **35.03** | **Yes**: roughness +2.4 dB, others ≤ −0.3 |

- **Training or capacity?** Neither, mostly quantization. Every training change except length was within noise. The fixed range gave the biggest gain: with min/max, a few outliers stretched the range and the 4-bit grids carried only 2.1–3.0 bits of information per value; with [−1, 1] they carry 3.6–3.9.
- Longer training only paid off again after the fixed range: before it the curve was flat from ~14k, after it still rose at 40k. More information in the grids gives the model more to learn.
- GPU non-determinism: two runs with the same seed and settings differed by 0.11 dB at step 20k, so the 0.16 dB threshold from M4 holds.

**Results 2: sweep, M4 vs M4b (`results/Metal016/m4b/sweep/sweep.md`)**

![M4 vs M4b](../results/Metal016/m4b/sweep/rd_chart.png)

| Config | bpt (4-bit) | M4 → M4b, 4-bit | bpt (8-bit) | M4 → M4b, 8-bit |
|---|---|---|---|---|
| `m8` | 2.02 | 29.86 → 31.80 | 4.02 | 31.58 → 32.22 |
| `c8f2` | 2.52 | 31.42 → 32.84 | 5.02 | 32.50 → 33.25 |
| `c8f4` | 4.52 | 32.26 → 34.99 | 9.02 | 33.77 → 35.43 |
| `c16f4` | 5.02 | 32.44 → 35.37 | 10.02 | 33.84 → 35.91 |
| `3lvl` | 6.27 | 32.83 → **36.41** | 12.52 | 34.70 → **37.31** |
| `full2` | 8.02 | 30.55 → 31.95 | 16.02 | 33.48 → 33.14 |

**My findings**
1. The recipe helps every config, not only `c8f4` where it was tuned. Configs with several grids gain the most (`3lvl` +3.6 dB at 4-bit), single grids the least (+1.4–1.9).
2. **4-bit beats 8-bit at the same size:** spend bits on more grid, not more bits per value. `3lvl` 4-bit (6.27 bpt, 36.41 dB) beats `c8f4` 8-bit (9.02 bpt, 35.43 dB). 8-bit gains less from the recipe, probably because the range was tuned for 4-bit: at 8-bit the levels are 0.008 apart, less than one Adam step.
3. **Against BC at the same memory:** `3lvl` 4-bit 36.41 dB at 6.27 bpt vs BC 1024² 30.94 dB at 6 bpt (+5.5 dB), and it now beats BC 1024² on every map, roughness included (41.96 vs 41.58).
4. Against full-resolution BC (46.1 dB at 24 bpt) the gap is still ~9.7 dB, at 3.8× less memory.
5. `full2` stays the weakest: 2 numbers per texel are not enough for 7 channels (metalness 28.8 dB at 4-bit), and it is the one run that got worse (8-bit −0.34 dB).

**Decisions at the end of M4b (mine)**
- `train_ntc.py` defaults stay as they were, so M4 commands still reproduce; the recipe is passed as flags (`sweep_m4b.py` `RECIPE`): `--steps 40000 --grid-range 1 --loss-weights roughness=3`
- Main config for M5–M6: `c8f4` 4-bit; the final config is picked in M7 once decode cost is measured
- Deferred: B1 positional encoding, B2 learned interpolation, B4 bigger MLP (decode cost; may interact with the M5 mip design)

**Open issues**
- 8-bit may want its own range or grid learning rate (not tuned).
- Loss weights (D14) to be checked by eye in the renderer (M9).
- Per-grid range (coarse 2, fine 1) not tried.

**Next step**
- M5: mipmaps (choose the approach with me first: latent pyramid or mip level as MLP input)

## 2026-12-10 — M4b step 0: BC at the same memory (in progress)

**Done**
- Branch `m4b-closing-the-gap`. Step plan in `docs/milestones/M4B-STEPS.md`
- `train/scripts/bc_curve.py`: each map shrunk to 1024² / 512² / 256², compressed with texconv, decoded, stretched back to 2048², compared with the full reference. `downscale` (box filter), `upsample` (bilinear) and `bits_per_texel` (per texel of the full texture) written by me, the rest by the AI
- `plot_m4.py` (AI): the M4 chart now shows the BC curve, not only the full-resolution point
- Decision: D12 (box filter for shrinking; Lanczos noted as a later option, max rejected)

**Results (`results/Metal016/bc_curve/bc_curve.md`)**

| BC stored at | bpt | PSNR all (dB) | albedo | normal | roughness | metalness |
|---|---|---|---|---|---|---|
| 2048² | 24 | 46.10 | 47.82 | 47.17 | 52.18 | 41.08 |
| 1024² | 6 | 30.94 | 29.91 | 31.88 | 41.58 | 29.21 |
| 512² | 1.5 | 27.76 | 27.38 | 30.20 | 36.99 | 23.84 |
| 256² | 0.375 | 25.16 | 25.74 | 29.65 | 33.33 | 19.71 |

- **At the same memory, every 4-bit M4 model already beats BC:** `c8f4` 32.26 dB at 4.52 bpt vs BC 1024² 30.94 dB at 6 bpt (+1.3 dB, 25% less memory); `3lvl` 32.83 dB at 6.27 bpt (+1.9 dB); `m8` 29.86 dB at 2.02 bpt vs ≈28.4 dB for BC (interpolated between 512² and 1024²).
- The "11 dB behind BC" from M4 compared against BC with ~5× more memory.
- Per map (`c8f4` vs BC 1024²): NTC wins on albedo (+1.4), normal (+0.7) and metalness (+2.6; BC blurs the hard 0/1 edges), but **loses on roughness (−4.3 dB)**. Candidate for D1 (loss weights).

**Next step**
- M4b step 1: cosine learning-rate decay (A1)

## 2026-10-25 — M4: Multi-resolution latents + quantization ✅

**Done**
- Branch `m4-multires-quant` from `main` (after the M3 merge, #4). Step plan in `docs/milestones/M4-STEPS.md`
- `train/ntc/latent.py`, written by me:
  - `grid_bpt(size, channels, bits_per_value, tex_size)`: size of one grid in bits per texel
  - `MultiResGrid`: several `LatentGrid`s in an `nn.ModuleList`; looks up each one and concatenates the codes. `NTCModel` takes lists `channels`, `sizes` (channels first everywhere); the MLP input is the sum of the channels
  - `quantize` (round onto `2**bits` levels between the grid's min and max), `quantize_noise` (±½ step uniform noise), `quantize_ste` (straight-through estimator; no clamp, because clamp gave 0 gradient to values on the edge levels)
  - `LatentGrid.mode` / `bits`: the grid is quantized before sampling
- `train_ntc.py`: the noise → STE schedule written by me; `--channels`, `--sizes`, `--grid-bits`, `--ste-from` flags and logging of the rounded model's PSNR by the AI
- `eval_ntc.py`: fp16 round trip for grids and MLP stored at 16 bits written by me; `--grid-bits` (quantize after loading) and the size breakdown (grids, scale/offset, MLP) by the AI
- `sweep_m4.py`, `plot_m4.py` (AI): 6 configs × 4 methods × 4/8-bit, chart and table in `results/Metal016/m4/sweep/`
- 11 new pytest tests, 33 in total, all passing
- Decisions: D10 (per-grid min/max range, 4/8-bit), D11 (noise-only QAT; default is now `--ste-from 1.0`)

**Results 1: one grid vs several (fp16, 5,000 steps, `results/Metal016/m4/<run>/train.json`)**

| Run | Grids (channels × size²) | bpt | PSNR all channels (dB) |
|---|---|---|---|
| `f2` | 2 × 1024² | 8 | 30.99 |
| `single` (M3 setup) | 8 × 512² | 8 | 31.67 |
| `f4` | 4 × 1024² | 16 | 33.28 |
| `c8f4` | 8 × 256² + 4 × 1024² | 18 | 33.88 |

- Same size (8 bpt): `single` beats `f2`. A fine grid alone is not enough; 2 numbers per texel are too few to describe all 7 channels.
- `f4` beats `single`: more numbers, and closer together (one grid point per 2×2 texels instead of 4×4), so smaller details survive.
- `c8f4` vs `f4`: the coarse grid adds +0.6 dB for only +2 bpt. The coarse grid gives many channels cheaply, the fine grid gives resolution with few channels.

**Results 2: quantizing `c8f4` (`results/Metal016/m4/`)**

| Grids | Method | bpt | PSNR all (dB) |
|---|---|---|---|
| fp16 | – | 18.02 | 33.88 |
| 8-bit | quantized after training | 9.02 | 33.86 |
| 4-bit | quantized after training | 4.52 | 30.22 |
| 4-bit | QAT noise → STE (seed 0 / 1) | 4.52 | 32.15 / 32.31 |
| 4-bit | QAT noise only (seed 0 / 1) | 4.52 | 32.23 / 32.39 |
| 4-bit | QAT STE only | 4.52 | 31.92 |
| 2-bit | quantized after training | 2.27 | 9.88 |

- MLP in fp16 instead of fp32: −0.02 bpt, PSNR unchanged (32.23 dB both). The output is stored as 8 bits anyway, so the fp16 error disappears in the final rounding.

**Results 3: sweep (6 configs, 5,000 steps, seed 42, `results/Metal016/m4/sweep/sweep.md`)**

![quality vs bpt](../results/Metal016/m4/sweep/rd_chart.png)

Best result per config and bit depth (QAT noise only), next to quantizing after training:

| Config | Grids | 4-bit bpt | 4-bit PSNR (after → QAT) | 8-bit bpt | 8-bit PSNR (QAT) |
|---|---|---|---|---|---|
| `m8` | 8 × 512² | 2.02 | 27.07 → 29.86 | 4.02 | 31.58 |
| `c8f2` | 8 × 256² + 2 × 1024² | 2.52 | 29.91 → 31.42 | 5.02 | 32.50 |
| `c8f4` | 8 × 256² + 4 × 1024² | 4.52 | 30.22 → 32.26 | 9.02 | 33.77 |
| `c16f4` | 16 × 256² + 4 × 1024² | 5.02 | 30.80 → 32.44 | 10.02 | 33.84 |
| `3lvl` | 16 × 128² + 8 × 512² + 4 × 1024² | 6.27 | 31.28 → 32.83 | 12.52 | 34.70 |
| `full2` | 2 × 2048² | 8.02 | 29.42 → 30.55 | 16.02 | 33.48 |
| **BC** | BC7 + BC5 + 2 × BC4 | | | **24** | **46.1** |

**My findings**
1. **8-bit:** QAT doesn't help at 8-bit. An 8-bit step is 17× smaller than a 4-bit step, so rounding barely changes the codes: quantizing after training is already within 0.05 dB of fp16.
2. **4-bit:** QAT gains 1.1–2.8 dB over quantizing after training. The best 4-bit model is `3lvl` with noise only (32.8 dB at 6.3 bpt). `m8` gains the most (+2.8 dB), probably because it has only one grid, so every rounding error goes straight into the MLP's input.
3. **More grid or more bits?** At ~5 bpt both are about equal on this material: `c8f2` 8-bit gets 32.50 dB and `c16f4` 4-bit gets 32.44 dB, a smaller difference than changing the seed (0.16 dB). More bits make each stored value more accurate; more grid gives more detail and more numbers for the coarse shapes. Which one wins probably depends on the material's patterns.
4. **Why `full2` is the worst:** it has one grid point per texel, so it can store fine detail everywhere, but only 2 numbers per texel for all 7 channels, and no coarse grid. The 2 numbers went mostly to albedo (its 8-bit albedo, 36.8 dB, is the best of all configs), while roughness and metalness are the worst of all configs. It also learns slowly: each of its 4M grid points is updated only about 300 times in 5,000 steps.
5. **Acceptance:** No, not yet. The best neural result is 34.8 dB at 12.5 bpt, against BC's 46.1 dB at 24 bpt. These models only trained for 5,000 steps. Longer training might improve them; if it doesn't, this is the best this setup can do. Viewed as a whole texture, the 34.8 dB result doesn't look bad, and it uses half of BC's memory on this material. I don't want to jump to conclusions from PSNR alone: the real test is how it looks in a real renderer (M7–M9).

**Open issues**
- Closing the gap to BC, ideas from the NTC paper (Vaidyanathan et al. 2023): much longer training (250k iterations with ~8× bigger batches, vs our 5,000), cosine learning-rate decay to 0, a fixed quantization range with clamping in the backward pass only, a final phase with quantized latents frozen and only the MLP fine-tuned, and positional encoding as extra MLP input
- Learning-rate schedule (cosine decay, or reduce-on-plateau + early stop): QAT runs flatten out around step 3,000 with a constant learning rate; fp16 runs are still improving at step 5,000
- Entropy coding of the quantized grids for the file on disk (4-bit fine grid: 1.7 bits/value entropy): idea for M6, see D10
- Fixed-range quantization (clip outliers) instead of min/max: might help 4-bit, see D10
- Roughness got worse than M3 in some configs while normals improved (normal loss weight ×2)
- sRGB vs linear albedo → D9, still not written down (from M3)

**Next:** M4b — closing the gap (ablations from the NTC paper), then M5 — mipmaps.

## 2026-10-21 — M3: Latent grid + tiny decoder ✅

**Done**
- Branch `m3-latent-grid` from `main` (after the M2 merge, #3). Step-by-step plan in `docs/milestones/M3-STEPS.md`
- `train/ntc/latent.py`, written by me:
  - `LatentGrid`: learnable `(1, 8, 512, 512)` grid with a bilinear lookup (`F.grid_sample`, texel-centre convention like GPUs), `(N, 2)` UVs → `(N, 8)` codes
  - `TinyMLP`: 8 → 64 → 64 → 7, ReLU, sigmoid output (5,191 params)
  - `NTCModel`: lookup → MLP, `(N, 2)` → `(N, 7)`
  - `weighted_l2`: per-channel MSE with configurable weights (normals ×2 by default)
- `train/scripts/train_ntc.py`: Adam with two learning rates (grid 1e-2, MLP 1e-3), random batches of 65,536 texels, PSNR log every 250 steps. Optimizer and training step written by me, the rest by the AI
- `train/scripts/eval_ntc.py`: full decode, per-channel PSNR/SSIM, normal angle error, bpt, crops vs BC. bpt line written by me, the rest by the AI
- 8 new pytest tests (`train/tests/test_latent.py`), 22 in total, all passing

**Results (Metal016, 2048², run `base`, 5,000 steps, 23 s on an RTX 3070 Laptop, `results/Metal016/m3/base/eval.md`)**

| Map | PSNR ours (dB) | PSNR BC (dB) | SSIM ours | SSIM BC |
|---|---|---|---|---|
| albedo | 31.02 | 47.82 | 0.835 | 0.997 |
| normal | 30.96 (3.31°) | 47.01 (0.54°) | 0.722 | 0.994 |
| roughness | 38.20 | 52.18 | 0.925 | 0.997 |
| metalness | 31.79 | 41.08 | 0.961 | 0.998 |
| **Size** | **8.02 bpt** (2.1M params, fp16) | **24 bpt** | | |

- Size: 8.02 bpt for all 7 channels, about 3× smaller than BC (24 bpt).
- Quality: roughness is the best channel (38.20 dB) and normal the worst (30.96 dB, albedo almost the same). Every channel is still 9–17 dB below BC.
- Look: our output is blurrier than the reference and fine detail is less visible. The error is highest where the texture has a lot of small detail (`crops/normal.png`).
- Why: the grid is 512×512 for a 2048×2048 texture, so one grid point covers 4×4 texels, and bilinear blending between grid points can't make details smaller than that. M4 adds multi-resolution grids (a finer grid for small details) and quantization to keep the size low.
**Open issues**
- Experiments not run yet: more steps (still +0.2 dB per 1,000 steps at step 5,000), learning rates, normal weight
- sRGB vs linear albedo → D9. Trained on sRGB-encoded values (same as the BC baseline); decision not written down yet

**Next:** M4 — multi-resolution grids + quantization.

## 2026-10-04 — M2: Single-texture MLP ✅

**Done**
- `train/ntc/mlp.py`: coordinate MLP `(u, v) → RGB`, optional Fourier features. `fourier_features` written by me
- `train/scripts/overfit.py`: trains on random texel batches, logs full-image PSNR every 250 steps, saves checkpoint crops, config and metrics to `results/Metal016/m2/<run>/`
- `train/scripts/compare_m2.py`: side-by-side figure, PSNR curve, results table (`results/Metal016/m2/m2.md`)
- `matplotlib` added (D8); 14 pytest tests passing
- `docs/concepts/spectral-bias.md`: why plain MLPs are blurry (written by me, restructured and grammar-checked with AI; removed in M5)

**Results (Metal016 albedo, 2048², 5000 steps, `results/Metal016/m2/m2.md`)**

| Run | Params | bpt (fp16) | PSNR (dB) | SSIM |
|---|---|---|---|---|
| plain MLP | 198,915 | 0.76 | 22.31 | 0.361 |
| Fourier features (10 freqs) | 208,643 | 0.80 | 25.91 | 0.469 |
| BC7 baseline | | 8 | 47.82 | 0.997 |

- Plain MLP: only the overall layout survives, a smooth blur (spectral bias).
- Fourier features: +3.6 dB at the same size; patches and spots appear, but close-up crops are still soft.
- One MLP can't memorize 4M texels of detail. This motivates M3: store the detail in a latent grid and keep the MLP small.

**Open issues**
- Linear vs sRGB albedo for training is still open (decide in M3, see D7/D8)
- Before M3: skim NVIDIA's "Random-Access Neural Compression of Material Textures" (overview, architecture, results)

**Next:** M3 — latent grid + tiny decoder.

## 2026-09-29 — M1: BC baseline ✅

**Done**
- Material config system: `train/configs/materials/Metal016.json` + config-driven loader (`train/ntc/material.py`). Multiple materials planned, each trained separately (DECISIONS.md D6)
- `rebuild_normal_z` and `psnr` written by me; SSIM and normal angle error added (`train/ntc/metrics.py`)
- `train/scripts/baseline.py`: texconv compress → decode → measure. Measurement choices in D7
- 9 pytest tests passing (`train/tests/`)
- `docs/concepts/bc-compression.md`: BC explainer (written by me; removed in M5)
- `docs/AI-USAGE.md`: what I did vs. what the AI assistant did

**Results (Metal016, 2048², `results/Metal016/baseline.md`)**

| Map | Format | bpt | PSNR (dB) | SSIM |
|---|---|---|---|---|
| albedo | BC7 sRGB | 8 | 47.82 | 0.9970 |
| normal | BC5 | 8 | 47.01 (0.54° angle error) | 0.9942 |
| roughness | BC4 | 4 | 52.18 | 0.9971 |
| metalness | BC4 | 4 | 41.08 | 0.9976 |
| **Total** | | **24** | 12 MiB (16 MiB with mips) | |

- Metalness has the lowest PSNR: error is only on patch edges, where one 4×4 BC4 block must span 0–255 with 8 levels.
- BC is already above 40 dB everywhere, so the realistic NTC goal is similar quality at fewer bits per texel.

**Open issues**
- Optional: A/B BC7 default vs `-bc x` quality (D7)

**Next:** M2 — overfit a single texture with an MLP (plain vs Fourier features).

## 2026-09-28 — M0: Repository setup ✅

**Environment**
- GPU: NVIDIA GeForce RTX 3070 Laptop GPU (8 GB)
- Python 3.13, PyTorch 2.14.0 + CUDA 13.0 (GPU training confirmed working)
- Windows, Git LFS for textures and binaries

**Done**
- Repo structure created (train/, runtime/, assets/, results/, docs/)
- Git LFS tracking set up before adding any images
- Python virtual environment + requirements.txt (direct dependencies pinned; fresh install tested, CUDA works)
- Material chosen: `Metal016` (ambientCG, 2K PNG). 7 channels: albedo RGB, normal XY (NormalDX), roughness, metalness. No AO (DECISIONS.md D5)
- Other candidates (Ground054, Ground068, Marble016, Metal055A) compared and deleted before the first commit
- README, ROADMAP, PROGRESS, DECISIONS created

**Open issues**
- None

**Next:** M1 — BC baseline (compress the material with texconv, measure size and quality)