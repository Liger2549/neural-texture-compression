# M4b — Closing the gap (step by step)

Goal: find out why M4 ends 11 dB below BC, and close as much of the gap as the numbers allow (see ROADMAP.md, M4b).
Open-ended: I try one technique at a time and stop when the gains get small, or when M5 is the better use of time.
Same way of working as M4: I write every line that carries the idea, Claude writes the plumbing.

## Where M4 ended

| | bpt | PSNR all channels |
|---|---|---|
| BC (texconv, 2048²) | 24 | 46.1 dB |
| `c8f4`, 4-bit QAT, noise only (seed 42) | 4.52 | **32.26 dB** ← starting point for the ablations |
| best M4 model (`3lvl`, 8-bit) | 12.52 | 34.81 dB |

## How each technique is tested (ablation)

- Model: `c8f4` 4-bit, noise-only QAT, seed 42, unless the step says otherwise.
- Add **one** change to the current best recipe, train, compare with the current best.
- Keep it only if it gains more than changing the seed does (**0.16 dB**, measured in M4). Otherwise drop it and write down why.
- Every run writes its config and metrics to `results/Metal016/m4b/<run>/`.

## Techniques

Sources: **paper** = Vaidyanathan et al., *Random-Access Neural Compression of Material Textures*, 2023 ([ar5iv](https://ar5iv.labs.arxiv.org/html/2305.17105)). **ours** = came up while doing M3–M4.

### 0. Measure fairly first

| # | Technique | What it is | Why it might matter | Source |
|---|---|---|---|---|
| 0a | **Same-memory BC curve** | BC stored at 1024² (6 bpt) and 512² (1.5 bpt), upsampled to 2048² and measured against the full reference | Our comparison (same resolution) is BC's best case. The paper also compares at the **same memory**, where BC has to drop resolution | paper |

Not a model change, so it isn't part of the ablation table. It adds a BC *curve* to the chart.

### A. Training (is the gap "not enough training"?)

| # | Technique | What it is | Why it might help | Cost | Source |
|---|---|---|---|---|---|
| A1 | **Cosine learning-rate decay** | Learning rate goes smoothly from its start value to ~0 by the last step | With a constant rate the values keep jumping and never settle; QAT runs flattened out around step 3,000 | 2 lines | paper |
| A2 | **Freeze + fine-tune** | Last ~5% of steps: round the grids for real, stop training them, train only the MLP on those exact codes | The MLP adapts to the exact stored codes; the paper uses this instead of STE | ~6 lines | paper |
| A3 | **Longer training** | 20k–50k steps instead of 5k | fp16 runs were still improving at step 5,000; the paper trains 250k iterations | a flag, more GPU time | paper |
| A4 | **Bigger batches / crops** | More texels per step (paper: 8 random 256×256 crops ≈ 524k texels, ours 65k random texels) | More signal per step, especially for the fine grid (each fine point is updated only ~300 times in 5k steps) | a few lines; VRAM limit (8 GB) | paper |
| A4b | **Stratified sampling** | Split the texture into blocks (e.g. 8×8 for 65k texels) and pick one random texel in every block, instead of 65k fully random texels | Fully random leaves ~37% of blocks empty in each step and doubles up others; one per block covers the whole texture evenly every step, at the same cost | ~5 lines | ours |
| A4c | **Random crops** | A few dense square crops per step (paper: 8 × 256²) instead of scattered texels | Every grid point inside a crop gets the gradient from all texels around it, not from 1–2; but each step covers only part of the texture | ~10 lines | paper |
| A5 | **Higher MLP learning rate** | 5e-3 instead of 1e-3 (paper's value) | Our MLP may learn too slowly compared with the grids | a flag | paper |
| A6 | **Reduce-on-plateau + early stop** | Halve the learning rate when PSNR stops improving; stop when it gets tiny | Trains each config just as long as it needs | a few lines | ours |

### B. Model (is the gap "model too small / wrong shape"?)

| # | Technique | What it is | Why it might help | Cost | Source |
|---|---|---|---|---|---|
| B1 | **Positional encoding** | Extra MLP inputs that say *where inside a grid cell* the texel is (paper: triangle waves repeating every 8×8 texels, 12 values) | Bilinear blending can't make detail smaller than a grid cell; the MLP could, if it knows the position. Same idea as M2's Fourier features | ~10 lines | paper |
| B2 | **Learned interpolation** | For the fine grid, give the MLP the **4 neighbouring codes side by side** (plus where the texel sits between them) instead of one bilinear blend | The MLP decides how to blend, so it can make sharp edges inside a cell. Lets the grids be coarser (paper: ¼ and ⅛ resolution) | ~15 lines; MLP input grows 4× for that grid | paper |
| B3 | **Activation and output** | GELU-like activation ("hardGELU") instead of ReLU, no sigmoid on the output | Smoother network; sigmoid squashes values near 0 and 1 (metalness is mostly 0 or 1) | 2 lines | paper |
| B4 | **Bigger MLP** | e.g. 3 hidden layers or 128 wide | More capacity in the decoder. Costs decode time per pixel in M7, so only if it clearly helps | a flag | ours |

### C. Quantization

| # | Technique | What it is | Why it might help | Cost | Source |
|---|---|---|---|---|---|
| C1 | **Fixed quantization range** | Fixed range per grid instead of the grid's min/max; clamp only in the backward pass | In `c8f4`'s fine grid, 98% of values used ~4 of the 16 levels at 4-bit because a few outliers stretched the range | ~5 lines | paper |
| C2 | **Per-channel range** | One scale/offset per channel instead of per grid | Channels may have very different ranges | ~5 lines, tiny metadata | ours |

### D. Loss

| # | Technique | What it is | Why it might help | Cost | Source |
|---|---|---|---|---|---|
| D1 | **Rebalance loss weights** | Tune the per-channel weights (normals ×2 now) | Roughness got *worse* than M3 in some configs while normals improved | a flag | ours |

### Out of scope here (later milestones)

- Mipmaps: the paper's latent pyramid and mip level as MLP input → **M5**
- Entropy coding the quantized grids for the file on disk → **M6** (see D10)
- Fast shader decode → **M7**
- Perceptual metric (FLIP) and judging in a real render → **M9**

## Steps

- [x] **0. Same-memory BC curve** (0a): `bc_curve.py`, D12. BC at 1024² (6 bpt) = 30.94 dB, 512² (1.5 bpt) = 27.76 dB. At the same memory every 4-bit M4 model already beats BC (`c8f4`: +1.3 dB with 25% less memory), except on roughness
- [x] **1. Cosine learning-rate decay** (A1): not kept, see table
- [x] **2. Freeze + fine-tune** (A2): not kept, see table
- [x] **3. Longer training** (A3): 20k kept (+0.52 dB); flat from ~14k, so 50k not needed
  - C2 (per-channel range) skipped after C1: with a fixed range every channel learns to fill [−1, 1] (3.6–3.9 of 4 bits of entropy each), and range sizes 0.5 / 1 / 2 differ by only 0.1–0.2 dB, about GPU run-to-run noise. A per-grid range (coarse 2, fine 1) is the only variant the data hints at; not tried
  - A6 (reduce-on-plateau + early stop) skipped: lowering the LR didn't help even in a long run (cosine at 20k), and early stopping only saves time, which a 2-minute run doesn't need
- [x] **4. Decide:** training levelled off (cosine, batch, sampling, fine-tune all within noise), so quantization and loss next: C1, then D1. B (model changes) left for later: they cost decode time in M7 and may interact with the M5 mip design
- [x] **5. Quantization and loss techniques**: C1 kept (D13), D1 roughness ×3 kept (D14)
- [x] **6. Re-run the sweep with the best recipe**, M4 vs M4b chart: `sweep_m4b.py`, `plot_m4b.py`, `results/Metal016/m4b/sweep/`. Every config gains except `full2` 8-bit (−0.34); best 4-bit `3lvl` 36.41 dB at 6.27 bpt
- [x] **7. Write-up:** ablation table (below), D12–D14, PROGRESS.md (answer to "training or capacity?"), README
  - Deferred, not tried: B1 positional encoding, B2 learned interpolation, B4 bigger MLP. They add decode cost per pixel and may interact with the M5 mip design; revisit after M7 measures runtime cost
  - Main config for M5–M6: `c8f4` 4-bit with this recipe; the final config is picked in M7 once decode cost is measured

## Ablation table (filled in as I go)

| Step | Change | PSNR (dB) | Gain vs previous best | Kept? |
|---|---|---|---|---|
| – | M4 `c8f4` 4-bit, noise only | 32.26 | – | – |
| 1 | Cosine LR decay, 5k steps | 32.08 | −0.18 | No: at 5k the model is still learning; cosine lowers the LR too early |
| 3 | Longer training: 20k steps, constant LR | **32.78** | **+0.52** | **Yes**. Curve flattens from ~14k (+0.06 dB over the last 6k steps) |
| 3 | 20k steps + cosine | 32.66 | −0.12 vs 20k constant | No: no gain even when the run is long enough |
| 5 | Batch 4× (1 << 18), 20k steps | 32.74 | −0.04 | No: same quality, 2.5× the training time. Gradient noise is not the limit |
| 2 | Freeze + fine-tune: last 5% (1k steps) MLP only on the rounded, frozen grids | 32.74 | −0.04 | No: 32.74 dB before the fine-tune (step 19k) and after (20k). The MLP already matches the rounded codes; the 4-bit loss is information lost in rounding, which the MLP can't recover |
| 5 | **Fixed quantization range [−1, 1]** (C1), grids clamped after every step, 20k steps | **34.68** | **+1.90** | **Yes**. Levels really used: 2.1–3.0 → 3.6–3.9 bits of entropy per 4-bit value. Same PSNR as M4's best (`3lvl` 8-bit, 34.70 dB) at 4.52 instead of 12.52 bpt |
| 5 | Range [−0.5, 0.5] | 34.46 | −0.22 vs [−1, 1] | No. Learns fastest at first, then flattens lower; more values stuck at the edges (fine grid 15% vs 9%) |
| 5 | Range [−2, 2] | 34.51 | −0.17 vs [−1, 1] | No (at 20k). Still rising at 20k: Adam moves a value ~0.01 per step, so wider levels take longer to cross; fine grid not spread yet (3.5–3.6 bits vs 3.9) |
| 5 | Range [−2, 2], 40k steps | 34.97 | −0.11 vs [−1, 1] 40k | No: the gain over 20k came from the extra steps, not the wider range |
| 5 | **Range [−1, 1], 40k steps** | **35.08** | **+0.40 vs 20k** | **Yes**. With C1 the model keeps improving past 20k (without C1 it was flat from ~14k); still +0.03 dB per 4k steps at 40k. Note: at step 20k this run logged 34.79 vs 34.68 in the 20k run with the same seed, so GPU non-determinism alone moves results by ~0.1 dB |
| 5 | Stratified sampling (one texel per 8×8 block), 20k steps | 32.76 | −0.02 | No: no faster start either (31.44 vs 31.50 dB at 1k). How texels are picked is not the limit; A4c (crops) skipped for the same reason |
| 5 | Loss weights all 1 (D1), range [−1, 1], 20k | 34.83 | +0.15 vs 34.68 | No: best PSNR all, but normals −0.87 dB (albedo +0.85, roughness +0.64, metalness +1.14) |
| 5 | Roughness weight 3 (D1), range [−1, 1], 20k | 34.70 | +0.02 | Trade-off: roughness +2.40, albedo −0.21, normal −0.05 |
| 5 | **Roughness weight 3, range [−1, 1], 40k** | **35.03** | −0.05 vs 35.08 | **Yes (D14)**: roughness 37.95 → 40.35 for albedo −0.32, others ≤ 0.11; final M4b recipe |
