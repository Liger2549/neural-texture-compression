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

- [ ] **0. Same-memory BC curve** (0a)
- [ ] **1. Cosine learning-rate decay** (A1)
- [ ] **2. Freeze + fine-tune** (A2)
- [ ] **3. Longer training** (A3): 20k, then 50k steps if it keeps improving
- [ ] **4. Decide:** still levelling off? → go on to B1, B2, C1 (most likely to help first). Otherwise → straight to step 6
- [ ] **5. Model and quantization techniques**, one at a time, in the order picked in step 4
- [ ] **6. Re-run the sweep with the best recipe**, M4 vs M4b chart
- [ ] **7. Write-up:** ablation table, DECISIONS.md entry per technique kept or dropped, PROGRESS.md, answer "training or capacity?"

## Ablation table (filled in as I go)

| Step | Change | PSNR (dB) | Gain vs previous best | Kept? |
|---|---|---|---|---|
| – | M4 `c8f4` 4-bit, noise only | 32.26 | – | – |
