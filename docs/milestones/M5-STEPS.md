# M5 — Step by step

Goal: the model also gives correct mip levels (the texture seen from far away), not only mip 0, with no obvious aliasing in a receding-plane render (see ROADMAP.md, M5).
Same way of working as M4: I write every line that carries the idea, Claude writes the plumbing (argparse, logging, eval, plots, tests). I try each step first; if I'm stuck, Claude shows a worked example and I type it.

## Concept in one picture

```
  TEXTURE MIPS (training targets)                LATENT PYRAMID (the compressed file)

  mips 9–11  (4² … 1²)       ·        ◄── F4   ·        8×1²   + 4×4²
  mips 7–8   (16², 8²)       ▪        ◄── F3   ▪        8×4²   + 4×16²
  mips 5–6   (64², 32²)      ■        ◄── F2   ■        8×16²  + 4×64²
  mips 3–4   (256², 128²)    ███      ◄── F1   ██       8×64²  + 4×256²
  mips 0–2   (2048² … 512²)  ████████ ◄── F0   ██████   8×256² + 4×1024²   (the M4b grids)

(uv, mip m) ─► level F = level_of(m) ─► F's coarse + fine grids at uv ─► 12 codes ─┐
                                        lod = m / 11 ──────────────────────────────┴─► MLP (13 → 64 → 64 → 7)
```

Mips can't come from averaging latent codes: the MLP is nonlinear, so decode(average of codes) ≠ average of decode(codes). Each distance gets its own trained grid pair instead, and the LOD input lets one pair serve 2 mips (D15).

Extra storage of the pyramid: +6.25% (F1) + 0.39% (F2) + ~0 = **+6.7%**, so `c8f4` goes from 4.52 to about **4.82 bpt**.

## Steps

- [x] **1. Target mip chain** (`train/ntc/mips.py`, `train/scripts/build_mips.py`)
  `downsample_2x` (2×2 average with `reshape` + `mean`), `normalize`; albedo averaged in linear space, normals renormalized at every level.
  *Understand:* why averaging sRGB values directly makes mips too dark, and why an averaged normal is shorter than 1.
- [x] **2. Naive baseline** (`train/scripts/eval_mips.py`)
  Average the M4b `c8f4` grids into mips, decode with the M4b MLP, PSNR per mip against the target chain.
  *Understand:* "filtering latents ≠ filtering outputs", as a number.
  Result: 12–29 dB below "decoded, then averaged" at mips 1–8, and the gap grows as the mip gets smaller. Metalness stays black/white instead of turning grey (35 → 18 dB by mip 8). `results/Metal016/m5/naive/`
- [x] **3. BC per mip** (`train/scripts/bc_mips.py`)
  Compress each target mip with texconv, PSNR per mip.
  *Understand:* what the hybrid has to beat at each distance.
  Result: 46.1 dB at mip 0 (same as the baseline), slowly down to 41.7 dB at mip 6: smaller mips have more detail per texel, which is harder for 4×4 blocks. The whole BC chain is 16 MiB = 32 bpt (24 bpt × 4/3). `results/Metal016/m5/bc_mips/`
- [x] **4. Pyramid levels** (`train/ntc/latent.py`)
  `MipPyramid`: one `MultiResGrid` per level, each 4× smaller per side; `level_of(m)`; bpt including the pyramid.
  *Understand:* where the +6.7% comes from, and why every level after F0 has the same codes-per-texel ratio.
- [x] **5. LOD input** (`train/ntc/latent.py`)
  `NTCModel.forward(uv, mip)`: pick the level, append `m / 11` to the codes; MLP input 12 → 13.
  *Understand:* how one level can serve 2 mips.
- [x] **6. Mip sampling in training** (`train/scripts/train_ntc.py`)
  Each step picks a mip `m` (in proportion to its area, plus 5% uniform) and trains on target mip `m`.
  *Understand:* why area-proportional sampling alone would starve the small mips.
- [x] **7. Train + per-mip table**
  `c8f4` 4-bit, M4b recipe (40k steps, range [−1, 1], roughness ×3); naive vs hybrid vs BC, mips 0–8.
  *Understand:* did mip 0 lose quality compared with M4b (34.99 dB)?
  Result (`results/Metal016/m5/c8f4_q4/`, 4.82 bpt, 402 s): hybrid beats naive by 6–13 dB at mips 1–8, and metalness turns grey at a distance like the target. Mip 0: 34.46 dB, **−0.53** vs M4b (mip 0 gets ~72% of the steps now). Against full BC (32 bpt with mips): behind at most mips, level at mips 4 and 6. Mips 1–2 (F0's extra mips) are furthest below the upper bound (−2.8 and −6.3 dB). Small mips (7–8) move ±2 dB between checkpoints, so one run's numbers there are noisy
  60k steps (`results/Metal016/m5/c8f4_q4_60k/`, 544 s): mip 0 34.55 (+0.09, within noise; still −0.44 vs M4b, though mip 0 now gets ~43k steps, more than M4b's 40k). So the mip-0 drop is not too few steps but sharing: F0 and the MLP also serve mips 1–2. Mips 1–4 gain +0.3 to +1.1 dB; mips 7–8 gain +3 to +5 but swing ±2 dB between checkpoints. Now ahead of full BC at mips 4 (+1.2) and 6 (+0.5)
  **Chosen M5 model: `c8f4_q4_60k`** (4.82 bpt). Not tried: F0 serving only mips 0–1 (~+25% storage instead of +6.7%), to keep the size
- [x] **8. Receding-plane render** (`train/scripts/render_plane.py`)
  A plane at a grazing angle, a mip picked per pixel; reference / BC / naive / hybrid side by side.
  *Understand:* how the GPU picks the LOD from how fast the UV changes across the screen, and what aliasing looks like.
  Result (`results/Metal016/m5/render/`, hybrid = `c8f4_q4_60k`): no mips sparkles near the horizon; reference, BC and hybrid are smooth; naive is streaky with metalness too white. Hybrid flaw: faint horizontal streaks in the last ~20 rows (mips 9–11, F4's 1² + 4² grids, the least trained). Found while testing: the latent grids clamped at tile edges (seam, stripes); `LatentGrid.wrap` samples them with wrap addressing, like a GPU sampler, for rendering (training unchanged)
- [ ] ~~**9. (optional) Other configs + chart**~~ skipped
  `c8f2` and `3lvl` with the pyramid. Skipped: the M5 model is `c8f4` at 4.82 bpt, and the final config is picked in M7 once decode cost is measured.
- [x] **10. Tests + write-up**
  pytest (63 tests), per-mip table, PROGRESS.md, D15 numbers, D16 (wrap at tile edges), README, AI-USAGE.md.

## Per-mip table (filled in as I go)

PSNR all channels (dB). "Decoded, then averaged" = M4b decoded at mip 0, then averaged: the right answer for that model, but 4^m decodes per pixel (upper bound).

| Mip | Size | BC | Decoded, then averaged | Naive (M4b grids averaged) | Hybrid 40k | Hybrid 60k |
|---|---|---|---|---|---|---|
| 0 | 2048² | 46.10 | 34.99 | 34.99 | 34.46 | 34.55 |
| 1 | 1024² | 44.84 | 40.47 | 26.59 | 37.69 | 38.01 |
| 2 | 512² | 43.78 | 44.72 | 31.97 | 38.45 | 38.85 |
| 3 | 256² | 42.90 | 48.43 | 29.88 | 40.86 | 41.63 |
| 4 | 128² | 42.31 | 51.52 | 31.51 | 42.36 | 43.47 |
| 5 | 64² | 41.76 | 53.72 | 30.71 | 39.28 | 39.43 |
| 6 | 32² | 41.70 | 55.14 | 29.45 | 42.10 | 42.18 |
| 7 | 16² | 42.96 | 55.43 | 28.14 | 37.55 | 40.51 |
| 8 | 8² | 46.49 | 55.61 | 26.31 | 39.23 | 44.05 |
