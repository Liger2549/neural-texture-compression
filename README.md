# Neural Texture Compression

Compressing PBR materials into learned latent grids + a tiny MLP, decoded in real time on the GPU, compared against traditional BC compression.

![Reference vs BC vs neural compression](docs/images/comparison.png)

**Status:** work in progress. One model stores all 7 channels of a material in **4.5–6.3 bits per texel at 35–36.4 dB PSNR**. To fit in that memory, BC has to drop to 1024² (6 bpt) and gets 30.9 dB, so the neural version is **4–5.5 dB better at the same or smaller size**. Full-resolution BC is still sharper (46.1 dB) but needs 24 bpt, 4–5× more. With a small pyramid of extra grids (+6.7%, 4.8 bpt) the same model also gives correct mipmaps for distant surfaces (M5). See [results](#results-so-far). Next: an export format (M6), then a real-time GPU decoder (M7).

## How it works

```
         ┌─ coarse grid (256², 8 ch) ─► 8 numbers ─┐   big shapes
UV ──────┤                                           ├─ concat ─► 12 numbers ─► tiny MLP (12 → 64 → 64 → 7) ─► 7 channels
         └─ fine grid (1024², 4 ch)  ─► 4 numbers ─┘   small detail

each latent stored as a 4-bit integer on 16 evenly spaced levels in [−1, 1]
```

- **Per-material overfitting.** Each material gets its own model, trained only on that material. Gradient descent is the encoder; the trained parameters *are* the compressed file.
- **Latent grids + shared decoder.** The detail lives in learnable grids of codes at several resolutions, sampled bilinearly like GPU textures. A coarse grid gives many numbers per texel cheaply; a fine grid gives resolution with few numbers. One tiny MLP (about 5,400 params) shared by every texel turns the codes into albedo RGB, normal XY, roughness and metalness at once.
- **Quantization-aware training.** The grids are stored as 4-bit integers. During training the grids get ±½ step of random noise (a stand-in for rounding that still has a gradient), so the model learns codes that survive the final rounding. The levels span a **fixed range [−1, 1]**, and the grids are clamped into it after every step; the noise then pushes the values to spread over all 16 levels.
- **Training.** 40,000 steps of 65,536 random texels, per-channel weighted L2 loss (normals ×2, roughness ×3), Adam with a higher learning rate for the grid than for the MLP. About 4 minutes per material on a laptop GPU.
- **Mipmaps.** Far away, a pixel needs the *average* of many texels, but averaging latent codes doesn't give that: the MLP is nonlinear, so decode(average of codes) ≠ average of decodes. Instead the model stores a pyramid of smaller grid pairs, each 4× smaller per side and serving about 2 mip levels, and the MLP gets the mip level as one extra input. Each training step picks one mip of the target mip chain.
- **Random access.** Every texel decodes on its own, so the decoder can run per pixel in a shader.

## Results so far

Metal016 (2048², 7 channels), RTX 3070 Laptop GPU. Full tables: [BC baseline](results/Metal016/baseline.md), [BC at the same memory](results/Metal016/bc_curve/bc_curve.md), [M2](results/Metal016/m2/m2.md), [M3](results/Metal016/m3/base/eval.md), [M4 sweep](results/Metal016/m4/sweep/sweep.md), [M4b sweep](results/Metal016/m4b/sweep/sweep.md), [M5 mips](results/Metal016/m5/c8f4_q4_60k/eval_mips.md).

### Mipmaps (M5)

`c8f4` with the mip pyramid, 4.82 bpt. PSNR over all channels against the target mip chain (albedo averaged in linear space, normals renormalized):

| Mip | Size | Hybrid: pyramid + mip level input | Naive: M4b grids averaged into mips | BC with all mips (32 bpt) |
|---|---|---|---|---|
| 0 | 2048² | 34.55 | 34.99 | 46.10 |
| 1 | 1024² | **38.01** | 26.59 | 44.84 |
| 2 | 512² | **38.85** | 31.97 | 43.78 |
| 3 | 256² | **41.63** | 29.88 | 42.90 |
| 4 | 128² | **43.47** | 31.51 | 42.31 |
| 6 | 32² | **42.18** | 29.45 | 41.70 |
| 8 | 8² | **44.05** | 26.31 | 46.49 |

- **Averaging the codes fails, and gets worse with distance** (naive, 26–32 dB). Metalness stays black and white instead of turning grey, because the MLP's output sigmoid pushes an averaged code back to 0 or 1.
- **The pyramid fixes it for +6.7% storage**: 7–18 dB better than naive at every mip from 1 to 8, ahead of full BC at mips 4 and 6 with 6.6× less memory.
- **Mip 0 costs 0.44 dB** compared with M4b. Training longer doesn't help (60k steps, more mip-0 steps than M4b had), so it's the price of the top grids also serving mips 1–2.

Receding floor, far band enlarged 3× (metalness): reference, no mips (aliasing), BC, naive, hybrid.

![Receding-plane render, far band](results/Metal016/m5/render/far_metalness.png)

### Quality vs size (M4b)

![Quality vs bits per texel: M4 vs M4b vs BC](results/Metal016/m4b/sweep/rd_chart.png)

The dashed line is BC stored at a lower resolution and stretched back to 2048², the way a game fits textures into less memory. Every 4-bit multi-grid model (up to 6.3 bpt) sits above it; the single-grid `full2` (8 bpt) does not. Between 6 and 24 bpt the line only joins the two real BC sizes, 1024² and 2048².

| Model, 4-bit | Grids (channels × size²) | Size, all 7 channels | PSNR, all channels | BC with about the same memory |
|---|---|---|---|---|
| `c8f2` | 8 × 256² + 2 × 1024² | 2.52 bpt | 32.84 dB | 512²: 1.5 bpt, 27.76 dB |
| `c8f4` | 8 × 256² + 4 × 1024² | 4.52 bpt | 34.99 dB | 1024²: 6 bpt, 30.94 dB |
| `3lvl` | 16 × 128² + 8 × 512² + 4 × 1024² | 6.27 bpt | **36.41 dB** | 1024²: 6 bpt, 30.94 dB |
| BC, full resolution | BC7 + BC5 + 2 × BC4 | 24 bpt | 46.1 dB | |

`3lvl` beats BC at 1024² on every map, roughness included (41.96 vs 41.58 dB).

### What closed the gap (M4b ablations)

Each change was tested alone on `c8f4` 4-bit and kept only if it beat the run-to-run noise (0.16 dB). Full table: [M4B-STEPS.md](docs/milestones/M4B-STEPS.md).

| Change | PSNR (dB) | Kept? |
|---|---|---|
| M4 starting point (5k steps) | 32.26 | |
| 20k steps | 32.78 | yes |
| cosine LR decay · 4× batch · stratified sampling · freeze + fine-tune MLP | 32.66–32.76 | no |
| **fixed quantization range [−1, 1]** | **34.68** | **yes (+1.9)** |
| 40k steps | 35.08 | yes |
| roughness loss weight ×3 | 35.03 | yes (roughness +2.4 dB) |

The gap was not training and not model size: with each grid's own min/max as the range, a few outliers stretched it so far that the 4-bit grids carried about 2 bits of information per value. A fixed range brings that to 3.6–3.9 bits ([D13](docs/DECISIONS.md)). Spending bits on more grid also beats spending them on more bits per value: `3lvl` 4-bit (6.3 bpt, 36.4 dB) beats `c8f4` 8-bit (9.0 bpt, 35.4 dB).

### Quality vs size (M4, before the ablations)

[M4 chart](results/Metal016/m4/sweep/rd_chart.png), 5,000 steps per model:

| Model | Grids (channels × size²) | Size, all 7 channels | PSNR, all channels |
|---|---|---|---|
| BC (BC7 + BC5 + 2 × BC4) | | 24 bpt | 46.1 dB |
| M3: one grid, fp16 | 8 × 512² | 8.02 bpt | 31.57 dB |
| M4 `c8f2`, 4-bit QAT | 8 × 256² + 2 × 1024² | 2.52 bpt | 31.42 dB |
| M4 `c8f4`, 4-bit QAT | 8 × 256² + 4 × 1024² | 4.52 bpt | 32.26 dB |
| M4 `3lvl`, 4-bit QAT | 16 × 128² + 8 × 512² + 4 × 1024² | 6.27 bpt | 32.83 dB |
| M4 `3lvl`, 8-bit | same | 12.52 bpt | 34.70 dB |

- Multi-resolution + 4-bit QAT reaches M3's quality at **a third of the size** (2.5 vs 8 bpt).
- 8-bit quantization is free (within 0.05 dB of fp16); 4-bit needs quantization-aware training.
- Against full-resolution BC the best M4 model was 11 dB behind (34.7 dB at 12.5 bpt); M4b found why (above).

### M3 per map

| Map | BC: PSNR (dB) | Neural M3: PSNR (dB) |
|---|---|---|
| albedo | 47.82 | 31.02 |
| normal | 47.01 (0.54° angle error) | 30.96 (3.31°) |
| roughness | 52.18 | 38.20 |
| metalness | 41.08 | 31.79 |
| **Size, all 7 channels** | **24 bpt** | **8.02 bpt** (fp16) |

How the model got here (albedo):

| Step | Model | Albedo PSNR (dB) |
|---|---|---|
| M2 | one MLP, UV → colour | 22.31 |
| M2 | + Fourier features | 25.91 |
| M3 | latent grid + tiny MLP, all 7 channels | 31.02 |

M2 used a 10× smaller budget (about 0.8 bpt for albedo only), so the M2 → M3 jump is not like for like. M2 showed that a single MLP can't memorise fine detail (spectral bias); M3 moves the detail into the grid.

**Where it fails:** fine detail is still softer than full-resolution BC (36 vs 46 dB). Configs with a single grid gain the least from the M4b recipe, and `full2` (2 numbers per texel for 7 channels) stays weak on metalness. With mipmaps, mip 0 is 0.44 dB below the mip-0-only model, and the smallest mips (9–11, the least trained level) show faint streaks at the horizon. Not measured yet: the decode cost per pixel in a shader (M7), the price paid for the memory saved.

## Milestones
- [X] M0 Repository setup
- [X] M1 BC baseline
- [X] M2 Single-texture MLP
- [X] M3 Latent grid + tiny decoder ([step plan](docs/milestones/M3-STEPS.md))
- [X] M4 Multi-resolution + quantization ([step plan](docs/milestones/M4-STEPS.md))
- [X] M4b Closing the gap: ablations from the NTC paper ([step plan + ablation table](docs/milestones/M4B-STEPS.md))
- [X] M5 Mipmaps ([step plan + per-mip table](docs/milestones/M5-STEPS.md))
- [ ] M6 Export format + reference decoder
- [ ] M7 Real-time GPU decoder
- [ ] M8 Fallback mode + auto selection
- [ ] M9 Measurement + write-up

## Run it yourself

Windows, Python 3.13, NVIDIA GPU recommended (CPU works but is slow). Textures are stored with Git LFS.

```
git lfs pull
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python.exe train/scripts/baseline.py --material train/configs/materials/Metal016.json
.venv\Scripts\python.exe train/scripts/train_ntc.py
.venv\Scripts\python.exe train/scripts/eval_ntc.py

# M4: two grids, 4-bit quantization-aware training (noise only), then the full sweep + chart
.venv\Scripts\python.exe train/scripts/train_ntc.py --run c8f4_q4 --channels 8 4 --sizes 256 1024 --grid-bits 4
.venv\Scripts\python.exe train/scripts/eval_ntc.py --run c8f4_q4
.venv\Scripts\python.exe train/scripts/sweep_m4.py
.venv\Scripts\python.exe train/scripts/plot_m4.py

# M4b: BC at the same memory, one model with the M4b recipe, then the sweep + M4 vs M4b chart (~1 hour)
.venv\Scripts\python.exe train/scripts/bc_curve.py --material train/configs/materials/Metal016.json
.venv\Scripts\python.exe train/scripts/train_ntc.py --milestone m4b --run c8f4_q4 --channels 8 4 --sizes 256 1024 --grid-bits 4 --steps 40000 --grid-range 1 --loss-weights roughness=3
.venv\Scripts\python.exe train/scripts/eval_ntc.py --milestone m4b --run c8f4_q4
.venv\Scripts\python.exe train/scripts/sweep_m4b.py
.venv\Scripts\python.exe train/scripts/plot_m4b.py

# M5: target mip chain, BC per mip, the mip pyramid model (~10 min), per-mip table, receding-plane render
.venv\Scripts\python.exe train/scripts/build_mips.py
.venv\Scripts\python.exe train/scripts/bc_mips.py
.venv\Scripts\python.exe train/scripts/eval_mips.py
.venv\Scripts\python.exe train/scripts/train_ntc.py --milestone m5 --run c8f4_q4_60k --mips --channels 8 4 --sizes 256 1024 --grid-bits 4 --grid-range 1 --steps 60000 --loss-weights roughness=3 --seed 42
.venv\Scripts\python.exe train/scripts/eval_mips.py --milestone m5 --run c8f4_q4_60k
.venv\Scripts\python.exe train/scripts/render_plane.py
.venv\Scripts\python.exe -m pytest train/tests
```

The BC baseline needs `texconv.exe` from [DirectXTex](https://github.com/microsoft/DirectXTex/releases) in `tools/`.

## Docs

- [ROADMAP.md](docs/ROADMAP.md): goals, milestones, acceptance criteria
- [DECISIONS.md](docs/DECISIONS.md): design decisions and why
- [PROGRESS.md](docs/PROGRESS.md): what was done and measured, per milestone
- [milestones/](docs/milestones/): step-by-step plan and results per milestone

## AI assistance
This project is built with help from an AI coding assistant. What I did vs. what the assistant did is listed per milestone in [docs/AI-USAGE.md](docs/AI-USAGE.md).

## Credits

- Material: [Metal016](https://ambientcg.com/view?id=Metal016) from ambientCG (CC0)
- Technique: Vaidyanathan et al., [*Random-Access Neural Compression of Material Textures*](https://research.nvidia.com/labs/rtr/neural_texture_compression/), SIGGRAPH 2023
- BC compression: Microsoft [DirectXTex](https://github.com/microsoft/DirectXTex) (texconv)
