# How AI was used in this project

This project was built with the help of an AI coding assistant (Claude Code). This page states which parts the assistant did and which parts I did myself, so readers can judge my own work accurately. It is updated at the end of every milestone.

## How the work is split

| Who | What |
|---|---|
| **Me** | Project goal and plan (roadmap, milestones), every design decision (see [DECISIONS.md](DECISIONS.md)), choosing materials, reading and questioning results, core pieces of code marked below, and the real-time runtime (C++ / HLSL, M7–M8) |
| **AI assistant** | Explaining concepts, proposing options with trade-offs, writing tooling code (scripts, file handling, tables, tests), checking my code, and drafting docs that I review |

Rules I followed:
- **Decisions are mine.** The assistant proposes options; I choose. Each choice is recorded with its reasons in DECISIONS.md.
- **No unmeasured claims.** Every quality or size number comes from a script in this repo that anyone can rerun.
- **I must be able to explain everything.** If I can't explain a part, it isn't done.

## Per milestone

### M0 — Repository setup
- **Me:** repo, Git LFS, Python environment, material research and final choice (Metal016, after comparing five candidates).
- **AI:** wrote DECISIONS.md entries from our discussion, measured map statistics to compare candidate materials, pinned `requirements.txt`.

### M1 — BC baseline
- **Me:** `rebuild_normal_z` (normal Z reconstruction) and `psnr` in `train/ntc/`; the BC explainer `docs/concepts/bc-compression.md` (AI filled in one sentence and reworded one; removed in M5); data inspection (channel layouts, NormalDX vs NormalGL, sRGB); interpreting the results; the decision to support multiple materials, each trained separately (D6).
- **AI:** `train/scripts/baseline.py` (texconv calls, size measurement, tables, crops), material config loader, SSIM and normal angle error metrics, tests, checking texconv's sRGB handling.

### M2 — Single-texture MLP
- **Me:** `fourier_features` (Fourier feature encoding) in `train/ntc/mlp.py`; the concept write-up `docs/concepts/spectral-bias.md` (I wrote the content myself, then used AI to restructure it, fix grammar and correct two explanations; removed in M5); reviewing the results.
- **AI:** the MLP model, `train/scripts/overfit.py` (training loop, logging, checkpoints), `train/scripts/compare_m2.py` (figures, table), tests, explaining spectral bias and the PyTorch idioms I needed.

### M3 — Latent grid + tiny decoder
- **Me:** the whole model in `train/ntc/latent.py` (`LatentGrid` with the bilinear lookup, `TinyMLP`, `NTCModel`, `weighted_l2`); in `train/scripts/train_ntc.py`, loading the training data, the two-learning-rate optimizer and the training step; the bpt calculation in `train/scripts/eval_ntc.py`; reading the results (best/worst channel, where the output is blurry).
- **AI:** explaining each step with worked examples before I wrote it, reviewing my code (it caught a wrong learning rate and a shape mismatch in my training step), the rest of `train_ntc.py` (settings, logging, saving), `train/scripts/eval_ntc.py` (per-channel metrics, BC comparison, crops), tests (`train/tests/test_latent.py`), writing the PROGRESS.md entry from my answers, explaining why the output is blurry (grid resolution), and drafting the new README with its comparison figure (`train/scripts/readme_figure.py`), which I reviewed.

### M4 — Multi-resolution latents + quantization
- **Me:** in `train/ntc/latent.py`: `grid_bpt`, `MultiResGrid`, the multi-grid `NTCModel`, `quantize`, `quantize_noise`, `quantize_ste` and the grid quantization modes; the noise → STE schedule in `train_ntc.py`; the fp16 round trip for grids and MLP in `eval_ntc.py`; choosing and running the experiments (one grid vs several, quantizing after training vs QAT, two seeds, the sweep settings); reading the results and the M4 findings in PROGRESS.md.
- **AI:** explaining each concept with worked examples before I wrote it (bpt formula, `nn.ModuleList`, `torch.cat`, rounding levels, why `round` has no gradient, noise injection, STE, `.detach()`), reviewing my code (it caught swapped arguments, a missing `.detach()`, noise added in the wrong units, and calling the previous function instead of replacing one line), measuring the grids' value range and entropy, the plumbing in `train_ntc.py` / `eval_ntc.py` (flags, logging, size breakdown), `train/scripts/sweep_m4.py` and `plot_m4.py` (sweep runner, chart, table), tests, drafting D10/D11 and the PROGRESS.md tables.

### M4b — Closing the gap (ablations)
- **Me:** choosing which experiments to run and in what order, running every training run and reading the results (including spotting that the range [−2, 2] run was still improving, which led to the 40k control runs); in `bc_curve.py`: `downscale`, `upsample` and `bits_per_texel`; in `train_ntc.py`: the cosine scheduler and its step, the freeze + fine-tune block, the clamp after each step; `quant_range` in `train/ntc/latent.py`; the idea for stratified sampling (block corners + a random offset per block); the decisions: box filter for BC (D12), loss weights (D14), deferring positional encoding and learned interpolation, `c8f4` as the main config for M5–M6.
- **AI:** finding and reading the NTC paper's results section, explaining each technique before I tried it (iso-storage vs iso-quality, warmup vs decay, stratified sampling, broadcasting, freeze + fine-tune, fixed quantization range and dead values), writing the stratified sampling code from my description, reviewing my code (it caught a bpt missing the ×8 bytes-to-bits, a fine-tune block without its `for` loop that set the mode on the wrong object, and a reversed `if` in `quant_range`; the last two would have run without any error), the plumbing (flags, `--loss-weights`, eval with a fixed range), measuring level usage and GPU memory per batch size, `sweep_m4b.py` and `plot_m4b.py`, the BC curve in `plot_m4.py`, tests, drafting D13/D14, the PROGRESS.md entries and this README update.

### M5 — Mipmaps
- **Me:** choosing the approach, the hybrid of a latent pyramid and the LOD as MLP input (D15), after comparing it with a full pyramid and the LOD input alone; in `train/ntc/mips.py`: `downsample_2x`, `normalize`, `mip_probs`, `lod_from_uv`; in `train/ntc/latent.py`: `latent_mip`, `level_of`, `level_sizes`, `MipPyramid.forward`, the LOD input in `NTCModel.forward`; in `train_ntc.py`: picking the mip and the training step; the decisions to train for 60k steps and keep the size instead of growing the pyramid, to skip the other configs, and to drop the concept docs.
- **AI:** explaining mipmaps, why the MLP's nonlinearity breaks averaging codes, and the pyramid and LOD options with pictures and worked examples; reading the NTC paper's mip section; the plumbing: sRGB and working layout, `build_mip_chain`, the `MipPyramid` setup, `pyramid_bpt`, `NTCModel(mips=...)`, the `--mips` flag and per-mip logging in `train_ntc.py`, `build_mips.py`, `bc_mips.py`, `eval_mips.py`, `render_plane.py` (camera, trilinear filtering, decoding per pixel), `LatentGrid.wrap` (after finding the seam at tile edges in the first render), tests; reviewing my code (it caught unpacking an array instead of its shape, `normalize` on the wrong axis and returning the length instead of the vector, a demo's random tensor copied into `latent_mip`, and a missing `[m]` in the training step); drafting D15/D16, the PROGRESS.md entry and the README update.
