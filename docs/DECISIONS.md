# Design Decisions

Each entry records what was decided, why, and what else was considered. Newest at the bottom.
Status: **Accepted** (in effect), **Open** (needs a choice), or **Superseded** (replaced by a later entry).

---

## D1 — Store binary assets with Git LFS

**Date:** 2026-09-28 · **Milestone:** M0 · **Status:** Accepted

**Decision:** Track `*.png *.jpg *.exr *.dds *.bin *.ntex` with Git LFS (see `.gitattributes`). LFS was set up before any image was added, so no binary ever lands in normal Git history.

**Why:** One 2K PBR material is tens of MB, and every experiment adds comparison images and exported files. In plain Git these would bloat the repo permanently, because deleted files stay in history.

**Alternatives considered:**
- *Plain Git:* simplest, but the repo grows with every image and can't shrink without rewriting history.
- *Don't commit assets; add a download script:* keeps the repo small, but the exact source files aren't versioned and ambientCG URLs could change, so results would stop being reproducible.

**Consequences:** Cloning needs `git lfs install`. GitHub's free LFS quota (storage and bandwidth) is limited, so keep large temporary outputs in `results/tmp/` (gitignored).

---

## D2 — Python 3.13 with PyTorch CUDA 13.0 wheels

**Date:** 2026-09-28 · **Milestone:** M0 · **Status:** Accepted

**Decision:** Use Python 3.13 and PyTorch 2.14.0 built for CUDA 13.0, installed from the PyTorch wheel index (`--extra-index-url https://download.pytorch.org/whl/cu130` in `requirements.txt`). Training runs on the RTX 3070 Laptop GPU (8 GB).

**Why:** It is a current PyTorch build with CUDA wheels for this GPU, and GPU training was confirmed working. The default PyPI index can install a CPU-only build on Windows, so the CUDA index is pinned in `requirements.txt`.

**Alternatives considered:**
- *Python 3.11/3.12:* the roadmap minimum is 3.11 and older versions have wider library support, but there was no need, since everything needed for M0 works on 3.13.
- *CPU-only PyTorch:* works everywhere but is far too slow for training runs in M3–M5. It is kept only as a fallback for small tests.

**Consequences:** Some optional packages (OpenEXR, NVIDIA FLIP) may not ship 3.13 wheels yet. Check before adding them. 8 GB of VRAM limits batch size and grid resolution, so keep that in mind for the sweeps in M4.

---

## D3 — Defer the runtime graphics API choice until after M6

**Date:** 2026-09-28 · **Milestone:** M0 · **Status:** Accepted

**Decision:** M0–M6 (training, quantization, export format, Python reference decoder) must not depend on DirectX 12 or Vulkan. The API is chosen at the checkpoint after M6 and recorded here as a new entry.

**Why:** The best choice depends on things not known yet: whether this can double as the Computer Graphics course project (which would favor Vulkan), the course deadline, and which existing code is the better base (the class Vulkan code or the personal DX12 engine). None of the work before M7 needs the API, so choosing early would only lock in a guess.

**Alternatives considered:**
- *Commit to DX12 now:* existing engine code, the AAA PC standard, and upcoming DirectX support for neural texture compression. Rejected for now because it could rule out using this as the course project.
- *Commit to Vulkan now:* matches the course, but it's too early to know if the course project allows this topic.

**Consequences:** The `.ntex` format and decoder math must stay API-neutral. Latents are stored as ordinary texture data, and weights are stored as plain fp16 arrays.

---

## D4 — Write shaders in HLSL, compiled with DXC

**Date:** 2026-09-28 · **Milestone:** M0 (plan) · **Status:** Accepted

**Decision:** Write the decoder and material shaders in HLSL and compile them with DXC: to DXIL for DX12 and to SPIR-V for Vulkan.

**Why:** A single shader source works with either API, so D3 doesn't force a shader rewrite, and a later port (a stretch goal) stays cheap. HLSL also supports native 16-bit types (`min16float` / `float16_t`) for the MLP.

**Alternatives considered:**
- *GLSL:* the natural choice for Vulkan, but it would mean a second shader source if DX12 is chosen. **Recheck at the API checkpoint** if the course requires GLSL.
- *Slang:* compiles to both targets and supports automatic differentiation, but it is one more tool to learn and the project doesn't need what it adds.

---

## D5 — Material: Metal016, 7 channels, NormalDX

**Date:** 2026-09-28 · **Milestone:** M0 → used from M1 · **Status:** Accepted

**Decision:**
- **Material:** `assets/Metal016_2K-PNG/` (ambientCG Metal016, 2K PNG, CC0).
- **Channel layout (7 channels):**

| # | Channel | Source map | Space | BC baseline format |
|---|---|---|---|---|
| 0–2 | Albedo RGB | `_Color.png` | sRGB-encoded (linear vs sRGB for training decided in M3) | BC7 |
| 3–4 | Normal XY | `_NormalDX.png` | [0,1] → [-1,1]; Z reconstructed | BC5 |
| 5 | Roughness | `_Roughness.png` | linear | BC4 |
| 6 | Metalness | `_Metalness.png` | linear | BC4 |

- **No AO channel.** Metal016 has no AO map.
- **Normal convention:** DirectX (Y down, `NormalDX`). `NormalGL` is not used.
- `_Displacement.png` is not used (it isn't part of the shaded material in this project).

**Why:**
- Metal016 is worn metal with non-metal patches, so its channels vary *together*: about 12% of texels are non-metal (metalness ≤ 127), 22% are transitions (metalness between 25 and 230), metalness vs roughness r = 0.45, and metalness vs color luminance r = 0.24. This cross-channel structure is what NTC exploits and per-texture BC can't, so it makes the comparison meaningful.
- No AO rather than a constant fake AO channel: a constant channel still costs BC a full BC4 texture (4 bpt) but costs NTC almost nothing, which would unfairly favor NTC.
- NormalDX matches the DirectX-style convention used by many engines (e.g. Unreal). The shader language and graphics API don't decide the Y direction; the tangent-space setup and UV convention do. If the runtime's tangent-space convention differs (expects Y-up), flip Y at load time. Don't switch the source map.

**Metal016 map statistics** (2048², 8-bit unless noted):

| Map | Range | Mean | Std dev |
|---|---|---|---|
| Color (RGB) | 78–255 | 220.0 | 22.2 |
| Metalness | 0–255 | 219.3 | 69.0 |
| Roughness | 72–241 | 128.9 | 24.2 |
| Displacement (16-bit) | 0–65535 | 14825 | 9829 |

**Alternatives considered:**

| Material | Color | Normal | Roughness | Metalness | AO | Why not |
|---|---|---|---|---|---|---|
| Ground054 | ✓ | ✓ | ✓ | – | ✓ | No metalness |
| Ground068 | ✓ | ✓ | ✓ | – | ✓ | No metalness |
| Marble016 | ✓ | ✓ | ✓ | – | – | No metalness or AO |
| Metal055A | ✓ | ✓ | ✓ | ✓ | – | Metalness nearly constant (mean 254.7, std 2.7), color flat (std 8.9); little cross-channel structure |

- *8 channels with a constant AO = 1.0:* keeps the roadmap's original layout but adds a fake channel that skews bpt comparisons (see above).
- *Look for a metal material that also has AO:* possible, but Metal016 already shows the property that matters. Missing AO doesn't weaken the comparison.

**Consequences:** The roadmap's 8-channel layout becomes 7 channels (M1 baseline, M3 decoder outputs). BC baseline total is BC7 + BC5 + 2 × BC4 = 8 + 8 + 4 + 4 = 24 bpt before mips. The other candidates were deleted before the first commit so they never enter Git LFS. They can be downloaded again from ambientCG when more materials are added (see D6).

---

## D6 — Multiple materials, each trained separately, combined in one scene

**Date:** 2026-09-29 · **Milestone:** M1 (affects M1, M6, M7, M9) · **Status:** Accepted

**Decision:** The project compresses 3–4 materials instead of one. Each material is trained on its own, with its own latent grids and decoder, and has its own channel layout. The M7 runtime shows them together in one scene.

- Development and tuning happen on **Metal016** only (D5). The other materials are added around M6, once the pipeline works end to end.
- Each material is described by a **config file** (`train/configs/materials/<name>.json`): folder, source map per channel, channel counts, color space, BC baseline format. No code hard-codes a channel count or layout.
- Pick the extra materials to have **different channel sets** (e.g. one with AO, one without metalness), so the per-material layout is actually exercised.

**Why:**
- This is how NTC is used in real games: every material (texture set) is compressed separately with its own decoder. A scene with several materials is closer to a shipping game than one sphere.
- Results on several materials show the method works in general, not just on one lucky material.
- Making the layout config-driven costs little now and avoids a rewrite later.

**Alternatives considered:**
- *One material only (original plan):* simplest, but a weaker demo and a weaker results claim. "Multiple materials" was a stretch goal.
- *Fixed 8-channel layout for all materials:* simple code, but missing maps need fake constant channels, which skews bpt comparisons (see D5), and it breaks on materials with other maps (opacity, emissive).
- *One shared decoder for all materials:* a research question (quality vs savings). It stays a stretch goal.

**Consequences:** Scripts take a `--material <config>` argument. Results are stored in `results/<material>/`. The `.ntex` header must record the channel layout (already planned in M6). The M7 shader needs a variant (or a max size) per output channel count. Training time grows with the number of materials, so keep it at 3–4.

---

## D7 — How the BC baseline is measured

**Date:** 2026-09-29 · **Milestone:** M1 · **Status:** Accepted

**Decision:**
- **Albedo metrics are computed on sRGB-encoded values** (the 0–255 numbers stored in the file). All other maps are linear data and measured as stored.
- **texconv runs with `-srgb` for sRGB channels**, on both encode and decode. Tested: with `-srgb` an uncompressed round trip is bit-exact; without it texconv applies a color conversion that shifts values (mean bias +0.12/255) before compression even starts.
- **texconv default quality settings** for all formats (no `-bc x` maximum-quality BC7 mode).
- **Size = DDS file size minus the DDS header(s)**, i.e. the bytes the GPU stores. bpt is reported without and with the full mip chain.
- **Normals get an extra metric:** mean angle error in degrees between the rebuilt (and normalized) normals, because PSNR on XY doesn't say how wrong the lighting will be.

**Why:** These choices make the baseline fair and repeatable. sRGB-encoded values are what the file stores and what BC compresses, so it's the natural space to compare in. Whether training uses linear or sRGB albedo is a separate M3 decision; linear metrics can be added then.

**Alternatives considered:**
- *Albedo metrics in linear space:* closer to what lighting uses, but not what BC was optimized for. Revisit in M3.
- *Maximum BC7 quality (`-bc x`):* a stronger baseline, but much slower. Worth a quick A/B later to see if it changes the albedo row; if it does, use the stronger one so NTC isn't compared against a weak baseline.
- *Theoretical sizes from the format spec:* same numbers for these formats, but measuring the real file catches mistakes (wrong format, missing mips).

---

## D8 — M2 experiment setup (coordinate MLP)

**Date:** 2026-10-04 · **Milestone:** M2 · **Status:** Accepted

**Decision:**
- **Add `matplotlib`** (pinned in `requirements.txt`) for the PSNR-over-steps plot and the side-by-side figure.
- **Fourier features use log-spaced frequencies** `2^k·π`, k = 0 … 9 (10 frequencies). The highest one has a period of 4 texels on a 2048 texture, about the finest detail it can show.
- **Albedo is trained and measured in sRGB-encoded values**, the same space as the BC baseline (D7). This is for M2 only; the linear vs sRGB training choice is still open for M3.
- **Decoded output is rounded to 8 bits before measuring**, so PSNR is compared on the same footing as the decoded BC textures.
- Same network for both runs (4 hidden layers × 256, ReLU, sigmoid output, Adam lr 1e-3, 5000 steps × 65,536 random texels), so the only difference is the input encoding.

**Why:** M2 is a learning experiment, and a plot shows spectral bias far better than a table. Log-spaced frequencies are the simplest encoding that covers every scale from the whole texture down to a few texels.

**Alternatives considered:**
- *No new dependency (CSV + markdown table only):* lighter, but no curve for the write-up or README.
- *Random Gaussian frequencies (Tancik et al. 2020):* similar quality in their results, but adds a tuning knob (the scale) and is harder to explain. Not needed here, since M3 replaces positional encoding with latent grids.
- *More frequencies:* would target detail finer than one texel, which doesn't exist in the image.

---

## D10 — Latent quantization: range and bit depths

**Date:** 2026-10-24 · **Milestone:** M4 · **Status:** Range superseded by D13 (M4b); bit depths and quantize-before-sampling still apply

**Decision:**
- **One scale/offset per grid, from the grid's own min and max.** `2**bits` evenly spaced levels between min and max; stored as one fp16 min + one fp16 step per grid (counted in the size).
- **Grid bit depths 4 and 8** (16 = fp16, no quantization). MLP weights stay fp16.
- **Quantize the grid before sampling**, so training sees the same bilinear blend of quantized codes that a GPU sampler would produce.

**Why:** min/max is the simplest range that never clips a value, and it needs no tuning. Measured on `c8f4`: quantizing after training costs nothing at 8-bit (−0.02 dB) but 3.7 dB at 4-bit, so 4-bit needs quantization-aware training (D11).

**Alternatives considered:**
- *Fixed range (e.g. [−1, 1]) with clamping:* uses the levels better when a few outliers stretch the range (in `c8f4`'s fine grid, 98% of values use about 4 of the 16 levels at 4-bit), but needs a tuned range and clips values. Worth trying if 4-bit quality matters more later.
- *Per-channel scale/offset:* better fit per channel, slightly more metadata. Not tried.
- *Entropy coding (Huffman, zstd) of the quantized values:* the 4-bit fine grid has an entropy of only 1.7 bits/value, so it would shrink the file on disk, but variable-length codes break random access, so it can't shrink VRAM. A possible addition to the M6 export format.

---

## D11 — Quantization-aware training: noise only

**Date:** 2026-10-25 · **Milestone:** M4 · **Status:** Accepted

**Decision:** Train quantized grids with **uniform noise of ±½ step** for the whole run (`--ste-from 1.0`) instead of switching to the straight-through estimator (STE) for the last 30%. Keep the STE option as a flag. Default: `--ste-from 1.0`.

**Why:** Measured, not assumed. On `c8f4` 4-bit, noise only beat noise → STE by 0.08 dB with two different seeds. In the M4 sweep (6 configs × 4/8-bit, seed 42), noise only was equal or better everywhere (within 0.2 dB), and 0.8 dB better on `full2` 4-bit. STE-only was the worst. The PSNR curves show why: with STE, values near a rounding boundary flip back and forth, and the quality stops improving. NVIDIA's NTC paper (Vaidyanathan et al. 2023) also trains with noise and no STE; at the end it quantizes and freezes the latents and fine-tunes only the MLP for 5% more steps (not tried here yet).

**Alternatives considered:**
- *Noise → STE (the roadmap's original plan):* no measurable gain here, extra complexity.
- *STE only:* worst of the three on `c8f4` 4-bit (31.92 vs 32.23 dB).
- *A lower learning rate in the STE phase:* might reduce the flipping. Not tried; goes together with the open LR-schedule idea.

---

## D12 — Same-memory BC curve: how BC is shrunk

**Date:** 2026-12-10 · **Milestone:** M4b · **Status:** Accepted

**Decision:** For the same-memory BC curve (`train/scripts/bc_curve.py`), each source map is shrunk with a **box filter** (plain average of each 2×2 or 4×4 block, PIL `Image.BOX`), compressed with texconv as in D7, decoded, and stretched back to full resolution with **bilinear** filtering (PIL `Image.BILINEAR`). bpt is counted per texel of the full-resolution texture, so it compares directly with NTC.

**Why:** Keep it simple first. The average is the single value with the lowest squared error for a block, so it suits a PSNR comparison. It has no ringing, and it matches how standard mipmaps are built. Bilinear upsampling is what the GPU's texture filter does when a smaller texture covers the same surface.

**Alternatives considered:**
- *Lanczos (`Image.LANCZOS`):* a weighted average over a wider neighbourhood, with small negative weights at the edges of the kernel. It keeps more detail, so BC might score a little higher. But it causes ringing (overshoot next to sharp edges), which is bad for maps with hard 0/1 edges like metalness. Not tried yet; could be added later as a stronger BC baseline.
- *Max of each block:* rejected. It biases every map upward (brighter albedo, rougher surfaces, larger metal areas) and gives X/Y normal components that no texel in the block has. On the block 10, 20, 30, 40 its MSE is 350 vs 125 for the average.

**Known simplifications:** albedo is averaged on sRGB-encoded values rather than in linear space, and shrunk normals are not renormalized. Both should matter little here, and are handled properly in M5 (mipmaps).

**Note:** the NormalDX source is a 16-bit PNG. PIL loads it as 8-bit, so `bc_curve.py` compresses the 8-bit version, while `baseline.py` gave texconv the 16-bit file. At 2048² this moves normal PSNR from 47.01 to 47.17 dB; PSNR over all channels stays 46.1 dB. The reference (and NTC's training data) is the 8-bit version in both cases.

---

## D13 — Fixed quantization range [−1, 1] (replaces D10's per-grid min/max)

**Date:** 2026-12-11 · **Milestone:** M4b · **Status:** Accepted

**Decision:** Quantize every latent grid over the **fixed range [−1, 1]** instead of the grid's own min and max (`--grid-range 1`). After every optimizer step the grid values are clamped back into the range, so a value never sits outside it. The 2**bits levels stay evenly spaced.

**Why:** Measured on `c8f4` 4-bit, 20k steps: 32.78 → **34.68 dB (+1.90)**, the biggest single gain in M4b, at the same 4.52 bpt. With min/max, a few outliers stretched the range, so most values fell on a few levels: 2.1–3.0 bits of entropy per 4-bit value. With a fixed range, QAT noise pushes the values to spread over all 16 levels: 3.6–3.9 bits. Clamping the stored values (not only the forward pass) keeps values at the edge trainable: their gradient is normal, so they can move back inside.

**Alternatives considered:**
- *Other range sizes:* [−0.5, 0.5] 34.46 dB and [−2, 2] 34.51 dB at 20k. The size mostly acts as a learning rate for the grid (Adam moves a value ~0.01 per step, whatever the range): too narrow jumps between levels, too wide spreads slowly. At 40k, [−2, 2] reached 34.97 vs 35.08 for [−1, 1]. [−1, 1] fits the grid learning rate 1e-2.
- *Clamping only in the forward pass:* a value outside the range gets zero gradient and can never come back.
- *Per-channel range (C2):* not tried. With a fixed range every channel already fills [−1, 1], and range size barely matters (above).
- *Non-uniform levels (codebook / k-means):* would break hardware bilinear filtering of the latent textures in M7, since GPUs blend stored values linearly. The NTC paper's own scalar vs vector quantization comparison is within 0.5 dB.

---

## D14 — Loss weights: normal 2, roughness 3

**Date:** 2026-12-11 · **Milestone:** M4b · **Status:** Accepted (revisit in M9 renderer)

**Decision:** Per-channel loss weights **albedo 1, normal 2, roughness 3, metalness 1** (`--loss-weights roughness=3`; normal keeps `--normal-weight 2`).

**Why:** The weights decide how the model shares its fixed capacity between maps; they move quality around, they don't add it. At 40k steps with D13: roughness 37.95 → **40.35 dB (+2.4)** for albedo −0.32, normal −0.11, metalness −0.09; PSNR over all channels 35.08 → 35.03, within GPU run-to-run noise (~0.1 dB). Against BC at about the same memory (1024², 6 bpt) roughness goes from 3.6 dB behind to 1.2 dB behind, and every other map stays ahead by 1.7 dB or more. Without the weight, longer training doesn't help roughness at all (37.93 at 20k, 37.95 at 40k): the extra capacity goes to other maps.

**Alternatives considered:**
- *All weights 1 (matches "PSNR over all channels" exactly):* best PSNR all at 20k (34.83 vs 34.68), but normals −0.87 dB. Normals change the lighting most, so they keep weight 2.
- *Normal 2, roughness 1 (M3–M4 default):* roughness is the one map clearly behind BC.
- *Higher roughness weight (5+):* not tried.

PSNR can't settle this trade-off; how the maps look under lighting can. Revisit in the renderer (M9).

---

## D15 — Mipmaps: latent pyramid with shared levels + LOD as MLP input (hybrid)

**Date:** 2026-12-24 · **Milestone:** M5 · **Status:** Accepted

**Decision:** Follow the NTC paper's hybrid. The model stores a **pyramid of feature levels**; each level is a coarse + fine grid pair, 4× smaller per side than the level below. Level F0 (the M4b grids) serves mips 0–2, each later level serves 2 mips, and the last serves the remaining 3. One MLP is shared by all levels and gets one extra input, the **normalized LOD `m / 11`**. Each training step picks one mip in proportion to its area (plus 5% of steps uniform over all mips) and trains on the target mip chain (albedo averaged in linear space, normals renormalized).

**Why:** Mip levels can't come from averaging latent codes, because the MLP is nonlinear: decode(average of codes) ≠ average of decode(codes). The pyramid gives each distance its own trained codes, so codes are never averaged over more than one mip step. The LOD input lets one level serve 2 mips, which cuts the extra storage from +33% (one level per mip) to **+6.7%** (`c8f4`: 4.52 → ~4.82 bpt).

**Alternatives considered:**
- *(a) Full latent pyramid, one level per mip, no LOD input:* every mip gets its own codes, but +33% storage. A level can't serve 2 mips without the LOD: both mips would read the same codes and get the same output.
- *(b) One grid pair, averaged like GPU mipmaps, LOD as MLP input:* no extra file size, but the grids and the MLP compromise across all 12 levels, and two different areas can average to the same code while needing different colours. This gets worse the further out the mip.
- *Naive (average the codes, no LOD):* wrong in theory; measured in step 2 as the baseline.
- *Decode every texel under the pixel and average:* correct, but 4^m decodes per pixel at mip m.
- *F0 serves mips 0–3 (as in the paper):* our fine grid is 1024² (the paper's first fine grid is ¼ of mip 0), so mip 3 is where F1's fine grid reaches 1 code per texel; switching there keeps every later level at the same codes-per-texel ratio.

**Result (2026-12-27, `c8f4` 4-bit, M4b recipe, 60k steps, `results/Metal016/m5/c8f4_q4_60k/`):** 4.82 bpt. PSNR over all channels against the target mip chain:

| Mip | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid | 34.55 | 38.01 | 38.85 | 41.63 | 43.47 | 39.43 | 42.18 | 40.51 | 44.05 |
| Naive (M4b grids averaged) | 34.99 | 26.59 | 31.97 | 29.88 | 31.51 | 30.71 | 29.45 | 28.14 | 26.31 |
| BC, all mips (32 bpt) | 46.10 | 44.84 | 43.78 | 42.90 | 42.31 | 41.76 | 41.70 | 42.96 | 46.49 |

- The hybrid beats naive by 7–18 dB at every mip from 1 to 8; naive gets worse the further out (metalness stays black/white instead of turning grey).
- Mip 0 is 0.44 dB below M4b (34.99). Training longer doesn't fix it (40k → 60k: +0.09, though mip 0 then gets ~43k steps, more than M4b's 40k), so the cause is sharing: F0's grids and the MLP also serve mips 1–2.
- Ahead of full BC at mips 4 and 6, behind elsewhere, at 6.6× less memory.
- Receding-plane render (`results/Metal016/m5/render/`): no aliasing; faint horizontal streaks in the last ~20 rows at the horizon (mips 9–11, the tiniest and least trained level).
- Not tried, to keep the size: F0 serving only mips 0–1 (~+25% storage instead of +6.7%), which should help mip 0 and mips 1–2.

---

## D16 — Latent grids wrap at tile edges when rendering

**Date:** 2026-12-27 · **Milestone:** M5 · **Status:** Accepted (revisit in M6 export / M7 shader)

**Decision:** When a tiling texture is rendered, the latent grids are sampled with **wrap addressing** (`LatentGrid.wrap`: the opposite edge is copied around the grid before the bilinear lookup), like a GPU sampler set to wrap. Training keeps `grid_sample`'s border clamping.

**Why:** The first receding-plane render showed a seam down the middle and stripes near the horizon: at each tile edge the clamped lookup repeated the edge codes instead of blending with the other side. For tiny grids this matters a lot (F4's fine grid is 4×4, so the clamped band is a quarter of the tile). Wrap only changes lookups within half a grid cell of a tile edge, which training rarely or never samples (for the small levels the texel centres sit on grid points). All PSNR numbers in this repo are measured with clamping.

**Alternatives considered:**
- *Keep clamping:* visible seams on every tiled surface.
- *Train with wrap too:* more consistent, and what the shader will do; not done yet because every result so far uses clamping. To decide when M6 defines the export format (the sampler mode goes in the header).
