# M5: quality per mip, `m5/c8f4_q4`, hybrid (Metal016)

PSNR (dB) against the target mip chain (albedo averaged in linear space, normals renormalized).
**Decoded, then averaged** = base model `m4b/sweep/c8f4_q4` decoded at mip 0, then averaged (4^m decodes per pixel: upper bound). **Naive** = its latent grids averaged into mips, decoded once. **Hybrid** = mip pyramid + LOD input (D15), decoded once.
Size: hybrid **4.82 bpt** (base model 4.52 bpt, BC with all mips 32 bpt).

| Mip | Size | BC | Decoded, then averaged | Naive | Hybrid | Hybrid − BC |
|---|---|---|---|---|---|---|
| 0 | 2048² | 46.10 | 34.99 | 34.99 | **34.46** | -11.64 |
| 1 | 1024² | 44.84 | 40.47 | 26.59 | **37.69** | -7.15 |
| 2 | 512² | 43.78 | 44.72 | 31.97 | **38.45** | -5.33 |
| 3 | 256² | 42.90 | 48.43 | 29.88 | **40.86** | -2.04 |
| 4 | 128² | 42.31 | 51.52 | 31.51 | **42.36** | +0.04 |
| 5 | 64² | 41.76 | 53.72 | 30.71 | **39.28** | -2.48 |
| 6 | 32² | 41.70 | 55.14 | 29.45 | **42.10** | +0.40 |
| 7 | 16² | 42.96 | 55.43 | 28.14 | **37.55** | -5.41 |
| 8 | 8² | 46.49 | 55.61 | 26.31 | **39.23** | -7.26 |

Hybrid, per map:

| Mip | albedo | normal | roughness | metalness |
|---|---|---|---|---|
| 0 | 34.24 | 33.25 | 40.63 | 34.60 |
| 1 | 37.52 | 38.18 | 40.80 | 35.63 |
| 2 | 37.93 | 40.41 | 43.45 | 35.37 |
| 3 | 41.74 | 43.99 | 43.08 | 36.13 |
| 4 | 43.13 | 47.28 | 45.10 | 37.15 |
| 5 | 40.53 | 45.83 | 40.27 | 33.83 |
| 6 | 42.25 | 48.50 | 44.39 | 37.26 |
| 7 | 40.62 | 48.62 | 38.61 | 30.94 |
| 8 | 42.02 | 51.21 | 42.11 | 32.44 |
