# M5: quality per mip, `m5/c8f4_q4_60k`, hybrid (Metal016)

PSNR (dB) against the target mip chain (albedo averaged in linear space, normals renormalized).
**Decoded, then averaged** = base model `m4b/sweep/c8f4_q4` decoded at mip 0, then averaged (4^m decodes per pixel: upper bound). **Naive** = its latent grids averaged into mips, decoded once. **Hybrid** = mip pyramid + LOD input (D15), decoded once.
Size: hybrid **4.82 bpt** (base model 4.52 bpt, BC with all mips 32 bpt).

| Mip | Size | BC | Decoded, then averaged | Naive | Hybrid | Hybrid − BC |
|---|---|---|---|---|---|---|
| 0 | 2048² | 46.10 | 34.99 | 34.99 | **34.55** | -11.55 |
| 1 | 1024² | 44.84 | 40.47 | 26.59 | **38.01** | -6.84 |
| 2 | 512² | 43.78 | 44.72 | 31.97 | **38.85** | -4.93 |
| 3 | 256² | 42.90 | 48.43 | 29.88 | **41.63** | -1.27 |
| 4 | 128² | 42.31 | 51.52 | 31.51 | **43.47** | +1.16 |
| 5 | 64² | 41.76 | 53.72 | 30.71 | **39.43** | -2.33 |
| 6 | 32² | 41.70 | 55.14 | 29.45 | **42.18** | +0.48 |
| 7 | 16² | 42.96 | 55.43 | 28.14 | **40.51** | -2.45 |
| 8 | 8² | 46.49 | 55.61 | 26.31 | **44.05** | -2.44 |

Hybrid, per map:

| Mip | albedo | normal | roughness | metalness |
|---|---|---|---|---|
| 0 | 34.41 | 33.29 | 40.32 | 34.72 |
| 1 | 38.08 | 38.14 | 40.33 | 36.17 |
| 2 | 38.44 | 40.54 | 42.72 | 35.97 |
| 3 | 42.57 | 44.83 | 42.69 | 37.10 |
| 4 | 44.67 | 48.51 | 42.73 | 38.82 |
| 5 | 40.52 | 45.44 | 40.78 | 34.08 |
| 6 | 43.77 | 48.54 | 42.17 | 36.79 |
| 7 | 42.17 | 47.72 | 39.72 | 35.23 |
| 8 | 46.16 | 51.01 | 44.04 | 38.31 |
