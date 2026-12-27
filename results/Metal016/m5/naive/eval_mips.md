# M5 step 2: naive mips from `m4b/sweep/c8f4_q4` (Metal016)

PSNR (dB) against the target mip chain (albedo averaged in linear space, normals renormalized).
**Decoded, then averaged** = decode mip 0, build the mip chain from the output (4^m decodes per pixel: upper bound). **Naive** = average the latent grids into mips, decode once.

| Mip | Size | Decoded, then averaged | Naive | Naive − averaged |
|---|---|---|---|---|
| 0 | 2048² | 34.99 | 34.99 | +0.00 |
| 1 | 1024² | 40.47 | 26.59 | -13.88 |
| 2 | 512² | 44.72 | 31.97 | -12.74 |
| 3 | 256² | 48.43 | 29.88 | -18.55 |
| 4 | 128² | 51.52 | 31.51 | -20.01 |
| 5 | 64² | 53.72 | 30.71 | -23.01 |
| 6 | 32² | 55.14 | 29.45 | -25.69 |
| 7 | 16² | 55.43 | 28.14 | -27.29 |
| 8 | 8² | 55.61 | 26.31 | -29.30 |

Naive, per map:

| Mip | albedo | normal | roughness | metalness |
|---|---|---|---|---|
| 0 | 35.09 | 33.53 | 40.35 | 35.06 |
| 1 | 25.82 | 27.00 | 35.83 | 24.89 |
| 2 | 30.08 | 36.46 | 42.78 | 30.01 |
| 3 | 29.85 | 37.35 | 36.62 | 24.55 |
| 4 | 31.76 | 41.91 | 40.21 | 25.65 |
| 5 | 32.35 | 43.66 | 40.65 | 23.96 |
| 6 | 33.23 | 44.28 | 40.38 | 21.97 |
| 7 | 34.37 | 44.37 | 38.64 | 20.25 |
| 8 | 33.53 | 46.98 | 39.84 | 18.27 |
