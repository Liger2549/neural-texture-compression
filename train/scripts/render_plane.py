"""M5 step 8: receding-plane render. A floor tiled with the material, seen by a camera at a low angle.

Every screen pixel: find where its ray hits the floor (UV, the texture repeats), pick the mip from how fast the UV
changes between neighbouring pixels (lod_from_uv, like a GPU), then sample with trilinear filtering: the two
nearest mips, blended by the fractional LOD. The same view is rendered five ways:

  reference  target mip chain (build_mip_chain), sampled like an ordinary texture
  no mips    the reference's mip 0 only, at every distance: the aliasing that mips fix
  BC         BC-decoded target mips (from bc_mips.py)
  naive      mip-0 model (M4b) with its latent grids averaged into mips (latent_mip), decoded per pixel
  hybrid     mip pyramid + LOD model (D15), decoded per pixel with model(uv, mip)

Textures are sampled with wrap addressing, and so are the neural models' latent grids (LatentGrid.wrap), like a
GPU sampler set to wrap. Training uses border clamping; the two differ only within half a grid cell of the tile edge.

Writes to results/<material>/m5/render/: render_<map>.png (the five versions stacked), far_<map>.png (the far
band, enlarged), lod.png (the mip picked per pixel).

Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/render_plane.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ntc.latent import latent_mip  # noqa: E402
from ntc.material import load_config, load_image, load_material  # noqa: E402
from ntc.mips import build_mip_chain, lod_from_uv  # noqa: E402
from baseline import to_rgb8  # noqa: E402
from eval_mips import load_model, swapped_grids  # noqa: E402

CHUNK = 1 << 18


def floor_uv(w: int, h: int, fov_deg: float, pitch_deg: float, height: float, tile: float, z: float) -> np.ndarray:
    """UV where each pixel's ray hits the floor y = 0: (h, w, 2), NaN for sky pixels.

    Pinhole camera at (0, height, z), looking along +z, tilted down by pitch_deg; vertical field of view fov_deg.
    One texture repeat covers tile × tile world units.
    """
    t = math.tan(math.radians(fov_deg) / 2)
    xs = ((np.arange(w) + 0.5) / w * 2 - 1) * t * w / h
    ys = (1 - (np.arange(h) + 0.5) / h * 2) * t
    x, y = np.meshgrid(xs, ys)
    p = math.radians(pitch_deg)
    dy = y * math.cos(p) - math.sin(p)          # ray = x·right + y·up + forward, with the camera tilted down
    dz = y * math.sin(p) + math.cos(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(dy < -1e-6, height / -dy, np.nan)
    return np.stack([x * dist / tile, (z + dz * dist) / tile], axis=-1)


def sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear lookup with wrap addressing: tex (n, n, C), uv (N, 2) -> (N, C). Texel centers at (i + 0.5) / n."""
    n = tex.shape[0]
    x, y = uv[:, 0] * n - 0.5, uv[:, 1] * n - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64) % n, y0.astype(np.int64) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


def trilinear(sample_mip, uv: np.ndarray, lod: np.ndarray, num_mips: int) -> np.ndarray:
    """Blend the two nearest mips by the fractional LOD. sample_mip(m, uv (N, 2)) -> (N, C); uv (N, 2), lod (N,)."""
    lod = np.clip(lod, 0, num_mips - 1)
    m0 = np.floor(lod).astype(np.int64)
    m1 = np.minimum(m0 + 1, num_mips - 1)
    frac = (lod - m0)[:, None].astype(np.float32)
    out = None
    for mips, weight in ((m0, 1 - frac), (m1, frac)):
        for m in np.unique(mips):
            sel = mips == m
            values = sample_mip(int(m), uv[sel])
            if out is None:
                out = np.zeros((len(uv), values.shape[1]), dtype=np.float32)
            out[sel] += values * weight[sel]
    return out


@torch.no_grad()
def decode_at(fn, uv: np.ndarray, device: str) -> np.ndarray:
    """Run fn(uv tensor) -> (N, C) on frac(uv), in chunks. The neural models expect UVs in [0, 1)."""
    u = torch.from_numpy(np.mod(uv, 1.0).astype(np.float32)).to(device)
    return torch.cat([fn(u[i:i + CHUNK]) for i in range(0, len(u), CHUNK)]).cpu().numpy()


def labelled(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


def lod_picture(lod: np.ndarray, sky: np.ndarray, num_mips: int) -> np.ndarray:
    """Mip per pixel as colour bands (one colour per whole mip), sky black."""
    palette = np.array([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
                        [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37], [255, 170, 0], [255, 90, 0]],
                       dtype=np.uint8)
    idx = np.clip(np.floor(np.nan_to_num(lod, nan=num_mips - 1)), 0, num_mips - 1).astype(int)
    img = palette[np.minimum(idx, len(palette) - 1)]
    img[sky] = 0
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--material", type=Path, default=Path("train/configs/materials/Metal016.json"))
    p.add_argument("--hybrid", default="m5/c8f4_q4_60k", help="mip pyramid run (milestone/run)")
    p.add_argument("--base", default="m4b/sweep/c8f4_q4", help="mip-0-only run for the naive version")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--fov", type=float, default=50.0, help="vertical field of view in degrees")
    p.add_argument("--pitch", type=float, default=12.0, help="camera tilt down from the horizon, degrees")
    p.add_argument("--cam-height", type=float, default=1.0)
    p.add_argument("--tile", type=float, default=8.0, help="world units per texture repeat")
    p.add_argument("--far-rows", type=float, default=0.25, help="far band = this share of rows below the horizon")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.material)
    results = Path("results") / cfg.name
    out_dir = results / "m5" / "render"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = load_material(cfg)
    n0, c = ref.shape[0], ref.shape[-1]
    num_mips = n0.bit_length()
    chain = build_mip_chain(ref, cfg)
    bc_dir = Path("results") / "tmp" / cfg.name / "bc_mips"
    bc_chain = [np.concatenate([load_image(bc_dir / f"mip{m}" / "bc" / f"{ch.name}.png")[..., :ch.count]
                                for ch in cfg.channels], axis=-1) for m in range(num_mips)]
    hybrid, _ = load_model(results / args.hybrid, c, n0, device)
    base, _ = load_model(results / args.base, c, n0, device)
    for g in hybrid.grid.all_grids + base.grid.all_grids:
        g.wrap = True
    base_grids = [g.grid.data.clone() for g in base.grid.grids]

    uv_img = floor_uv(args.width, args.height, args.fov, args.pitch, args.cam_height, args.tile, z=0.0)
    sky = np.isnan(uv_img[..., 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        lod_img = lod_from_uv(uv_img, n0)
    lod_img = np.nan_to_num(lod_img, nan=num_mips - 1, neginf=0.0, posinf=num_mips - 1)
    ground = ~sky
    uv, lod = uv_img[ground], lod_img[ground]
    counts = np.bincount(np.clip(np.floor(lod), 0, num_mips - 1).astype(int), minlength=num_mips)
    print("pixels per mip: " + ", ".join(f"{m}: {k}" for m, k in enumerate(counts) if k))

    def naive_mip(m, u):
        n = n0 >> m
        with swapped_grids(base, [latent_mip(g, n) for g in base_grids]):
            return decode_at(base, u, device)

    versions = {
        "reference": trilinear(lambda m, u: sample_texture(chain[m], u), uv, lod, num_mips),
        "no mips": sample_texture(chain[0], uv),
        "BC": trilinear(lambda m, u: sample_texture(bc_chain[m], u), uv, lod, num_mips),
        "naive": trilinear(naive_mip, uv, lod, num_mips),
        "hybrid": trilinear(lambda m, u: decode_at(lambda t: hybrid(t, m), u, device), uv, lod, num_mips),
    }

    sky_colour = np.array([0.55, 0.65, 0.8], dtype=np.float32)
    horizon = int(np.argmax(ground.any(axis=1)))
    far = slice(horizon, horizon + max(8, int((args.height - horizon) * args.far_rows)))
    cols = slice(args.width // 4, 3 * args.width // 4)
    for ch in cfg.channels:
        panels, far_panels = [], []
        for name, values in versions.items():
            img = np.zeros((args.height, args.width, c), dtype=np.float32)
            img[ground] = values
            rgb = to_rgb8(img[..., ch.start:ch.start + ch.count], ch.normal)
            rgb[sky] = (sky_colour * 255).astype(np.uint8)
            panels.append(labelled(rgb, f"{name} ({ch.name})"))
            band = rgb[far, cols]
            band = np.asarray(Image.fromarray(band).resize((band.shape[1] * 3, band.shape[0] * 3), Image.NEAREST))
            far_panels.append(labelled(band, name))
        Image.fromarray(np.concatenate(panels, axis=0)).save(out_dir / f"render_{ch.name}.png")
        Image.fromarray(np.concatenate(far_panels, axis=0)).save(out_dir / f"far_{ch.name}.png")
    Image.fromarray(labelled(lod_picture(lod_img, sky, num_mips), "mip per pixel")).save(out_dir / "lod.png")

    info = {"camera": {k: getattr(args, k) for k in ("width", "height", "fov", "pitch", "cam_height", "tile")},
            "hybrid": args.hybrid, "base": args.base, "pixels_per_mip": counts.tolist()}
    (out_dir / "render.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
