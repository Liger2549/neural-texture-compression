"""M4b step 0a: BC at the same memory as NTC. Store BC at a lower resolution, stretch it back up, measure.

For each size: shrink every source map to size², compress + decode with texconv (same formats as the baseline),
upsample the decoded map back to full resolution, compare with the full-resolution reference.
bpt is counted per texel of the full-resolution texture, so it is directly comparable with NTC's bpt.

Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/bc_curve.py --material train/configs/materials/Metal016.json
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import compress_and_decode, dds_payload_bytes, save_crop  # noqa: E402  (same folder)
from ntc.material import load_config, load_image  # noqa: E402
from ntc.metrics import normal_angle_error, psnr  # noqa: E402


def downscale(img: Image.Image, size: int) -> Image.Image:
    """Full-resolution source -> size x size (what a game ships when it uses a smaller texture)."""
    
    return img.resize((size, size), Image.BOX)


def upsample(img: Image.Image, w: int, h: int) -> Image.Image:
    """Decoded small texture -> w x h, the way the GPU stretches it over the same surface."""
    
    return img.resize((w, h), Image.BILINEAR)


def bits_per_texel(total_bytes: int, w: int, h: int) -> float:
    """Bits per texel of the FULL-resolution texture (w x h), not of the small one."""
    
    return total_bytes * 8 / (w * h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--material", type=Path, required=True, help="material config JSON")
    ap.add_argument("--sizes", type=int, nargs="+", default=[2048, 1024, 512, 256])
    ap.add_argument("--texconv", type=Path, default=Path("tools/texconv.exe"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    cfg = load_config(args.material)
    out = args.out / cfg.name / "bc_curve"
    tmp = args.out / "tmp" / cfg.name / "bc_curve"  # small PNGs, .dds and decoded files (gitignored)

    points = []
    for size in args.sizes:
        maps, refs, tests, total_bytes = [], [], [], 0
        for ch in cfg.channels:
            src = cfg.folder / ch.file
            srgb = ch.color_space == "srgb"
            ref = load_image(src)[..., :ch.count]
            h, w = ref.shape[:2]

            small_png = tmp / f"src_{size}" / src.name
            small_png.parent.mkdir(parents=True, exist_ok=True)
            downscale(Image.open(src), size).save(small_png)

            dds, png = compress_and_decode(args.texconv, small_png, ch.bc_format, srgb, mips=False,
                                           out=tmp / f"bc_{size}")
            up = upsample(Image.open(png), w, h)
            test = np.asarray(up, dtype=np.float32)[..., :ch.count] / 255.0

            nbytes = dds_payload_bytes(dds)
            total_bytes += nbytes
            row = {"map": ch.name, "channels": ch.count, "bytes": nbytes, "psnr": psnr(ref, test)}
            if ch.normal:
                row["angle_error_deg"] = normal_angle_error(ref, test)
            maps.append(row)
            refs.append(ref)
            tests.append(test)

            crops = out / "crops" / str(size)
            crops.mkdir(parents=True, exist_ok=True)
            save_crop(ref, test, ch.normal, crops / f"{ch.name}.png")

        point = {
            "size": size,
            "bytes": total_bytes,
            "bpt": bits_per_texel(total_bytes, w, h),
            "psnr_all": psnr(np.concatenate(refs, axis=-1), np.concatenate(tests, axis=-1)),
            "maps": maps,
        }
        points.append(point)
        print(f"{size:5d}²  {point['bpt']:6.3f} bpt  {total_bytes / 2**20:6.2f} MiB  PSNR all {point['psnr_all']:6.2f} dB  "
              + "  ".join(f"{m['map']} {m['psnr']:.2f}" for m in maps))

    summary = {
        "material": cfg.name,
        "config": str(args.material),
        "resolution": [w, h],
        "date": datetime.now().isoformat(timespec="seconds"),
        "texconv": "default quality settings, no mips",
        "downscale": "PIL BOX",
        "upsample": "PIL BILINEAR",
        "points": points,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "bc_curve.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "bc_curve.md").write_text(to_markdown(summary), encoding="utf-8")
    print(f"wrote {out / 'bc_curve.md'}")


def to_markdown(s: dict) -> str:
    w, h = s["resolution"]
    names = [m["map"] for m in s["points"][0]["maps"]]
    lines = [
        f"# BC at the same memory — {s['material']}",
        "",
        f"Each map is shrunk to size² ({s['downscale']}), compressed with texconv ({s['texconv']}),",
        f"decoded, stretched back to {w}×{h} ({s['upsample']}) and compared with the full-resolution reference.",
        f"bpt is per texel of the {w}×{h} texture, so it compares directly with NTC.",
        f"Generated by `train/scripts/bc_curve.py` on {s['date']}.",
        "",
        "| Stored size | Size (MiB) | bpt | PSNR all (dB) | " + " | ".join(names) + " | Normal angle error |",
        "|---|---|---|---|" + "---|" * len(names) + "---|",
    ]
    for p in s["points"]:
        angle = next((f"{m['angle_error_deg']:.2f}°" for m in p["maps"] if "angle_error_deg" in m), "–")
        lines.append(f"| {p['size']}² | {p['bytes'] / 2**20:.2f} | {p['bpt']:.3f} | {p['psnr_all']:.2f} | "
                     + " | ".join(f"{m['psnr']:.2f}" for m in p["maps"]) + f" | {angle} |")
    lines += ["", "Crops (center 256×256, shown 2×): reference | BC stretched | error ×8 — see `crops/<size>/`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
