"""M5 step 1: build the target mip chain of a material and save a picture of it per map.

Each picture is the classic mip chain layout: mip 0 on the left, mips 1, 2, ... stacked on the right.
Also writes mip sizes and per-map means to check that averaging keeps the overall brightness.

Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/build_mips.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ntc.material import load_config, load_material  # noqa: E402
from ntc.mips import build_mip_chain  # noqa: E402
from baseline import to_rgb8  # noqa: E402


def chain_picture(mips: list[np.ndarray], normal: bool) -> np.ndarray:
    """[mip 0, mip 1, ...] of one map -> uint8 RGB image: mip 0 left, the rest stacked top to bottom on the right."""
    n = mips[0].shape[0]
    canvas = np.zeros((n, n + n // 2, 3), dtype=np.uint8)
    canvas[:, :n] = to_rgb8(mips[0], normal)
    y = 0
    for m in mips[1:]:
        s = m.shape[0]
        canvas[y:y + s, n:n + s] = to_rgb8(m, normal)
        y += s
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--material", type=Path, default=Path("train/configs/materials/Metal016.json"))
    args = p.parse_args()

    cfg = load_config(args.material)
    tex = load_material(cfg)
    mips = build_mip_chain(tex, cfg)

    out_dir = Path("results") / cfg.name / "m5" / "target_mips"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cfg.channels:
        maps = [m[..., c.start:c.start + c.count] for m in mips]
        Image.fromarray(chain_picture(maps, c.normal)).save(out_dir / f"chain_{c.name}.png")

    info = {
        "material": cfg.name,
        "sizes": [m.shape[0] for m in mips],
        "mean_per_mip": {c.name: [round(float(m[..., c.start:c.start + c.count].mean()), 4) for m in mips]
                         for c in cfg.channels},
    }
    (out_dir / "mips.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(mips)} mips: {info['sizes']}")
    for name, means in info["mean_per_mip"].items():
        print(f"  {name:10s} mean per mip: {means[0]:.4f} (mip 0) ... {means[-1]:.4f} (mip {len(mips) - 1})")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
