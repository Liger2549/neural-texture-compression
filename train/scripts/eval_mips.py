"""M5 steps 2 and 7: quality of trained models at every mip level, against the target mip chain (see M5-STEPS.md).

From a model trained only on mip 0 (the base run, default M4b `c8f4` 4-bit):
  decoded, then averaged: decode mip 0, then build the mip chain from that output (build_mip_chain).
      The right answer for this model, but it costs 4^m decodes per pixel at mip m, so it's an upper bound only.
  naive: average the latent grids into mips, like GPU mipmaps of the latent textures (latent_mip), and decode once
      per texel. Free at runtime, but the MLP is nonlinear: decode(average of codes) != average of decodes.
From a model trained with --mips (step 7):
  hybrid: the mip pyramid + LOD input (D15), one decode per texel at every mip.
BC per mip comes from bc_mips.py (results/<material>/m5/bc_mips/bc_mips.json), if it has been run.

Writes eval_mips.{json,md} and mips_<map>.png (mips 3-6: target | averaged | naive [| hybrid]) to
results/<material>/m5/naive/ for a base run, or to the run's own folder for a --mips run.

Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/eval_mips.py                                 # naive (step 2)
    .venv\\Scripts\\python.exe train/scripts/eval_mips.py --milestone m5 --run c8f4_q4    # hybrid (step 7)
"""
import argparse
import json
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ntc.latent import NTCModel, latent_mip, quantize  # noqa: E402
from ntc.material import load_config, load_material  # noqa: E402
from ntc.metrics import psnr  # noqa: E402
from ntc.mips import build_mip_chain  # noqa: E402
from baseline import to_rgb8  # noqa: E402
from overfit import decode, texel_uvs  # noqa: E402

PICTURE_MIPS = (3, 4, 5, 6)
PICTURE_SIZE = 256


def to_8bit(img: np.ndarray) -> np.ndarray:
    """Round to what an 8-bit texture stores, like every decoded output (overfit.decode)."""
    return np.round(img * 255) / 255


def load_model(run_dir: Path, out_dim: int, tex_size: int, device: str) -> tuple[NTCModel, dict]:
    """Load a trained run with its grids quantized to the stored bit depth and the MLP in fp16, as in eval_ntc.py."""
    train_cfg = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))["config"]
    mips = tex_size.bit_length() if train_cfg.get("mips") else None
    model = NTCModel(out_dim=out_dim, channels=train_cfg["channels"], sizes=train_cfg["sizes"], mips=mips).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.eval()
    bits = train_cfg.get("grid_bits", 16)
    with torch.no_grad():
        for g in model.grid.all_grids:
            g.grid.copy_(quantize(g.grid, bits, train_cfg.get("grid_range")) if bits < 16 else g.grid.half().float())
        for p in model.mlp.parameters():
            p.copy_(p.half().float())
    return model, train_cfg


def model_bpt(model: NTCModel, train_cfg: dict, tex_size: int) -> float:
    """Stored size per mip-0 texel: every grid value at its bit depth, one fp16 range, fp16 MLP weights."""
    bits = train_cfg.get("grid_bits", 16)
    grid_bits = sum(g.grid.numel() for g in model.grid.all_grids) * bits
    range_bits = 16 if bits < 16 and train_cfg.get("grid_range") is not None else 0
    mlp_bits = sum(p.numel() for p in model.mlp.parameters()) * 16
    return (grid_bits + range_bits + mlp_bits) / tex_size ** 2


@contextmanager
def swapped_grids(model: NTCModel, grids: list[torch.Tensor]):
    """Temporarily replace each latent grid's values (any size) with `grids`."""
    old = [g.grid.data for g in model.grid.grids]
    for g, new in zip(model.grid.grids, grids):
        g.grid.data = new
    try:
        yield
    finally:
        for g, o in zip(model.grid.grids, old):
            g.grid.data = o


def naive_mips(model: NTCModel, sizes: list[int], device: str) -> list[np.ndarray]:
    """Mip-0 model: average its grids down to each mip size (latent_mip), decode once per texel."""
    originals = [g.grid.data.clone() for g in model.grid.grids]
    out = []
    for n in sizes:
        with swapped_grids(model, [latent_mip(g, n) for g in originals]):
            out.append(decode(model, texel_uvs(n, n, device), n, n))
    return out


def hybrid_mips(model: NTCModel, sizes: list[int], device: str) -> list[np.ndarray]:
    """Mip pyramid + LOD model: decode every mip with its own level, once per texel."""
    return [decode(lambda u, m=m: model(u, m), texel_uvs(n, n, device), n, n) for m, n in enumerate(sizes)]


def metrics(target: np.ndarray, out: np.ndarray, cfg) -> dict:
    row = {"psnr_all": psnr(target, out)}
    for c in cfg.channels:
        sl = slice(c.start, c.start + c.count)
        row[c.name] = psnr(target[..., sl], out[..., sl])
    return row


def picture(columns: list[list[np.ndarray]], ch) -> np.ndarray:
    """Rows = PICTURE_MIPS, one column per image list; each mip scaled up (nearest) to PICTURE_SIZE."""
    sl = slice(ch.start, ch.start + ch.count)
    rows = []
    for m in PICTURE_MIPS:
        cells = []
        for imgs in columns:
            rgb = to_rgb8(imgs[m][..., sl], ch.normal)
            cells.append(np.asarray(Image.fromarray(rgb).resize((PICTURE_SIZE, PICTURE_SIZE), Image.NEAREST)))
        rows.append(np.concatenate(cells, axis=1))
    return np.concatenate(rows, axis=0)


def to_markdown(s: dict, cfg) -> str:
    hybrid = "hybrid" in s["mips"][0]
    has_bc = "bc" in s["mips"][0]
    title = f"`{s['milestone']}/{s['run']}`, hybrid" if hybrid else f"naive mips from `{s['base']}`"
    lines = [
        f"# M5: quality per mip, {title} ({s['material']})",
        "",
        "PSNR (dB) against the target mip chain (albedo averaged in linear space, normals renormalized).",
        f"**Decoded, then averaged** = base model `{s['base']}` decoded at mip 0, then averaged (4^m decodes per pixel: "
        "upper bound). **Naive** = its latent grids averaged into mips, decoded once."
        + (" **Hybrid** = mip pyramid + LOD input (D15), decoded once." if hybrid else ""),
    ]
    if hybrid:
        lines.append(f"Size: hybrid **{s['bpt']:.2f} bpt** (base model {s['base_bpt']:.2f} bpt"
                     + (f", BC with all mips {s['bc_chain_bpt']:.0f} bpt" if has_bc else "") + ").")
    cols = (["BC"] if has_bc else []) + ["Decoded, then averaged", "Naive"] + (["Hybrid", "Hybrid − BC"] if hybrid and has_bc else ["Hybrid"] if hybrid else [])
    lines += ["", "| Mip | Size | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for r in s["mips"]:
        cells = ([f"{r['bc']['psnr_all']:.2f}"] if has_bc else []) + [
            f"{r['decoded_then_averaged']['psnr_all']:.2f}", f"{r['naive']['psnr_all']:.2f}"]
        if hybrid:
            cells.append(f"**{r['hybrid']['psnr_all']:.2f}**")
            if has_bc:
                cells.append(f"{r['hybrid']['psnr_all'] - r['bc']['psnr_all']:+.2f}")
        lines.append(f"| {r['mip']} | {r['size']}² | " + " | ".join(cells) + " |")
    key = "hybrid" if hybrid else "naive"
    names = [c.name for c in cfg.channels]
    lines += ["", f"{key.capitalize()}, per map:", "", "| Mip | " + " | ".join(names) + " |",
              "|---" * (len(names) + 1) + "|"]
    for r in s["mips"]:
        lines.append(f"| {r['mip']} | " + " | ".join(f"{r[key][k]:.2f}" for k in names) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--material", type=Path, default=Path("train/configs/materials/Metal016.json"))
    p.add_argument("--milestone", default="m4b", help="milestone folder of the run to evaluate")
    p.add_argument("--run", default="sweep/c8f4_q4", help="run folder inside the milestone folder")
    p.add_argument("--base", default="m4b/sweep/c8f4_q4",
                   help="mip-0-only run for the naive and decoded-then-averaged columns (milestone/run)")
    p.add_argument("--max-mip", type=int, default=8, help="last mip to evaluate (mip 8 = 8×8 for a 2048² texture)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.material)
    results = Path("results") / cfg.name
    run_dir = results / args.milestone / args.run

    ref = load_material(cfg)
    n0, c = ref.shape[0], ref.shape[-1]
    targets = [to_8bit(t) for t in build_mip_chain(ref, cfg)[:args.max_mip + 1]]
    sizes = [t.shape[0] for t in targets]

    model, train_cfg = load_model(run_dir, c, n0, device)
    hybrid = hybrid_mips(model, sizes, device) if model.mips else None
    base, base_cfg = (model, train_cfg) if not model.mips else load_model(results / args.base, c, n0, device)
    if base.mips:
        p.error("--base must be a run trained on mip 0 only (no --mips)")
    averaged = [to_8bit(t) for t in build_mip_chain(decode(base, texel_uvs(n0, n0, device), n0, n0), cfg)[:args.max_mip + 1]]
    naive = naive_mips(base, sizes, device)

    bc_file = results / "m5" / "bc_mips" / "bc_mips.json"
    bc = json.loads(bc_file.read_text(encoding="utf-8")) if bc_file.exists() else None

    rows = []
    for m, target in enumerate(targets):
        row = {"mip": m, "size": sizes[m]}
        if bc:
            row["bc"] = {k: v for k, v in bc["mips"][m].items() if k not in ("mip", "size", "bytes")}
        row["decoded_then_averaged"] = metrics(target, averaged[m], cfg)
        row["naive"] = metrics(target, naive[m], cfg)
        if hybrid:
            row["hybrid"] = metrics(target, hybrid[m], cfg)
        rows.append(row)
        print(f"mip {m:2d} ({sizes[m]:4d}²)  " + (f"BC {row['bc']['psnr_all']:6.2f}  " if bc else "")
              + f"averaged {row['decoded_then_averaged']['psnr_all']:6.2f}  naive {row['naive']['psnr_all']:6.2f}"
              + (f"  hybrid {row['hybrid']['psnr_all']:6.2f}" if hybrid else "") + "  dB")

    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "material": cfg.name,
        "milestone": args.milestone,
        "run": args.run,
        "base": args.base if model.mips else f"{args.milestone}/{args.run}",
        "channels": train_cfg["channels"],
        "sizes": train_cfg["sizes"],
        "grid_bits": train_cfg.get("grid_bits", 16),
        "bpt": model_bpt(model, train_cfg, n0),
        "base_bpt": model_bpt(base, base_cfg, n0),
        "mips": rows,
    }
    if bc:
        summary["bc_chain_bpt"] = bc["chain_bpt"]
    out_dir = run_dir if model.mips else results / "m5" / "naive"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_mips.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "eval_mips.md").write_text(to_markdown(summary, cfg), encoding="utf-8")
    columns = [targets, averaged, naive] + ([hybrid] if hybrid else [])
    for ch in cfg.channels:
        Image.fromarray(picture(columns, ch)).save(out_dir / f"mips_{ch.name}.png")
    if hybrid:
        print(f"size: hybrid {summary['bpt']:.2f} bpt, base {summary['base_bpt']:.2f} bpt")
    print(f"wrote {out_dir / 'eval_mips.md'}")


if __name__ == "__main__":
    main()
