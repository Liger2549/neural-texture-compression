"""M4b step 6: M4 vs M4b quality vs bits-per-texel chart + table (run sweep_m4b.py first).

M4 = the M4 sweep's QAT noise-only runs (5k steps, min/max range). M4b = the same configs with the M4b recipe
(fixed range [-1, 1], 40k steps, roughness weight 3). Writes results/Metal016/m4b/sweep/rd_chart.png and sweep.md;
the M4 chart and table in m4/sweep are left as they are.
Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/plot_m4b.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from plot_m4 import AXIS, GRID, INK, INK_2, MUTED, SURFACE, bc_curve, bc_point, pareto
from sweep_m4 import CONFIGS

M4 = Path("results/Metal016/m4/sweep")
M4B = Path("results/Metal016/m4b/sweep")
MAPS = ["albedo", "normal", "roughness", "metalness"]
BLUE = "#2a78d6"  # first categorical slot of the reference palette, as in plot_m4
LABELS = {("m8", 4): (0, 9), ("c8f2", 4): (-4, 9), ("c8f4", 4): (0, 9), ("c16f4", 4): (6, -14),
          ("3lvl", 4): (0, 9), ("full2", 4): (0, -15), ("3lvl", 8): (14, -15), ("full2", 8): (0, -15)}


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding="utf-8"))
    return {"bpt": s["bpt"], "psnr": s["psnr_all"], "maps": {m["map"]: m["psnr"] for m in s["maps"]}}


def load_rows() -> list[dict]:
    """One row per (config, bits) that has an M4b result, with the matching M4 QAT noise-only result."""
    rows = []
    for b in (4, 8):
        for name, (channels, sizes) in CONFIGS.items():
            new = load(M4B / f"{name}_q{b}" / f"eval_q{b}.json")
            if new:
                old = load(M4 / f"{name}_q{b}_noise" / f"eval_q{b}.json")
                rows.append({"config": name, "bits": b, "channels": channels, "sizes": sizes, "m4b": new, "m4": old})
    return rows


def plot(rows: list[dict], bc: tuple[float, float], curve: list[dict], path: Path) -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Thin connectors: how far each config moved from M4 to M4b.
    for r in rows:
        if r["m4"]:
            ax.plot([r["m4"]["bpt"], r["m4b"]["bpt"]], [r["m4"]["psnr"], r["m4b"]["psnr"]],
                    color=GRID, lw=1.5, zorder=1)

    for key, label, color, size in (("m4", "M4: QAT noise, 5k steps, min/max range", MUTED, 40),
                                    ("m4b", "M4b: fixed range, 40k steps, roughness ×3", BLUE, 56)):
        pts = [(r[key]["bpt"], r[key]["psnr"]) for r in rows if r[key]]
        ax.plot(*zip(*pareto(pts)), color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ax.scatter(*zip(*pts), s=size, color=color, edgecolors=SURFACE, linewidths=2, zorder=3, label=label)

    for r in rows:
        if (r["config"], r["bits"]) in LABELS:
            dx, dy = LABELS[(r["config"], r["bits"])]
            ax.annotate(f"{r['config']} {r['bits']}-bit", (r["m4b"]["bpt"], r["m4b"]["psnr"]), xytext=(dx, dy),
                        textcoords="offset points", ha="center", fontsize=8, color=INK_2)

    if curve:
        xs, ys = [p["bpt"] for p in curve], [p["psnr_all"] for p in curve]
        ax.plot(xs, ys, color=INK, lw=1.5, ls="--", zorder=2)
        ax.scatter(xs, ys, s=36, marker="s", color=INK, edgecolors=SURFACE, linewidths=1.5, zorder=4,
                   label="BC at lower resolution, stretched back (same memory)")
        for p in curve:
            if p["size"] != max(q["size"] for q in curve):
                ax.annotate(f"BC {p['size']}²", (p["bpt"], p["psnr_all"]), xytext=(0, -14),
                            textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    ax.scatter([bc[0]], [bc[1]], s=300, marker="*", color=INK, edgecolors=SURFACE, linewidths=2, zorder=5,
               label="BC baseline, full resolution (texconv)")
    ax.annotate(f"BC  {bc[1]:.1f} dB", bc, xytext=(-8, -16), textcoords="offset points", ha="right",
                fontsize=9, color=INK)

    ax.set_xscale("log", base=2)
    ticks = [0.5, 1, 2, 4, 8, 16, 32]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlim(0.3, 40)
    ax.set_xlabel("bits per texel, all 7 channels (log scale, lower = smaller)", color=INK_2)
    ax.set_ylabel("PSNR over all channels (dB, higher = better)", color=INK_2)
    ax.set_title("Metal016: M4 vs M4b, same configs, new training recipe", loc="left", color=INK, fontsize=12, pad=12)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK_2, fontsize=9)
    fig.text(0.01, 0.01, "Lines connect each set's best trade-offs (Pareto front); thin gray links join the same config "
             "and bit depth in M4 and M4b.\nSeed 42, 2048² material. Labels name the M4b points.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def to_markdown(rows: list[dict], bc: tuple[float, float], curve: list[dict]) -> str:
    lines = [
        "# M4b sweep — Metal016, M4 configs with the M4b recipe",
        "",
        "Generated by `train/scripts/plot_m4b.py` from `train/scripts/sweep_m4b.py` runs.",
        "M4b recipe: QAT noise only, fixed quantization range [−1, 1], 40,000 steps, loss weights normal 2 + roughness 3, "
        "seed 42.",
        "M4 = the same config and bit depth from `results/Metal016/m4/sweep` (QAT noise only, min/max range, 5,000 steps).",
        "PSNR in dB on 8-bit values.",
        "",
        f"BC baseline: {bc[0]:.0f} bpt, {bc[1]:.2f} dB over all channels. BC at the same memory: "
        + ", ".join(f"{p['size']}² = {p['bpt']:g} bpt, {p['psnr_all']:.2f} dB" for p in curve) + ".",
        "",
        "![M4 vs M4b](rd_chart.png)",
        "",
        "| Config | Grids (channels × size²) | Grid bits | bpt | PSNR all, M4 | PSNR all, M4b | Gain | "
        + " | ".join(f"{m}, M4b" for m in MAPS) + " |",
        "|---|---|---|---|---|---|---|" + "---|" * len(MAPS),
    ]
    for r in rows:
        grids = " + ".join(f"{c} × {s}²" for c, s in zip(r["channels"], r["sizes"]))
        old = f"{r['m4']['psnr']:.2f}" if r["m4"] else "–"
        gain = f"{r['m4b']['psnr'] - r['m4']['psnr']:+.2f}" if r["m4"] else "–"
        lines.append(f"| {r['config']} | {grids} | {r['bits']} | {r['m4b']['bpt']:.2f} | {old} | "
                     f"**{r['m4b']['psnr']:.2f}** | {gain} | " + " | ".join(f"{r['m4b']['maps'][m]:.2f}" for m in MAPS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = load_rows()
    bc, curve = bc_point(), bc_curve()
    plot(rows, bc, curve, M4B / "rd_chart.png")
    (M4B / "sweep.md").write_text(to_markdown(rows, bc, curve), encoding="utf-8")
    print(f"{len(rows)} results -> {M4B / 'rd_chart.png'}, {M4B / 'sweep.md'}")


if __name__ == "__main__":
    main()
