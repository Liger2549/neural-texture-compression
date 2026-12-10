"""M4b step 6: re-run the M4 sweep configs with the M4b recipe (M4 results in m4/sweep stay untouched).

Recipe: QAT noise only, fixed quantization range [-1, 1] (C1), 40k steps, loss weights normal 2 + roughness 3 (D1).
4-bit runs first (the recipe was tuned on 4-bit), then 8-bit.

Runs go to results/<material>/m4b/sweep/<run>. Finished runs (eval json present) are skipped, so it can resume.
Usage (from the repo root):
    .venv\\Scripts\\python.exe train/scripts/sweep_m4b.py
"""
import subprocess
import sys
from pathlib import Path

from sweep_m4 import CONFIGS, SEED  # same configs and seed as M4

PY = sys.executable
SCRIPTS = Path(__file__).resolve().parent
MILESTONE = "m4b/sweep"
OUT = Path("results/Metal016") / MILESTONE
BITS = [4, 8]
RECIPE = ["--steps", "40000", "--grid-range", "1", "--loss-weights", "roughness=3"]


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    for b in BITS:
        for name, (channels, sizes) in CONFIGS.items():
            run_name = f"{name}_q{b}"
            if not (OUT / run_name / "train.json").exists():
                run([PY, str(SCRIPTS / "train_ntc.py"), "--milestone", MILESTONE, "--run", run_name,
                     "--channels", *map(str, channels), "--sizes", *map(str, sizes),
                     "--seed", str(SEED), "--log-every", "5000", "--grid-bits", str(b), *RECIPE])
            if not (OUT / run_name / f"eval_q{b}.json").exists():
                run([PY, str(SCRIPTS / "eval_ntc.py"), "--milestone", MILESTONE, "--run", run_name,
                     "--grid-bits", str(b)])
    print("sweep done", flush=True)


if __name__ == "__main__":
    main()
