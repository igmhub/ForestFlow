"""Campaign progress from the saved verdicts: python campaign_status.py FITS [--list candidates.txt]

Expected: 31 splits x (12 stage E candidates + 12 stage A-D ablations). ``--list`` writes the stage E directories
once all 372 are accepted, and fails otherwise.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

FOLDS = [f"mpg_{i}" for i in range(30)] + ["full"]
KERNELS = {"kF": ("matern52", "matern32", "rbf")}
KERNELS["kF_u0"] = KERNELS["kF"] + ("matern52.mixture",)
KERNELS["kF_kFfilt"] = KERNELS["kF_u0"] + ("matern52.ratio",)
STAGE_E = [f"{model}.E.{kernel}" for model, kernels in KERNELS.items() for kernel in kernels]
ABLATIONS = [f"{model}.{stage}.matern52" for model in KERNELS for stage in "ABCD"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--list", type=Path)
    args = parser.parse_args()
    table, unresolved, ready = Counter(), [], []
    strict = loose = 0
    for fold in FOLDS:
        for tag in STAGE_E + ABLATIONS:
            folder = args.fits / fold / tag
            verdict = folder / "convergence.json"
            if not verdict.exists() or not (folder / "predictions.npz").exists():
                table[tag, "missing"] += 1
                continue
            record = json.loads(verdict.read_text())
            table[tag, "accepted" if record["accepted"] else "unresolved"] += 1
            if not record["accepted"]:
                unresolved.append(f"{fold}/{tag}")
                continue
            gain = record["probe"]["base"] - record["probe"]["best_probe"]
            strict, loose = strict + (gain <= 1e-8), loose + (gain > 1e-8)
            if tag in STAGE_E:
                ready.append(folder.resolve())
    for tag in STAGE_E + ABLATIONS:
        print(f"{tag:28s}", *(f"{state} {table[tag, state]:2d}" for state in ("accepted", "unresolved", "missing")))
    print(f"stage E accepted {len(ready)}/{len(FOLDS) * len(STAGE_E)}; unresolved: {unresolved}")
    print(f"accepted fits meeting the 1e-8 probe tolerance: {strict}; only the roundoff tolerance: {loose}")
    if args.list:
        if len(ready) != len(FOLDS) * len(STAGE_E):
            raise SystemExit("stage E is incomplete: no candidate list written")
        args.list.write_text("".join(f"{path}\n" for path in ready))


if __name__ == "__main__":
    main()
