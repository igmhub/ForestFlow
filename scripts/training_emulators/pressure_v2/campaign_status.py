"""Count current campaign inputs and outputs from the manifests and checkpoints."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=Path(__file__).parent / "fits")
    args = parser.parse_args()
    counts = Counter()
    for path in args.fits.glob("*/manifest.json"):
        cfg = json.loads(path.read_text())
        if not cfg.get("fallback") or cfg.get("starts") != 8:
            continue
        key = cfg["stage"], cfg["model"]
        folder = path.parent
        starts = list(folder.glob("start_*.json"))
        counts[key, "started_fits"] += 1
        counts[key, "completed_starts"] += len(starts)
        verdict = folder / "convergence.json"
        if verdict.exists():
            counts[key, "finished_fits"] += 1
            if (json.loads(verdict.read_text())["accepted"]
                    and (folder / "predictions.npz").exists()):
                counts[key, "accepted_with_predictions"] += 1
    print("stage model started_fits completed_starts finished_fits accepted_with_predictions")
    for key in sorted({key for key, _ in counts}):
        print(*key, *(counts[key, column] for column in (
            "started_fits", "completed_starts", "finished_fits", "accepted_with_predictions")))


if __name__ == "__main__":
    main()
