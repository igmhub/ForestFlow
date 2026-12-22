"""Run the staged optimization and architecture comparisons on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from validate_cache import validate

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("kF", "kF_kFfilt", "kF_u0")


def run_fold(cache, digest, fold, stage_limit, architecture, logs, env, resume):
    candidates = []

    def fit(model, stage, family="matern52", extra=None, warm=None):
        tag = ".".join(filter(None, (fold, model, stage, family, extra)))
        command = [sys.executable, "-u", str(HERE / "fit_fold.py"), str(cache),
                   model, fold, "--stage", stage, "--family", family, "--fallback"]
        if extra:
            command.append(f"--{extra}")
        if warm:
            command.extend(["--warm-start", str(warm)])
        logfile = logs / f"{tag}.log"
        with logfile.open("a") as out:
            subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT,
                           check=True)
        last_line = logfile.read_text().splitlines()[-1]
        prefix = "FIT_DIRECTORY "
        if not last_line.startswith(prefix):
            raise RuntimeError(f"No emitted fit directory for {tag}")
        folder = Path(last_line.removeprefix(prefix))
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["cache"] != digest or manifest["fold"] != fold:
            raise RuntimeError(f"Unexpected manifest for {tag}")
        return folder

    for model in MODELS:
        previous, completed_stage = resume.get((fold, model), (None, ""))
        completed = "ABCDE".index(completed_stage) + 1 if completed_stage else 0
        for stage in "ABCDE"[completed : "ABCDE".index(stage_limit) + 1]:
            previous = fit(model, stage, warm=previous)
        candidates.append(previous)
        if not architecture:
            continue
        for family in ("matern32", "rbf"):
            candidates.append(fit(model, "E", family=family, warm=previous))
        if model != "kF":
            candidates.append(fit(model, "E", extra="mixture", warm=previous))
        if model == "kF_kFfilt":
            candidates.append(fit(model, "E", extra="ratio"))
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fold", action="append", help="Repeat to limit the run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--through", choices=list("ABCDE"), default="E")
    parser.add_argument("--architectures", action="store_true")
    parser.add_argument("--resume-from", type=Path, action="append", default=[],
                        help="Reuse an explicitly verified accepted stage bundle")
    parser.add_argument("--logs", type=Path, default=HERE / "campaign_logs")
    args = parser.parse_args()
    if args.architectures and args.through != "E":
        parser.error("--architectures requires stage E")
    args.logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", JAX_PLATFORMS="cpu")
    with np.load(args.cache) as data:
        folds = [*validate(data), "full"]
    if args.fold:
        if set(args.fold) - set(folds):
            parser.error("Unknown outer fold")
        folds = list(dict.fromkeys(args.fold))
    digest = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    resume = {}
    for path in args.resume_from:
        cfg = json.loads((path / "manifest.json").read_text())
        verdict = json.loads((path / "convergence.json").read_text())
        if (cfg["cache"] != digest or cfg["fold"] not in folds or
                cfg["model"] not in MODELS or cfg["stage"] > args.through
                or cfg["family"] != "matern52" or cfg["mixture"] or cfg["ratio"]
                or cfg["starts"] != 8 or not verdict["accepted"]
                or not (path / "predictions.npz").is_file()):
            parser.error(f"Incompatible or unaccepted stage bundle {path}")
        key = cfg["fold"], cfg["model"]
        if key in resume:
            parser.error(f"Duplicate resume bundle for {key}")
        resume[key] = path.resolve(), cfg["stage"]
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_fold, args.cache, digest, fold, args.through,
                                   args.architectures, args.logs, env, resume): fold for fold in folds}
        for task in as_completed(pending):
            fold = pending[task]
            try:
                outputs = task.result()
                (args.logs / f"{fold}.candidates.txt").write_text(
                    "".join(f"{path}\n" for path in outputs))
                print(fold, len(outputs), "candidate fits", flush=True)
            except Exception as exc:
                print(fold, exc, file=sys.stderr, flush=True)
                failures.append(fold)
    if failures:
        raise SystemExit(f"Failed folds {failures}")
    (args.logs / "candidates.txt").write_text("".join(
        (args.logs / f"{fold}.candidates.txt").read_text() for fold in folds))


if __name__ == "__main__":
    main()
