"""Run every stage and architecture of one outer fold on one node, reusing verified checkpoints.

python run_fold.py CACHE FOLD --out DIR [--legacy FITS] [--workers 16]

Layout: DIR/<fold>/<model>.<stage>.<architecture>/{manifest,<attempt>,convergence}.json, predictions.npz. Attempts are
written when they end, so a killed job resumes from its last attempt. A start already run elsewhere with the same
cache, candidate and objective code (``--legacy``) is reused after its loss is recomputed.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import time
from collections import OrderedDict
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

import solver
from problem import Problem, Spec, math_hashes

DATA, PROBLEMS = {}, OrderedDict()
MODELS = ("kF", "kF_kFfilt", "kF_u0")


def initialize(cache):
    with np.load(cache) as archive:
        DATA.update(archive)


def problem_for(spec):
    if spec not in PROBLEMS:
        PROBLEMS[spec] = Problem(DATA, spec)
        while len(PROBLEMS) > 3:
            PROBLEMS.popitem(last=False)
    PROBLEMS.move_to_end(spec)
    return PROBLEMS[spec]


def work(spec, task, *args):
    """Executed in a worker process."""
    problem = problem_for(spec)
    if task == "verify":
        value, gradient = problem.evaluate(args[0])
        return float(value), solver.projected(np.asarray(args[0]), gradient, problem.low, problem.high)
    if task == "starts":
        return problem.designed_starts(), problem.sobol_starts(), problem.wide_starts()
    if task == "transfer":
        return problem.transfer(np.asarray(args[0]), args[1])
    if task == "control":
        return problem.from_control(np.asarray(args[0]), args[1])
    if task == "finalize":
        return finalize(problem, *args)
    return getattr(solver, task)(problem, *args)


def finalize(problem, folder, good):
    """Held-out predictions of the accepted point; spread of the predictions of the tied independent optima."""
    point = np.asarray(good[0]["point"])
    target, state = problem.predict(point)
    spectra = problem.spectra(target)
    if not np.all(np.isfinite(spectra)) or np.any(spectra <= 0):
        raise ValueError("invalid held-out spectra")
    ties = [100 * np.log(problem.spectra(problem.predict(np.asarray(r["point"]))[0]) / spectra) for r in good[1:]]
    tie = dict(max=float(max(np.abs(t).max() for t in ties)), rms=float(max(np.sqrt(np.mean(t**2)) for t in ties))) \
        if ties else None
    temporary = Path(folder) / f"predictions.{os.getpid()}.tmp.npz"
    np.savez_compressed(temporary, rows=problem.held, spectra=spectra, target=target, k=problem.data["k"],
                        x_train=problem.x[problem.rows], center=problem.center, spread=problem.spread,
                        mean=problem.mean, scale=problem.scale, point=point, labels=problem.labels,
                        boxes=problem.boxes, inner=problem.box_scores(point), **state)
    temporary.replace(Path(folder) / "predictions.npz")
    return tie


def problem_starts(points, n=24):
    """Points between consecutive pairs of the wide sequence: not used by any descent."""
    return [(points[2 * i] + points[2 * i + 1]) / 2 for i in range(n)]


def write(path, content):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(content, indent=1, allow_nan=False))
    temporary.replace(path)


class Fold:
    def __init__(self, cache, fold, out, legacy, pool):
        self.fold, self.pool, self.digest = fold, pool, hashlib.sha256(cache.read_bytes()).hexdigest()
        self.out = out / fold
        self.hashes = math_hashes()
        self.legacy = []
        for path in sorted(legacy.glob("*/manifest.json")) if legacy else []:
            manifest = json.loads(path.read_text())
            if (manifest.get("fold") == fold and manifest.get("cache") == self.digest
                    and all(manifest.get(k) == v for k, v in self.hashes.items())):
                self.legacy.append((manifest, path.parent))

    def call(self, spec, task, *args):
        return self.pool.submit(work, spec, task, *args)

    def fit(self, spec, extra):
        """Optimize one candidate. ``extra``: named additional starts from this fold's own earlier optima."""
        folder = self.out / spec.tag
        folder.mkdir(parents=True, exist_ok=True)
        manifest = dict(asdict(spec), cache=self.digest, **self.hashes)
        path = folder / "manifest.json"
        if path.exists():
            old = json.loads(path.read_text())
            if any(old.get(k) != v for k, v in manifest.items()):
                raise RuntimeError(f"{folder} belongs to another cache, candidate or objective")
        write(path, dict(manifest, packages={n: version(n) for n in ("numpy", "scipy", "jax", "cma")}))
        verdict = folder / "convergence.json"
        if verdict.exists() and (folder / "predictions.npz").exists():
            done = json.loads(verdict.read_text())
            if done["accepted"]:
                return done
        tick = time.monotonic()
        starts, spares, wide = self.call(spec, "starts").result()
        old = [(d, json.loads(p.read_text())) for m, d in self.legacy if spec.matches(m)
               for p in sorted(d.glob("start_*.json"))]
        records = []

        def attempts(jobs):
            """jobs: (label, root, task, start, *args); all run at once."""
            pending = []
            for label, root, task, start, *args in jobs:
                file = folder / f"{label}.json"
                if file.exists():
                    records.append(json.loads(file.read_text()))
                    continue
                reuse = [(d, r) for d, r in old if task == "descend" and r["loss"] is not None
                         and np.allclose(r["start"], start, rtol=0, atol=1e-10)]
                if reuse:
                    source, found = reuse[0]
                    value, size = self.call(spec, "verify", found["point"]).result()
                    if abs(value - np.log(found["loss"])) < 1e-6:
                        found = dict(found, label=label, root=root, reused=source.name, projected=size)
                        write(file, found)
                        records.append(found)
                        continue
                pending.append((label, root, file, self.call(spec, task, start, *args)))
            for label, root, file, future in pending:
                result = dict(future.result(), label=label, root=root)
                write(file, result)
                records.append(result)

        def polish(window=1.01):
            """Newton on the best point of every root near the lowest loss until each passes or stalls."""
            for turn in range(3):
                lowest, good = solver.passing(records)
                if lowest is None:
                    return
                jobs = []
                for root in {r["root"] for r in records}:
                    if root in {r["root"] for r in good}:
                        continue
                    mine = [r for r in records if r["root"] == root and r["loss"] is not None]
                    if mine:
                        top = min(mine, key=lambda r: r["loss"])
                        if top["loss"] <= lowest * window:
                            label = f"{root}.newton{sum(r['method'] == 'newton' for r in mine)}"
                            jobs.append((label, root, "newton", top["point"]))
                if not jobs:
                    return
                attempts(sorted(jobs))

        def independent():
            return len({r["root"] for r in solver.passing(records)[1]})

        attempts([(name, name, "descend", start) for name, start in {**extra, **starts}.items()])
        invalid = sum(r["loss"] is None for r in records)
        spare = iter(enumerate(spares[5:], 5))
        while invalid:  # replace starts at which the objective is undefined
            batch = [(f"sobol{i}", f"sobol{i}", "descend", p) for (i, p), _ in zip(spare, range(invalid))]
            if not batch:
                break
            before = len(records)
            attempts(batch)
            invalid = sum(r["loss"] is None for r in records[before:])
        polish()
        if independent() < 2:
            top = min((r for r in records if r["loss"] is not None), key=lambda r: r["loss"])
            attempts([(f"{top['root']}.trust", top["root"], "trust_region", top["point"])])
            polish()
        if independent() < 2:
            attempts([(f"sobol{i}", f"sobol{i}", "descend", p) for (i, p), _ in zip(spare, range(8))])
            polish()
        if independent() < 2:
            attempts([(f"cma{seed}", f"cma{seed}", "evolve", p, seed)
                      for (_, p), seed in zip(spare, (872, 981))])
            polish()
        if independent() < 2:  # the RBF optimum often has lengths of 100-400, beyond the box of the plan
            attempts([(f"wide{i}", f"wide{i}", "descend", p) for i, p in enumerate(wide[:32])])
            polish()
        if independent() < 2:  # several competing minima: search wider, with the same acceptance rule
            seeds = (1093, 2741, 3359, 4177)
            attempts([(f"cma{seed}", f"cma{seed}", "evolve", p, seed) for seed, (_, p) in zip(seeds, spare)]
                     + [(f"sobol{i}", f"sobol{i}", "descend", p) for i, p in spare])
            polish()
        if independent() < 2:
            attempts([(f"wide{i}", f"wide{i}", "descend", p) for i, p in enumerate(wide) if i >= 32])
            polish()
        if independent() < 2:  # last resort: 24 global searches, each from its own point
            attempts([(f"cma{5000 + i}", f"cma{5000 + i}", "evolve", p, 5000 + i)
                      for i, p in enumerate(problem_starts(wide))])
            polish()
        report = None
        for turn in range(6):
            lowest, good = solver.passing(records)
            if not good:
                break
            report = self.call(spec, "probe", good[0]["point"]).result()
            if not report["improved"]:
                break
            root = good[0]["root"]
            attempts([(f"{root}.repair{turn}", root, "descend", report["better_point"])])
            polish()
        lowest, good = solver.passing(records)
        roots = {}
        for r in good:
            roots.setdefault(r["root"], r)
        accepted = bool(report and not report["improved"] and len(roots) >= 2
                        and abs(report["base"] - np.log(good[0]["loss"])) <= report["tolerance"]
                        and report["projected"] <= solver.GRADIENT and report["tolerance"] < 1e-5)
        top = good[0] if good else min((r for r in records if r["loss"] is not None), key=lambda r: r["loss"])
        result = dict({k: top[k] for k in ("point", "loss", "projected", "method", "label", "root")},
                      accepted=accepted, independent=sorted(roots), lowest=lowest, probe=report,
                      attempts=len(records), reused=sum("reused" in r for r in records),
                      invalid=sum(r["loss"] is None for r in records),
                      basins=sorted({round(r["loss"], 4) for r in records
                                     if r["loss"] is not None and r["projected"] <= solver.GRADIENT}),
                      cpu_seconds=sum(r["seconds"] for r in records), wall=time.monotonic() - tick)
        result["tied_prediction_percent"] = self.call(spec, "finalize", str(folder),
                                                      list(roots.values()) or [top]).result()
        write(verdict, result)
        print(f"{self.fold} {spec.tag} accepted={accepted} loss={top['loss']:.6f} proj={result['projected']:.1e} "
              f"roots={len(roots)} attempts={len(records)} reused={result['reused']} wall={result['wall']:.0f}s",
              flush=True)
        return result

    def warm(self, spec, source, result, task="transfer"):
        return self.call(spec, task, result["point"], source).result()

    def run(self, stages="ABCDE"):
        threads = ThreadPoolExecutor(32)
        ladder = {(model, stage): Future() for model in MODELS for stage in stages}

        def chain(model):
            """Stages in order; each stage of an extended model also receives the kF-only optimum of that stage."""
            previous = None
            for stage in stages:
                try:
                    spec, extra = Spec(self.fold, model, stage), {}
                    if previous:
                        extra["warm"] = self.warm(spec, *previous)
                    if model != "kF":
                        extra["control"] = self.warm(spec, *ladder["kF", stage].result(), task="control")
                    previous = (spec, self.fit(spec, extra))
                    ladder[model, stage].set_result(previous)
                except BaseException as error:
                    for later in stages[stages.index(stage):]:
                        ladder[model, later].set_exception(error)
                    raise

        for model in MODELS:
            threads.submit(chain, model)
        extra_fits = []

        def variant(model, **options):
            spec = Spec(self.fold, model, "E", **options)
            source = ladder[model, "E"].result()
            extra = {}
            if not spec.ratio:
                extra["warm"] = self.warm(spec, *source)
            if model != "kF":
                control = (controls[spec.family].result() if spec.family != "matern52" else ladder["kF", "E"].result())
                extra["control"] = self.warm(spec, *control, task="control")
            return spec, self.fit(spec, extra)

        controls = {}
        if "E" in stages:
            for family in ("matern32", "rbf"):
                controls[family] = threads.submit(variant, "kF", family=family)
                extra_fits.append(controls[family])
                extra_fits += [threads.submit(variant, m, family=family) for m in MODELS[1:]]
            extra_fits += [threads.submit(variant, m, mixture=True) for m in MODELS[1:]]
            extra_fits.append(threads.submit(variant, "kF_kFfilt", ratio=True))
        results = [f.result() for f in [*ladder.values(), *extra_fits]]
        return {spec.tag: r["accepted"] for spec, r in results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fold")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--stages", default="ABCDE")
    args = parser.parse_args()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context, initializer=initialize,
                             initargs=(args.cache,)) as pool:
        status = Fold(args.cache, args.fold, args.out, args.legacy, pool).run(args.stages)
    failed = sorted(tag for tag, ok in status.items() if not ok)
    write(args.out / args.fold / "status.json", dict(fits=len(status), unresolved=failed))
    print(f"FOLD {args.fold}: {len(status) - len(failed)}/{len(status)} accepted; unresolved: {failed}", flush=True)


if __name__ == "__main__":
    main()
