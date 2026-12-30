"""Production emulator with the configuration of forest_mpg7p_u0 (inputs kF and u0, RBF, stage E) and more training boxes.

    source environment.sh
    python production.py cache               # training cache with the rescaled fits of the extra boxes
    python production.py tune SET [START]    # hyperparameters of one training set (starts: warm, sobol0-4)
    python production.py compare [fixed]     # leave-one-out errors of every training set (fixed: hyperparameters of base)
    python production.py nested SET BOX ...  # hyperparameters re-tuned without each box (strict leave-one-out)
    python production.py export SET [strict] # forest_mpg_u0: bundle, leave-one-out covariance and error terms (strict: with
                                             # the hyperparameters of `nested`, written to $SCRATCH/forest_mpg_u0/strict)

SET: base (30 boxes = forest_mpg7p_u0), C (+ mpg_central), A (+ average of mpg_central and mpg_seed), CR (+ mpg_central,
mpg_reio), AR (+ average, mpg_reio). The extra boxes enter as the hypercube ones: 11 redshifts x 5 mean fluxes, and each is a fold of the
leave-one-out loss. mpg_central and mpg_seed are the same cosmology and thermal history with other phases: with both in, leaving one out
would not leave its point out, so 'CS' (both, as separate boxes) is only evaluated with the hyperparameters of C and with both left out.
Output: $SCRATCH/forest_mpg_u0/.

EMULATOR=forest_mpg_kF in the environment does the same for the control without u0 (inputs of forest_mpg_gp, Matern-5/2, the kernel with the
lowest tuning loss): it reads the cache of forest_mpg_u0 and writes to $SCRATCH/forest_mpg_kF/. Its bundle is exported with `export C strict`,
which for this label writes to the repository (with the hyperparameters re-tuned without each box in the covariance).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import forestflow
import solver
from nested_pressure import INPUTS, OUT, projection, transform_target
from problem import Problem, Spec

LABEL = os.environ.get("EMULATOR", "forest_mpg_u0")
W = Path(os.environ["SCRATCH"]) / LABEL
CACHE = Path(os.environ["SCRATCH"]) / "forest_mpg_u0/cache.npz"
CAMPAIGN = Path(os.environ["SCRATCH"]) / "pressure_campaign"
ROOT = Path(forestflow.__path__[0]).parent
SPEC = {"forest_mpg_u0": Spec("full", "kF_u0", "E", "rbf"), "forest_mpg_kF": Spec("full", "kF", "E", "matern52")}[LABEL]
SETS = {"base": (), "C": ("mpg_central",), "A": ("mpg_central_seed",), "CR": ("mpg_central", "mpg_reio"), "AR": ("mpg_central_seed", "mpg_reio"),
        "CS": ("mpg_central", "mpg_seed")}
EXTRA = ("mpg_central", "mpg_seed", "mpg_reio", "mpg_central_seed")
PER_ROW = ("lin", "growth", "raw", "y", "jac", "reference", "simulation", "group", "z", "flux")


def build_cache():
    sys.path.insert(0, str(ROOT / "scripts/fit_p3d"))
    from importlib.resources import files

    from fit_rescalings import snapshots
    from forestflow.archive.gadget_archive import GadgetArchive3D

    old = dict(np.load(CAMPAIGN / "pressure-features/optimization_v2/training_cache.npz"))
    with files("lace.archive").joinpath("mpg_thermal_histories.csv").open() as stream:
        table = np.genfromtxt(stream, delimiter=",", names=True, dtype=None, encoding="utf-8")
    history = {(r["simulation"], round(float(r["z"]), 4)): r for r in table}
    archive = GadgetArchive3D()
    n, k = int(old["n"]), old["k"]
    project, jacobian = projection(old["kk"], old["mu"], old["weights"])
    inside = (k >= 1) & (k < 5.5)
    new = {key: [old[key][:n]] for key in PER_ROW}
    for sim in EXTRA:
        source = "mpg_central" if sim == "mpg_central_seed" else sim  # same cosmology
        linear = {round(float(z), 3): i for i, z in zip(np.flatnonzero(old["group"] == source), old["z"][old["group"] == source])}
        fits = np.load(ROOT / f"data/best_arinyo/cabayol23_fixp3d_rescaled/Arinyo_fit_{sim}.npy", allow_pickle=True).item()
        table_y = {(round(float(z), 3), int(r)): np.array([fits["Arinyo"][o][i] for o in OUT])
                   for i, (z, r) in enumerate(zip(fits["z"], fits["ind_rescaling"]))}
        rows = []
        for rescaling in range(5):
            for snap in snapshots(archive, sim, rescaling):
                z = round(float(snap["z"]), 3)
                members = ("mpg_central", "mpg_seed") if sim == "mpg_central_seed" else (sim,)
                extra = {name: np.mean([history[m, round(z, 4)][name] for m in members]) for name in ("kF_filt_Mpc", "u0_eV_per_mp")}
                values = {**snap, **extra}
                y = np.array([snap["arinyo_fixp3d"][o] for o in OUT]) if rescaling == 0 else table_y[z, rescaling]
                rows.append((float(snap["z"]), float(snap["val_scaling"]), [values[i] for i in INPUTS], y,
                             np.interp(k, snap["k_iMpc"], snap["P1D_Mpc"]), linear[z]))
        rows.sort(key=lambda r: (r[0], r[1]))  # order of the hypercube rows
        z, flux, raw, y, simulation, index = (np.array(v) for v in zip(*rows))
        lin, growth = old["lin"][index], old["growth"][index]
        target = transform_target(y)
        block = dict(lin=lin, growth=growth, raw=raw, y=y, z=z, flux=flux, simulation=simulation, group=np.full(len(z), sim),
                     reference=np.asarray(project(target, lin, growth)), jac=np.asarray(jacobian(target, lin, growth))[:, inside])
        if sim != "mpg_central_seed":  # the original mean flux must be the row of the campaign cache
            a, b = np.flatnonzero(np.isclose(flux, 1)), np.flatnonzero(old["group"] == sim)
            b = b[np.argsort(old["z"][b])]
            for key in ("raw", "y", "reference", "simulation"):
                np.testing.assert_allclose(block[key][a], old[key][b], rtol=1e-9)
        assert len(z) == 55
        for key in PER_ROW:
            new[key].append(block[key])
    out = {**{key: old[key] for key in ("k", "kk", "mu", "weights")}, **{key: np.concatenate(v) for key, v in new.items()}, "n": n}
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **out)
    print("saved", CACHE, {str(g): int((out["group"] == g).sum()) for g in EXTRA})


def load(name):
    """Cache with the boxes of the set first (``n`` rows) and the other extra ones, held out, after them."""
    data = dict(np.load(CACHE))
    cube = np.arange(len(data["group"])) < int(data["n"])
    chosen = np.isin(data["group"], SETS[name])
    order = np.r_[np.flatnonzero(cube), np.flatnonzero(chosen), np.flatnonzero(~cube & ~chosen)]
    return {**data, **{key: data[key][order] for key in PER_ROW}, "n": int((cube | chosen).sum())}


def optimum(name):
    if name == "base":
        return np.array(json.loads((CAMPAIGN / "fits/full" / SPEC.tag / "convergence.json").read_text())["point"])
    records = [json.loads(p.read_text()) for p in (W / "tune").glob(f"{name}.*.json")]
    return np.array(min((r for r in records if r["loss"] is not None), key=lambda r: r["loss"])["point"])


def tune(name, start):
    problem = Problem(load(name), SPEC)
    first = optimum("base") if start == "warm" else problem.sobol_starts()[int(start[5:])]
    result = solver.descend(problem, first)
    if result["loss"] is not None and result["projected"] > solver.GRADIENT:
        result = solver.newton(problem, np.array(result["point"]))
    (W / "tune").mkdir(exist_ok=True)
    (W / "tune" / f"{name}.{start}.json").write_text(json.dumps(result))
    print(name, start, f"loss {result['loss']} gradient {result['projected']} lengths "
          f"{np.round(np.exp(result['point'][:-1]), 1)} nugget {np.exp(result['point'][-1]):.1e} {result['seconds']:.0f} s", flush=True)


BANDS = ((0.09, 1), (1, 3), (3, 5.6))


def compare(fixed=False):
    from scipy.linalg import cho_factor, cho_solve

    from grouped_gp import kernel

    for name in SETS:
        data = load(name)
        k = data["k"]
        problem = Problem(data, SPEC)
        point = optimum("base" if fixed else "C" if name == "CS" else name)
        boxes = list(problem.boxes)
        folds = [[b] for b in boxes if b not in ("mpg_central", "mpg_seed")]
        together = [b for b in boxes if b in ("mpg_central", "mpg_seed")]
        folds += [together] if together else []
        nominal = np.isclose(data["flux"], 1)
        x = problem.x[problem.rows]
        c = kernel(x, x, point[:problem.dim], SPEC.family, None)
        c.flat[::len(x) + 1] += np.exp(point[-1]) + 1e-8
        q = cho_solve(cho_factor(c), np.eye(len(x)))
        q1 = q.sum(1)
        q -= np.outer(q1, q1) / q1.sum()
        a = q @ problem.y
        error = {}
        for fold in folds:
            rows = np.flatnonzero(np.isin(data["group"][problem.rows], fold))
            residual = np.linalg.solve(q[np.ix_(rows, rows)], a[rows])
            use = nominal[problem.rows][rows]
            p1d = problem.spectra((problem.truth[rows] - residual * problem.scale)[use], problem.rows[rows][use])
            for b in fold:
                own = data["group"][problem.rows[rows][use]] == b
                error[b] = 100 * (p1d[own] / data["reference"][problem.rows[rows][use]][own] - 1)
        held = problem.held[nominal[problem.held]]
        outside = 100 * (problem.spectra(problem.predict(point, held)[0], held) / data["reference"][held] - 1)
        rms = lambda e: " ".join(f"{np.sqrt(np.mean(e[..., (k >= lo) & (k < hi)]**2)):5.2f}" for lo, hi in BANDS)
        cube = np.array([error[b] for b in boxes if b[4:].isdigit()])
        print(f"{name:5s} 30 boxes: {rms(cube)} | all k {np.sqrt(np.mean(cube**2)):.3f} median box "
              f"{np.median(np.sqrt((cube**2).mean((1, 2)))):.3f} | left out: "
              + "; ".join(f"{b[4:]} {rms(error[b])}" for b in boxes if not b[4:].isdigit())
              + " | never trained: " + "; ".join(f"{b[4:]} {rms(outside[data['group'][held] == b])}" for b in np.unique(data["group"][held])), flush=True)
        np.savez(W / f"l1o_{name}{'_fixed' if fixed else ''}.npz", k=k, **error)


def nested(name, boxes):
    """Hyperparameters tuned without BOX (from the optimum of the full set), and the prediction for it."""
    data = load(name)
    (W / "nested" / name).mkdir(parents=True, exist_ok=True)
    for box in boxes:
        problem = Problem(data, Spec(box, SPEC.model, SPEC.stage, SPEC.family))
        result = solver.descend(problem, optimum(name))
        if result["loss"] is not None and result["projected"] > solver.GRADIENT:
            result = solver.newton(problem, np.array(result["point"]))
        rows = np.flatnonzero((data["group"] == box) & np.isclose(data["flux"], 1))
        rows = rows[np.argsort(data["z"][rows])]
        target = problem.predict(np.array(result["point"]), rows)[0]
        error = problem.spectra(target, rows) / data["reference"][rows] - 1
        np.savez(W / "nested" / name / f"{box}.npz", point=result["point"], target=target, error=error, k=data["k"],
                 z=data["z"][rows], loss=result["loss"], projected=result["projected"])
        print(name, box, f"rms {100 * np.sqrt(np.mean(error**2)):.2f}% gradient {result['projected']:.1e} {result['seconds']:.0f} s", flush=True)


def export_set(name, strict=False):
    import export_bundles as E

    data, setup = load(name), E.prepare()
    problem = Problem(data, SPEC)
    metadata = {"name": LABEL, "model_domain": dict(setup[0]), "campaign": f"production/{name}",
                "groups": sorted(set(data["group"][problem.rows]))}
    options = {}
    if strict:
        options = {"root": W / "strict" if LABEL == "forest_mpg_u0" else E.ROOT, "fold_points": {b: np.load(W / "nested" / name / f"{b}.npz")["point"] for b in problem.boxes}}
        for folder in ("gp_emulators", "covariance"):
            (options["root"] / "data" / folder).mkdir(parents=True, exist_ok=True)
    E.export(LABEL, data, SPEC, optimum(name), metadata, setup, **options)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "cache":
        build_cache()
    elif task == "tune":
        tick = time.time()
        for one in sys.argv[3:] or ["warm"]:
            tune(sys.argv[2], one)
    elif task == "nested":
        nested(sys.argv[2], sys.argv[3:])
    elif task == "export":
        export_set(sys.argv[2], "strict" in sys.argv)
    else:
        compare("fixed" in sys.argv)
