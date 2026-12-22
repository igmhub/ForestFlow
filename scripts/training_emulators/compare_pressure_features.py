"""CPU JAX comparison of six MP-Gadget pressure feature sets."""
import argparse
from dataclasses import replace
import pickle
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.emulator.arinyo_gp_jax import ArinyoGPJax, covariance, fit_output, posterior
from forestflow.model.arinyo import ArinyoModel
from forestflow.emulator.training import Transf_data
from lace.cosmo.cosmology import Cosmology

COMMON = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma")
FEATURES = {
    "kF_kFfilt": ("kF_Mpc", "kF_filt_Mpc"),
    "kF_u0": ("kF_Mpc", "u0_eV_per_mp"),
    "kFfilt_u0": ("kF_filt_Mpc", "u0_eV_per_mp"),
    "kF": ("kF_Mpc",),
    "kFfilt": ("kF_filt_Mpc",),
    "u0": ("u0_eV_per_mp",),
}
OUT = tuple(ARINYO_PARAMETER_NAMES)
LINEAR_MODELS = {}


def column(rows, names, key=None):
    return np.array([[(row if key is None else row[key])[n] for n in names] for row in rows])


def project(rows, values, k):
    output = np.empty((len(rows), len(k)))
    for label in sorted({row["sim_label"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["sim_label"] == label]
        if label not in LINEAR_MODELS:
            model = ArinyoModel(Cosmology(cosmo_params_dict=rows[indices[0]]["cosmo_params"]))
            linear = model.linear.get_linear_theory(np.unique([rows[i]["z"] for i in indices]))
            LINEAR_MODELS[label] = model, linear
        model, linear = LINEAR_MODELS[label]
        for i in indices:
            output[i] = np.squeeze(model.P1D_Mpc(linear, rows[i]["z"], k, dict(zip(OUT, values[i]))))
    return output


def metrics(residual, k):
    for lo, hi in [(0.1, 1), (1, 3), (3, 5.5)]:
        r = 100 * residual[:, (k >= lo) & (k < hi)]
        print(f"  {lo:g}–{hi:g}: RMS {np.sqrt(np.mean(r**2)):.3f}%, mean {r.mean():+.3f}%, p95 |r| {np.percentile(abs(r),95):.3f}%")


def transform_target(y, inverse=False):
    y = y.copy()
    for name in ("bias", "kvav"):
        i = OUT.index(name)
        sign = -1 if name == "bias" else 1
        y[:, i] = sign * np.exp(y[:, i]) if inverse else np.log(sign * y[:, i])
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--refit-folds", action="store_true",
                        help="Refit transforms and hyperparameters within every held-out simulation fold")
    parser.add_argument("--all-rescalings", action="store_true")
    parser.add_argument("--fixed-hyperparameters-from", type=Path,
                        help="Condition on all selected rows with hyperparameters from a previous fit")
    args = parser.parse_args()
    if args.refit_folds and args.fixed_hyperparameters_from:
        parser.error("Choose either within-fold refits or transferred hyperparameters")
    args.output.mkdir(parents=True, exist_ok=True)
    with files("lace.archive").joinpath("mpg_thermal_histories.csv").open() as stream:
        thermal = np.genfromtxt(stream, delimiter=",", names=True, dtype=None, encoding="utf-8")
    lookup = {(r["simulation"], round(r["z"], 4)): r for r in thermal}
    print("Loading the archive", flush=True)
    archive = GadgetArchive3D()
    cube = [r for r in archive.training_data if args.all_rescalings or np.isclose(r["val_scaling"], 1)]
    test = [r for label in ("mpg_central", "mpg_seed", "mpg_reio") for r in archive.get_testing_data(label) if np.isclose(r["val_scaling"], 1)]
    rows = cube + test
    for row in rows:
        h = lookup[row["sim_label"], round(row["z"], 4)]
        row.update({name: h[name] for name in ("kF_filt_Mpc", "u0_eV_per_mp")})
    n = len(cube)
    group = np.array([r["sim_label"] for r in cube])
    assert len(set(group)) == 30
    y = column(rows, OUT, "arinyo_fixp3d")
    ty = transform_target(y)
    ym, ys = ty[:n].mean(0), ty[:n].std(0)
    ytrain = (ty[:n] - ym) / ys
    k = np.geomspace(0.1, 5.5, 64)
    print(f"Projecting {len(rows)} reference snapshots", flush=True)
    ref = None
    sim = np.array([np.interp(k, r["k_iMpc"], r["P1D_Mpc"]) for r in rows])
    print(f"Training on {n} rows across {len(set(group))} boxes", flush=True)
    for name, features in FEATURES.items():
        labels = COMMON + features
        raw = column(rows, labels)
        raw[:, 0] = np.log(raw[:, 0])
        xm, xs = raw[:n].mean(0), raw[:n].std(0)
        x = (raw - xm) / xs
        print(name, flush=True)
        gps = []
        if args.fixed_hyperparameters_from:
            with (args.fixed_hyperparameters_from / f"{name}.pkl").open("rb") as stream:
                previous = pickle.load(stream)
            for j, g in enumerate(previous["gp"].outputs):
                length = g.length_scale * previous["input_std"] / xs
                variance_ratio = (previous["target_std"][j] / ys[j])**2
                amplitude2, noise2 = g.amplitude2 * variance_ratio, g.noise2 * variance_ratio
                beta, weights = posterior(x[:n], ytrain[:, j], amplitude2, length, noise2,
                                          mean=g.mean, kernel=g.kernel)
                gps.append(replace(g, amplitude2=amplitude2, length_scale=length, noise2=noise2,
                                   beta=beta, weights=weights, nlml=float("nan")))
        else:
            for j in range(len(OUT)):
                gps.append(fit_output(x[:n], ytrain[:, j], n_restarts=0, maxiter=args.maxiter,
                                      mean="constant", log=print))
                print(f"  finished {OUT[j]}", flush=True)
        transform = Transf_data({
            "input_par": {label: column(cube, (label,))[:, 0] for label in labels},
            "output_par": dict(zip(OUT, y[:n].T)),
        })
        gp = ArinyoGPJax(x[:n], gps, labels, OUT, transform, {
            "training_target": "arinyo_fixp3d", "training_simulations": sorted(set(group)),
            "training_flux": "all rescalings" if args.all_rescalings else "nominal", "maxiter": args.maxiter, "mean": "constant",
        })
        loo = np.empty_like(ytrain)
        for j, g in enumerate(gps):
            K = covariance(x[:n], x[:n], g.length_scale, g.amplitude2, g.kernel)
            K.flat[::n+1] += g.noise2 + 1e-8
            # Refit the constant mean in each fold through the GLS precision.
            Q = cho_solve(cho_factor(K), np.eye(n))
            q = Q.sum(1)
            Q -= np.outer(q, q) / q.sum()
            alpha = Q @ ytrain[:, j]
            for label in np.unique(group):
                hold = np.flatnonzero(group == label)
                loo[hold, j] = ytrain[hold, j] - np.linalg.solve(Q[np.ix_(hold, hold)], alpha[hold])
        if args.refit_folds:
            for label in np.unique(group):
                hold = np.flatnonzero(group == label)
                train = np.flatnonzero(group != label)
                mean_x, scale_x = raw[train].mean(0), raw[train].std(0)
                mean_y, scale_y = ty[train].mean(0), ty[train].std(0)
                train_x = (raw[train] - mean_x) / scale_x
                train_y = (ty[train] - mean_y) / scale_y
                models = [fit_output(train_x, train_y[:, j], n_restarts=0,
                                     maxiter=args.maxiter, mean="constant")
                          for j in range(len(OUT))]
                fold = ArinyoGPJax(train_x, models, labels, OUT)
                pred_fold = fold.predict((raw[hold] - mean_x)/scale_x) * scale_y + mean_y
                loo[hold] = (pred_fold-ym)/ys
        pred = np.vstack([loo, gp.predict(x[n:])])
        if ref is None:
            ref = project(rows, y, k)
        p = project(rows, transform_target(pred * ys + ym, inverse=True), k)
        residual = p / ref - 1
        print("  strict simulation folds" if args.refit_folds else
              "  grouped conditional validation (hyperparameters fitted on full cube)")
        metrics(residual[:n], k)
        for label in ("mpg_central", "mpg_seed", "mpg_reio"):
            mask = [i for i,r in enumerate(rows) if r["sim_label"] == label]
            print(" ",label)
            metrics(residual[mask], k)
        nearest = np.min(cdist(x[n:], x[:n]), axis=1)
        # One-percent-of-training-SD derivative and curvature along each input.
        step = 0.01 * np.eye(x.shape[1])
        d1, d2 = [], []
        for v in step:
            pp, pm, p0 = gp.predict(x[n:]+v), gp.predict(x[n:]-v), gp.predict(x[n:])
            d1.append((pp-pm)/.02)
            d2.append((pp+pm-2*p0)/.0001)
        with (args.output/f"{name}.pkl").open("wb") as stream:
            pickle.dump(dict(gp=gp, input_mean=xm, input_std=xs, target_mean=ym, target_std=ys, log_inputs=("Delta2_p",)),stream)
        np.savez_compressed(args.output/f"{name}.npz", k_iMpc=k,
                            labels=[(r["sim_label"], r["z"]) for r in rows], fit_residual=residual,
                            sim_residual=p/sim-1, n_training=n, distance=nearest, derivative=d1, curvature=d2,
                            flux_scaling=[r["val_scaling"] for r in rows], refit_folds=args.refit_folds)


if __name__ == "__main__":
    main()
