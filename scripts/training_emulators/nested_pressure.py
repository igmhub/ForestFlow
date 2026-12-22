"""Nested simulation validation with a shared kernel and a grouped P1D loss."""

import argparse
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_pressure_features import COMMON, OUT, column, transform_target
from lace.cosmo.cosmology import Cosmology
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from forestflow.emulator.arinyo_gp_jax import kernel_matrix
from forestflow.model.arinyo import (
    ArinyoModel,
    arinyo_nonlinear_correction,
    arinyo_p3d_terms,
)
from forestflow.statistics.p1d import P1DIntegratorKMu

SETS = {
    "kF": ("kF_Mpc",),
    "kF_kFfilt": ("kF_Mpc", "kF_filt_Mpc"),
    "kF_u0": ("kF_Mpc", "u0_eV_per_mp"),
    "kF_kFfilt_u0": ("kF_Mpc", "kF_filt_Mpc", "u0_eV_per_mp"),
}
INPUTS = COMMON + ("kF_Mpc", "kF_filt_Mpc", "u0_eV_per_mp")
NUGGET = 1e-7

jax.config.update("jax_enable_x64", True)


def prep(path):
    from importlib.resources import files

    from forestflow.archive.gadget_archive import GadgetArchive3D

    with files("lace.archive").joinpath("mpg_thermal_histories.csv").open() as stream:
        table = np.genfromtxt(
            stream, delimiter=",", names=True, dtype=None, encoding="utf-8"
        )
    lookup = {(r["simulation"], round(r["z"], 4)): r for r in table}
    archive = GadgetArchive3D()
    cube = sorted(
        archive.training_data, key=lambda r: (r["sim_label"], r["z"], r["val_scaling"])
    )
    tests = [
        r
        for s in ("mpg_central", "mpg_seed", "mpg_reio")
        for r in archive.get_testing_data(s)
        if np.isclose(r["val_scaling"], 1)
    ]
    rows = cube + tests
    for row in rows:
        rec = lookup[row["sim_label"], round(row["z"], 4)]
        row.update({name: rec[name] for name in ("kF_filt_Mpc", "u0_eV_per_mp")})
    k = np.geomspace(0.1, 5.5, 64)
    kk, mu, weights = P1DIntegratorKMu().geometry(k)
    lin = np.empty((len(rows), *kk.shape))
    growth = np.empty(len(rows))
    group = np.array([r["sim_label"] for r in rows])
    z = np.array([r["z"] for r in rows])
    for label in np.unique(group):
        ids = np.flatnonzero(group == label)
        model = ArinyoModel(Cosmology(cosmo_params_dict=rows[ids[0]]["cosmo_params"]))
        linear = model.linear.get_linear_theory(np.unique(z[ids]))
        for zi in np.unique(z[ids]):
            use = ids[z[ids] == zi]
            lin[use] = model.linear.get_linP_Mpc(linear, zi, kk)
            growth[use] = model.linear.get_fz(linear, zi)
        print("prepared", label, flush=True)
    y = column(rows, OUT, "arinyo_fixp3d")
    args = (lin, growth)
    project, jac = projection(kk, mu, weights)
    ref = project(transform_target(y), *args)
    inds = (k >= 1) & (k < 5.5)
    jacobian = np.concatenate(
        [
            np.asarray(
                jac(
                    transform_target(y[i : i + 48]), lin[i : i + 48], growth[i : i + 48]
                )
            )[:, inds]
            for i in range(0, len(y), 48)
        ]
    )
    sim = np.array([np.interp(k, r["k_iMpc"], r["P1D_Mpc"]) for r in rows])
    assert len(cube) == 1650 and len(set(group[: len(cube)])) == 30
    np.savez_compressed(
        path,
        k=k,
        kk=kk,
        mu=mu,
        weights=weights,
        lin=lin,
        growth=growth,
        raw=column(rows, INPUTS),
        y=y,
        jac=jacobian,
        reference=ref,
        simulation=sim,
        group=group,
        z=z,
        flux=[r["val_scaling"] for r in rows],
        n=len(cube),
    )


def projection(kk, mu, weights):
    def one(t, p, f):
        v = dict(zip(OUT, t))
        v["bias"] = -jnp.exp(v["bias"])
        v["kvav"] = jnp.exp(v["kvav"])
        nonlinear = arinyo_nonlinear_correction(
            p, kk, mu, *(v[n] for n in ("q1", "q2", "kvav", "av", "bv", "kp")), xp=jnp
        )
        p3d, *_ = arinyo_p3d_terms(p, f, mu, v["bias"], v["bias_eta"], nonlinear)
        return P1DIntegratorKMu.integrate(p3d, kk, weights, xp=jnp)

    return jax.jit(jax.vmap(one)), jax.jit(
        jax.vmap(jax.jacfwd(lambda t, p, f: jnp.log(one(t, p, f)), 0))
    )


def value_grad(t, x, y, jac):
    n, d = x.shape
    scale = x / np.exp(t)
    h = np.sqrt(5 * cdist(scale, scale, "sqeuclidean"))
    a = np.exp(-h)
    K = (1 + h + h * h / 3) * a
    K.flat[:: n + 1] += 1.1e-7
    Q = cho_solve(cho_factor(K), np.eye(n))
    ix = np.arange(n).reshape(-1, 55)
    B = Q[ix[:, :, None], ix[:, None, :]]
    alpha = Q @ y
    E = np.linalg.solve(B, alpha[ix]).reshape(y.shape)
    dp = np.einsum("nka,na->nk", jac, E)
    loss = np.mean((100 * dp) ** 2)
    grad_E = np.einsum("nka,nk->na", jac, dp) * (20000 / dp.size)
    U = np.linalg.solve(B, grad_E[ix]).reshape(y.shape)
    block_q = Q.reshape(n, -1, 55).transpose(1, 0, 2)
    Uq = (block_q @ U[ix]).transpose(1, 0, 2).reshape(n, -1)
    Eq = (block_q @ E[ix]).transpose(1, 0, 2).reshape(n, -1)
    grad_K = Uq @ Eq.T - (Q @ U) @ alpha.T
    factor = grad_K * a * (5 / 3 * (1 + h))
    grad = np.array(
        [
            np.sum(
                factor * cdist(scale[:, j : j + 1], scale[:, j : j + 1], "sqeuclidean")
            )
            for j in range(d)
        ]
    )
    return loss, grad


def train(cache, out, name, maxiter, start_fold, end_fold, refine_gradient=None):
    d = np.load(cache)
    n = int(d["n"])
    labels = COMMON + SETS[name]
    raw = d["raw"][:, [INPUTS.index(x) for x in labels]]
    x = raw.copy()
    x[:, 0] = np.log(x[:, 0])
    # Production filtering study used a log filtering coordinate.
    if "kF_filt_Mpc" in labels:
        x[:, labels.index("kF_filt_Mpc")] = np.log(x[:, labels.index("kF_filt_Mpc")])
    ty = transform_target(d["y"])
    jac = d["jac"]
    groups = d["group"]
    fold_labels = ["full", *np.unique(groups[:n])]
    for fold in fold_labels[start_fold:end_fold]:
        save = out / f"{name}.{fold}.npz"
        previous = None
        if save.exists():
            if refine_gradient is None:
                continue
            with np.load(save) as record:
                if float(record["gradient"]) <= refine_gradient:
                    continue
                previous = dict(record)
        elif refine_gradient is not None:
            continue
        start = time.monotonic()
        keep = (np.arange(len(x)) < n) & (groups != fold)
        held = (np.arange(len(x)) >= n) if fold == "full" else groups == fold
        xmean, xstd = x[keep].mean(0), x[keep].std(0)
        ym, ys = ty[keep].mean(0), ty[keep].std(0)
        xx = (x - xmean) / xstd
        yy = (ty[keep] - ym) / ys
        tx, t_y, tj = xx[keep], yy, jac[keep] * ys

        def evaluate(t, tx=tx, t_y=t_y, tj=tj):
            v, g = value_grad(t, tx, t_y, tj)
            return float(v), np.asarray(g)

        init = np.log(
            np.full(xx.shape[1], 3.0) if previous is None else previous["ell"]
        )
        fit = minimize(
            evaluate,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(np.log(0.02), np.log(1e3))] * len(init),
            options={"maxiter": maxiter, "gtol": 1e-6, "ftol": 1e-8},
        )
        if previous is not None and not (
            np.isfinite(fit.fun)
            and (
                fit.fun < float(previous["objective"]) - 1e-8
                or (
                    fit.fun <= float(previous["objective"]) + 1e-8
                    and np.linalg.norm(fit.jac, np.inf) < float(previous["gradient"])
                )
            )
        ):
            print(name, fold, "previous point retained", fit.fun, flush=True)
            continue
        ell = np.exp(fit.x)
        K = kernel_matrix(xx[keep], xx[keep], ell, 1.0)
        K.flat[:: len(K) + 1] += NUGGET + 1e-8
        w = cho_solve(cho_factor(K), yy)
        pred = ym + ys * (kernel_matrix(xx[held], xx[keep], ell, 1.0) @ w)
        np.savez_compressed(
            save,
            rows=np.flatnonzero(held),
            pred=pred,
            ell=ell,
            objective=fit.fun,
            iterations=fit.nit,
            converged=fit.success,
            gradient=np.linalg.norm(fit.jac, np.inf),
        )
        if fold == "full":
            with (out / f"{name}.pkl").open("wb") as stream:
                pickle.dump(
                    {
                        "input_labels": labels,
                        "output_labels": OUT,
                        "x_train": xx[keep],
                        "weights": w,
                        "input_mean": xmean,
                        "input_std": xstd,
                        "target_mean": ym,
                        "target_std": ys,
                        "length_scale": ell,
                        "nugget": NUGGET,
                        "log_inputs": tuple(
                            i for i in labels if i in ("Delta2_p", "kF_filt_Mpc")
                        ),
                    },
                    stream,
                )
        print(
            name,
            fold,
            fit.nit,
            fit.message,
            fit.fun,
            round(time.monotonic() - start, 1),
            flush=True,
        )


def evaluate_bundle(bundle, physical_inputs):
    """Evaluate the saved shared-kernel GP at named physical inputs."""
    labels = bundle["input_labels"]
    inputs = np.broadcast_arrays(
        *(np.asarray(physical_inputs[key], dtype=float) for key in labels)
    )
    columns = [
        np.log(value) if key in bundle["log_inputs"] else value
        for key, value in zip(labels, inputs)
    ]
    x = np.column_stack([value.ravel() for value in columns])
    x = (x - bundle["input_mean"]) / bundle["input_std"]
    y = (
        kernel_matrix(x, bundle["x_train"], bundle["length_scale"], 1.0)
        @ bundle["weights"]
    )
    physical = transform_target(
        y * bundle["target_std"] + bundle["target_mean"], inverse=True
    )
    return {
        label: physical[:, i].reshape(inputs[0].shape)
        for i, label in enumerate(bundle["output_labels"])
    }


def summarize(cache, out):
    d = np.load(cache)
    n = int(d["n"])
    project, _ = projection(d["kk"], d["mu"], d["weights"])
    for name in SETS:
        files = sorted(out.glob(f"{name}.*.npz"))
        if len(files) != 31:
            raise ValueError(f"{name}: expected 31 fits, found {len(files)}")
        rows, p = [], []
        for path in files:
            with np.load(path) as a:
                rows.extend(a["rows"])
                p.extend(a["pred"])
        order = np.argsort(rows)
        np.testing.assert_array_equal(np.array(rows)[order], np.arange(len(d["group"])))
        pred = project(np.array(p)[order], d["lin"], d["growth"])
        np.savez_compressed(
            out / f"{name}.npz",
            k_iMpc=d["k"],
            labels=np.column_stack([d["group"], d["z"]]),
            fit_residual=pred / d["reference"] - 1,
            sim_residual=pred / d["simulation"] - 1,
            n_training=n,
            flux_scaling=d["flux"],
            refit_folds=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--prep", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--model", choices=SETS)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, default=31)
    p.add_argument("--refine-gradient", type=float)
    a = p.parse_args()
    if a.prep:
        prep(a.cache)
    elif a.summarize:
        summarize(a.cache, a.out)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.cache, a.out, a.model, a.maxiter, a.first, a.last, a.refine_gradient)
