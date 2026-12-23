"""Train ``forest_mpg7`` (seven-input Arinyo GP, :mod:`forestflow.emulator.arinyo_gp7`) and its leave-one-out covariance.

    python scripts/training_emulators/train_forest_mpg7.py [--no-optimize]

1. Training rows: the 30 hypercube simulations (all mean-flux rescalings) and mpg_central; targets: the joint-redshift
   Arinyo fits in ``data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz``.
2. Inputs: the six of ``forest_mpg_gp`` (same standardization) plus ``ln kF_filt_Mpc`` (filtering scale from each
   simulation's T0 snapshots, :mod:`forestflow.emulator.filtering`), standardized over the training rows.
3. Hyperparameters (7 length scales, nugget) minimize the grouped leave-one-simulation-out error on ln P1D at
   k = 1-5.5 /Mpc, linearized with the exact Jacobian of the projection (start: the values of the validation study).
4. Writes ``data/gp_emulators/forest_mpg7.npz`` and ``data/covariance/l1O_cov_forest_mpg7.npy`` (exact refit without
   each hypercube simulation, P1D at its original mean flux vs the P1D of its joint fit, k < 6 /Mpc), and prints the
   leave-one-out summary (validation study: k 1-3 0.42/0.99/1.8 %, k 3-5.5 0.60/1.11/3.1 %).

Why the reference is the P1D of the Arinyo fit and not the simulation P1D
------------------------------------------------------------------------
The covariance enters the likelihood as the emulator error on a SMOOTH model P1D compared with the data. The simulation
P1D carries the cosmic variance of one realization (box size, seed), which is not an emulator error and must not be
counted: the fit to the simulation removes that noise. Measured 2026-12-19: fit/sim rms 0.98 / 0.59 / 0.71 % at
k 0.1-1 / 1-3 / 3-5.5 /Mpc for every emulator (it is the same simulations); emu/fit is what the emulator adds
(forest_mpg_gp 2.76 / 2.96 / 3.64 %, forest_mpg7 0.65 / 0.73 / 1.08 %). What this reference leaves out is the error of the
Arinyo model itself (the part of fit/sim that is not noise); separating it needs paired seeds (mpg_central vs mpg_seed).
"""
import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.emulator import filtering as F
from forestflow.emulator.arinyo_gp7 import (INPUT_LABELS, LOG_INPUTS, ArinyoGP7Emulator, filtering_inputs, matern52,
                                            simulation_z_reion)
from forestflow.emulator.loading import load_emulator
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, model_one, predict_batch, _as_dict

ROOT = Path(forestflow.__path__[0]).parent
FITS = ROOT / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz"
FIT_KEY = "5543333_1"
# hyperparameters of the validation study (z_r = 15), the optimizer start
ELL0 = np.array([6.9, 43.8, 4.5, 29.2, 35.5, 17.0, 30.6])
NOISE0 = 5.7e-6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-optimize", action="store_true", help="keep the study's hyperparameters")
    p.add_argument("--tlim", type=float, default=900.0, help="time limit of the hyperparameter search (s)")
    p.add_argument("--z-reion", choices=("common", "own"), default="common",
                   help="kF_filt heating onset: common z_r = 15 (forest_mpg7) or each simulation's own z_rei "
                        "(data/mpg_reionization.csv; forest_mpg7a, kF_filt then sampled in inference)")
    p.add_argument("--nugget", type=float, default=None,
                   help="fix the nugget (only the length scales are optimized). Optimized freely, the nugget runs to "
                        "its 1e-7 bound and the GP reproduces mpg_central's cosmic variance (problems.md #26)")
    p.add_argument("--name", default=None, help="bundle label (default forest_mpg7, or forest_mpg7a with --z-reion own)")
    args = p.parse_args()
    name = args.name or ("forest_mpg7a" if args.z_reion == "own" else "forest_mpg7")
    import jax
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl
    jax.config.update("jax_enable_x64", True)
    t_start = time.time()

    # ---------------------------------------------------------------- data
    D = dict(np.load(FITS, allow_pickle=True))
    labels = D["labels"]
    archive = GadgetArchive3D(average="both")
    records = list(archive.training_data) + archive.get_testing_data("mpg_central") + archive.get_testing_data("mpg_seed")
    key = lambda sim, z, resc: (str(sim), round(float(z), 3), int(resc))
    rec = {key(r["sim_label"], r["z"], r["ind_rescaling"]): r for r in records}
    rows = [rec[key(l[0], l[1], l[2])] for l in labels]
    sims = np.array([str(l[0]) for l in labels])
    z = np.array([float(l[1]) for l in labels])
    resc = np.array([int(l[2]) for l in labels])
    train = sims != "mpg_seed"
    kfilt = filtering_inputs(records, z_reion=simulation_z_reion() if args.z_reion == "own" else None)
    kf_of = {key(r["sim_label"], r["z"], r["ind_rescaling"]): v for r, v in zip(records, kfilt)}
    phys = np.column_stack([np.array([r[n] for r in rows], float) for n in INPUT_LABELS[:6]]
                           + [np.array([kf_of[key(l[0], l[1], l[2])] for l in labels])])

    tr6 = load_emulator("forest_mpg_gp").transform
    out_names = list(ARINYO_PARAMETER_NAMES)
    om = np.array([tr6.stand_output["mean"][n] for n in out_names])
    osd = np.array([tr6.stand_output["std"][n] for n in out_names])
    params = D[f"params_{FIT_KEY}"].astype(float)
    tgt = params.copy()
    tgt[:, 0], tgt[:, 4] = np.log(-params[:, 0]), np.log(params[:, 4])
    logk = np.log(phys[train, 6])
    im = np.array([tr6.stand_input["mean"][n] for n in INPUT_LABELS[:6]] + [logk.mean()])
    isd = np.array([tr6.stand_input["std"][n] for n in INPUT_LABELS[:6]] + [logk.std()])
    tin = np.column_stack([np.log(phys[:, i]) if LOG_INPUTS[i] else phys[:, i] for i in range(7)])
    x = (tin - im) / isd
    y = (tgt - om) / osd
    print(f"[{time.time()-t_start:5.0f}s] {len(x)} rows, {train.sum()} for training", flush=True)

    # ---------------------------------------------------------------- geometry and Jacobian of ln P1D
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geo = FitGeometry.from_fitter(fitter, rows[0])
    batch = SnapshotBatch.from_snapshots(fitter, geo, rows)
    k = geo.k1d
    ksel = (k >= 1) & (k < 5.5)
    gj = _as_dict(geo, jnp)
    omj, osdj = jnp.asarray(om), jnp.asarray(osd)

    def physical(t, xp):
        p = t * osd + om if xp is np else t * osdj + omj
        if xp is np:
            p = p.copy(); p[..., 0] = -np.exp(p[..., 0]); p[..., 4] = np.exp(p[..., 4]); return p
        return p.at[0].set(-jnp.exp(p[0])).at[4].set(jnp.exp(p[4]))

    def lnp1d(yt, linP3, linP1, fz):
        return jnp.log(model_one(gj, physical(yt, jnp), linP3, linP1, fz, xp=jnp)[1])[ksel]

    hyper = np.r_[np.log(ELL0), np.log(NOISE0 if args.nugget is None else args.nugget)]
    nugget_bounds = (np.log(1e-7), 0.0) if args.nugget is None else (np.log(args.nugget),) * 2
    if not args.no_optimize:
        from scipy.optimize import minimize
        from forestflow.emulator.arinyo_gp_jax import group_index
        jac = jax.jit(jax.vmap(jax.jacfwd(lnp1d)))
        it = np.flatnonzero(train)
        J = np.concatenate([np.asarray(jac(*(jnp.asarray(a[it[i:i + 128]]) for a in (y, batch.linP3, batch.linP1, batch.fz))))
                            for i in range(0, len(it), 128)])
        Jt = jnp.asarray(J)
        idx, msk = group_index(sims[train])
        idx, msk = jnp.asarray(idx), jnp.asarray(msk)
        xj, yj = jnp.asarray(x[train]), jnp.asarray(y[train])
        n = len(it)

        def loss(t):
            K = matern52(xj, xj, jnp.exp(t[:7]), xp=jnp) + (jnp.exp(t[7]) + 1e-10) * jnp.eye(n)
            L = jnp.linalg.cholesky(K)
            Kinv = jsl.cho_solve((L, True), jnp.eye(n))
            A = Kinv @ yj

            def one(ii, m):
                B = jnp.where(m[:, None] & m[None, :], Kinv[ii][:, ii], jnp.eye(len(ii)))
                return jnp.where(m[:, None], jnp.linalg.solve(B, jnp.where(m[:, None], A[ii], 0.0)), 0.0)
            E = jax.vmap(one)(idx, msk)
            E = jnp.zeros_like(yj).at[idx.reshape(-1)].add(E.reshape(-1, 8) * msk.reshape(-1, 1))
            # in %^2: at ~1e-4 the gradient falls below L-BFGS-B's pgtol and the search never moves
            return 1e4 * jnp.mean(jnp.einsum("nka,na->nk", Jt, E) ** 2)

        vg = jax.jit(jax.value_and_grad(loss))
        best = [np.inf, hyper]

        def f(t):
            v, g = vg(jnp.asarray(t))
            if float(v) < best[0]:
                best[:] = [float(v), np.array(t)]
            if time.time() - t_start > args.tlim:
                raise StopIteration
            return float(v), np.asarray(g)
        print(f"[{time.time()-t_start:5.0f}s] start loss {f(hyper)[0]:.6g}", flush=True)
        try:
            r = minimize(f, hyper, jac=True, method="L-BFGS-B",
                     bounds=[(np.log(1e-2), np.log(1e3))] * 7 + [nugget_bounds], options=dict(maxiter=400))
            print(f"L-BFGS-B: {r.message} ({r.nit} iterations)", flush=True)
        except StopIteration:
            print("time limit reached, best point kept")
        hyper = best[1]
        print(f"[{time.time()-t_start:5.0f}s] loss {best[0]:.6g}", flush=True)
    ell, noise2 = np.exp(hyper[:7]), float(np.exp(hyper[7]))
    print("length scales", dict(zip(INPUT_LABELS, np.round(ell, 2))), f"nugget {noise2:.2e}")

    # ---------------------------------------------------------------- bundle
    meta6 = load_emulator("forest_mpg_gp").metadata
    metadata = {
        "name": name, "fit_key": f"joint_{FIT_KEY}", "fits_file": str(FITS.relative_to(ROOT)),
        "model_domain": dict(meta6["model_domain"]),
        "filtering": {"z_hold": F.Z_HOLD, "z_reion": "own" if args.z_reion == "own" else F.Z_REION, "mu": F.MU,
                      "n_nodes_training": F.N_NODES_TRAINING},
        "kernel": "matern52 (unit amplitude, shared)", "length_scale": ell.tolist(), "noise2": noise2,
        "groups": sorted(set(sims[train])),
    }
    emu = ArinyoGP7Emulator.fit(phys[train], tgt[train], im, isd, om, osd, ell, noise2, metadata)
    path = ROOT / f"data/gp_emulators/{name}.npz"
    emu.save(path)
    print("saved", path)

    # ---------------------------------------------------------------- leave-one-out and covariance
    groups = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
    fit1 = D[f"model1_{FIT_KEY}"]
    zz = np.array(sorted(set(z)))
    rel = np.zeros((len(groups), len(zz), len(k)))
    orig = np.zeros_like(rel); sm = np.zeros_like(rel); emup = np.zeros_like(rel)
    mask = np.zeros(rel.shape[:2], bool)
    for ig, g in enumerate(groups):
        keep = train & (sims != g)
        held = np.flatnonzero((sims == g) & (resc == 0))
        e = ArinyoGP7Emulator.fit(phys[keep], tgt[keep], im, isd, om, osd, ell, noise2, metadata)
        ari = np.asarray(e.predict_physical(phys[held]))
        _, p1 = predict_batch(geo, batch.select(held), ari)
        for j, h in enumerate(held):
            iz = int(np.argmin(abs(zz - z[h])))
            emup[ig, iz], sm[ig, iz], orig[ig, iz] = np.asarray(p1)[j], fit1[h], D["p1d"][h]
            rel[ig, iz] = np.asarray(p1)[j] / fit1[h] - 1
            mask[ig, iz] = True
    rms = lambda a, s: 100 * np.sqrt(np.mean(a[..., s] ** 2))
    for lab, s in (("k 1-3", (k >= 1) & (k < 3)), ("k 3-5.5", (k >= 3) & (k < 5.5))):
        per = [rms(rel[ig][mask[ig]], s) for ig in range(len(groups))]
        print(f"leave-one-out P1D {lab}: median {np.median(per):.2f} 84th {np.percentile(per, 84):.2f} max {max(per):.2f} %")
    rel_zk = rel.reshape(len(groups), -1)
    cov = {
        "emulator_label": name, "zz": zz, "k_iMpc": k, "k_iMpc_k": k,
        "zz_zk": np.repeat(zz, len(k)), "k_iMpc_zk": np.tile(k, len(zz)),
        "cov_k": np.cov(rel.reshape(-1, len(k)).T), "cov_zk": np.cov(rel_zk.T),
        "P1D_Mpc_orig": orig, "P1D_Mpc_sm": sm, "P1D_Mpc_emu": emup, "rel_diff": rel, "mask": mask,
    }
    cpath = ROOT / f"data/covariance/l1O_cov_{name}.npy"
    np.save(cpath, cov, allow_pickle=True)
    print("saved", cpath, f"[{time.time()-t_start:.0f}s]")


if __name__ == "__main__":
    main()
