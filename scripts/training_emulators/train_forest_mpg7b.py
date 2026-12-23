"""Train ``forest_mpg7b`` (:mod:`forestflow.emulator.arinyo_gp7b`), its leave-one-out covariance, and the edge test.

    python scripts/training_emulators/train_forest_mpg7b.py [--no-optimize] [--tlim 1500] [--edge-only]

1. Training rows and targets as forest_mpg7 (30 hypercube simulations with all mean-flux rescalings, mpg_central;
   joint-redshift Arinyo fits), with the forest_mpg7b input and output transforms.
2. Hyperparameters (7 length scales, residual amplitude, per-simulation offset variance, nugget; sigma_beta2 fixed)
   minimize the grouped leave-one-simulation-out error on ln P1D at k = 1-5.5 /Mpc, linearized with the exact
   Jacobian of the projection (as forest_mpg7). The linear mean is refitted without each held-out simulation
   (it is part of the kernel). Length scales are bounded below by 0.5 training sd.
3. Blend: d0 = 2 x the largest distance, over the training rows of the hypercube simulations, to the nearest row
   of another simulation (what a held-out simulation sees), width 0.1 d0, soft-min h 0.025 d0: w >= 0.9999 for
   every held-out simulation, so the blend acts only beyond the training cloud.
4. Writes ``data/gp_emulators/forest_mpg7b.npz`` and ``data/covariance/l1O_cov_forest_mpg7b.npy`` (same layout as
   forest_mpg7's: exact refit without each hypercube simulation, P1D at its original mean flux vs its joint fit).
5. Edge test (also alone with ``--edge-only``): simulations at the corners of the training set held out (one at a
   time: the 3 lowest and 3 highest n_p, the 2 lowest and 2 highest Delta2_p; together: the 6 highest n_p, the 6
   lowest n_p), forest_mpg7 and forest_mpg7b refitted with fixed hyperparameters, P1D error of the held-out
   snapshots. Written to ``data/gp_emulators/forest_mpg7b_edge_test.json``.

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
import json
import time
from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.emulator import arinyo_gp7b as B
from forestflow.emulator.arinyo_gp7 import INPUT_LABELS, LOG_INPUTS, ArinyoGP7Emulator, filtering_inputs
from forestflow.emulator.loading import load_emulator
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, model_one, predict_batch, _as_dict

ROOT = Path(forestflow.__path__[0]).parent
FITS = ROOT / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz"
FIT_KEY = "5543333_1"
SIGMA_BETA2 = 25.0
# start: forest_mpg7 length scales, residual amplitude, offset variance, nugget
ELL0 = np.array([6.9, 43.8, 4.5, 29.2, 35.5, 17.0, 30.6])


def hyper0_bounds(n_in, nugget_min):
    """Start and bounds of [ln length scales (n_in), ln amplitude2, ln sim2, ln noise2]."""
    hyper = np.r_[np.log(ELL0[:n_in]), np.log(0.1), np.log(1e-4), np.log(max(1e-5, nugget_min))]
    bounds = ([(np.log(0.5), np.log(1e3))] * n_in
              + [(np.log(1e-4), np.log(1e2)), (np.log(1e-8), 0.0), (np.log(nugget_min), np.log(1e-1))])
    return hyper, bounds


def hyper_dict(t, sigma_beta2=SIGMA_BETA2):
    t = np.asarray(t, float)
    n = len(t) - 3
    return {"length_scale": np.exp(t[:n]), "amplitude2": float(np.exp(t[n])), "sim2": float(np.exp(t[n + 1])),
            "noise2": float(np.exp(t[n + 2])), "sigma_beta2": sigma_beta2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-optimize", action="store_true")
    p.add_argument("--tlim", type=float, default=1500.0)
    p.add_argument("--edge-only", action="store_true", help="only the old edge test, with the saved bundle")
    p.add_argument("--edge", action="store_true", help="also the old edge test (7 inputs only; superseded by cup1d "
                   "scripts/validation/emulator_eval/extrapolation.py)")
    p.add_argument("--input-set", choices=("six", "seven"), default="six",
                   help="six: the inputs of forest_mpg_gp (forest_mpg7b); seven: + kF_filt_Mpc (forest_mpg7ab)")
    p.add_argument("--z-reion", choices=("common", "own"), default="own",
                   help="kF_filt convention with --input-set seven: own z_rei (forest_mpg7ab, kF_filt sampled) or z_r = 15")
    p.add_argument("--nugget-min", type=float, default=1e-5,
                   help="lower bound of the nugget: free, it runs to its bound and the GP reproduces mpg_central's "
                        "cosmic variance (problems.md #26)")
    p.add_argument("--name", default="forest_mpg7b", help="bundle name (variants for the step-by-step comparison)")
    p.add_argument("--inputs", choices=("lntau", "mF"), default="lntau", help="mean-flux input: ln tau_eff or mF")
    p.add_argument("--outputs", choices=("log", "mid", "mpg7"), default="mid",
                   help="log of every one-signed coefficient, or forest_mpg7's (bias and kvav only)")
    p.add_argument("--sigma-beta2", type=float, default=SIGMA_BETA2, help="prior variance of the linear mean (0: none)")
    p.add_argument("--sim-offset", action="store_true", help="add the per-simulation offset term (no gain, 2026-12-19)")
    p.add_argument("--blend", action="store_true", help="switch the residual GP off far from the training rows "
                   "(made the derivatives worse, 2026-12-19; default: no blend, the residual GP everywhere)")
    args = p.parse_args()
    import jax
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl
    jax.config.update("jax_enable_x64", True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    # ---------------------------------------------------------------- data (as forest_mpg7)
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
    from forestflow.emulator.arinyo_gp7 import simulation_z_reion
    kfilt = filtering_inputs(records, z_reion=simulation_z_reion() if args.z_reion == "own" else None)
    n_in = 6 if args.input_set == "six" else 7
    in_labels = tuple(INPUT_LABELS[:n_in])
    kf_of = {key(r["sim_label"], r["z"], r["ind_rescaling"]): v for r, v in zip(records, kfilt)}
    phys = np.column_stack([np.array([r[n] for r in rows], float) for n in INPUT_LABELS[:6]]
                           + [np.array([kf_of[key(l[0], l[1], l[2])] for l in labels])])
    params = D[f"params_{FIT_KEY}"].astype(float)

    in_kinds = (B.INPUT_TRANSFORMS if args.inputs == "lntau" else B.INPUT_TRANSFORMS_MPG7)[:n_in]
    phys = phys[:, :n_in]
    out_kinds = {"log": B.OUTPUT_TRANSFORMS, "mid": B.OUTPUT_TRANSFORMS_MID, "mpg7": B.OUTPUT_TRANSFORMS_MPG7}[args.outputs]
    kinds = {"input_transforms": in_kinds, "output_transforms": out_kinds}
    sb2 = args.sigma_beta2
    hyper0, bounds = hyper0_bounds(n_in, args.nugget_min)
    if not args.sim_offset:
        bounds[n_in + 1] = (np.log(1e-12), np.log(1e-12) + 1e-9)
    print(f"variant {args.name}: inputs {in_kinds}, outputs {out_kinds}, sigma_beta2 {sb2}, "
          f"sim offset {args.sim_offset}", flush=True)
    tin = np.asarray(B.transform_inputs(phys, in_kinds))
    im, isd = tin[train].mean(0), tin[train].std(0)
    tout = B.transform_outputs(params, out_kinds)
    om, osd = tout[train].mean(0), tout[train].std(0)
    x, y = (tin - im) / isd, (tout - om) / osd
    sim_codes = np.unique(sims, return_inverse=True)[1]
    log(f"{len(x)} rows, {train.sum()} for training")

    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geo = FitGeometry.from_fitter(fitter, rows[0])
    batch = SnapshotBatch.from_snapshots(fitter, geo, rows)
    k = geo.k1d
    ksel = (k >= 1) & (k < 5.5)
    gj = _as_dict(geo, jnp)
    omj, osdj = jnp.asarray(om), jnp.asarray(osd)
    meta7 = load_emulator("forest_mpg7").metadata
    path = ROOT / f"data/gp_emulators/{args.name}.npz"

    if not args.edge_only:
        def lnp1d(yt, linP3, linP1, fz):
            return jnp.log(model_one(gj, B.physical_outputs(yt * osdj + omj, out_kinds, xp=jnp), linP3, linP1, fz, xp=jnp)[1])[ksel]

        hyper = hyper0.copy()
        if sb2 == 0:  # no linear mean: start from forest_mpg7 (unit amplitude, its nugget)
            hyper[n_in], hyper[n_in + 2] = 0.0, np.log(max(5.7e-6, args.nugget_min))
        if not args.sim_offset:
            hyper[n_in + 1] = bounds[n_in + 1][0]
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
            xj, yj, sj = jnp.asarray(x[train]), jnp.asarray(y[train]), jnp.asarray(sim_codes[train])
            n = len(it)

            def loss(t):
                K = B.ArinyoGP7bEmulator.training_covariance(xj, sj, jnp.exp(t[:n_in]), jnp.exp(t[n_in]),
                                                            jnp.exp(t[n_in + 1]), jnp.exp(t[n_in + 2]) + 1e-10, sb2, xp=jnp)
                L = jnp.linalg.cholesky(K)
                Kinv = jsl.cho_solve((L, True), jnp.eye(n))
                A = Kinv @ yj

                def one(ii, m):
                    Bm = jnp.where(m[:, None] & m[None, :], Kinv[ii][:, ii], jnp.eye(len(ii)))
                    return jnp.where(m[:, None], jnp.linalg.solve(Bm, jnp.where(m[:, None], A[ii], 0.0)), 0.0)
                E = jax.vmap(one)(idx, msk)
                E = jnp.zeros_like(yj).at[idx.reshape(-1)].add(E.reshape(-1, 8) * msk.reshape(-1, 1))
                # in %^2: at ~1e-4 the gradient falls below L-BFGS-B's pgtol and the search barely moves
                return 1e4 * jnp.mean(jnp.einsum("nka,na->nk", Jt, E) ** 2)

            vg = jax.jit(jax.value_and_grad(loss))
            best = [np.inf, hyper]

            def f(t):
                v, g = vg(jnp.asarray(t))
                v, g = float(v), np.asarray(g)
                if time.time() - t0 > args.tlim:
                    raise StopIteration
                if not (np.isfinite(v) and np.all(np.isfinite(g))):
                    return 1e3, np.zeros_like(g)  # failed Cholesky: a wall the line search backs off from
                if v < best[0]:
                    best[:] = [v, np.array(t)]
                return v, g
            log(f"start loss {f(hyper)[0]:.6g} (rms ln P1D L1O error {np.sqrt(best[0]):.3f} %)")
            try:
                res = minimize(f, hyper, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=400))
                log(f"L-BFGS-B: {res.message} ({res.nit} iterations, {res.nfev} evaluations)")
            except StopIteration:
                log("time limit reached, best point kept")
            hyper = best[1]
            log(f"loss {best[0]:.6g} (rms ln P1D L1O error {np.sqrt(best[0]):.3f} %)")
        h = hyper_dict(hyper, sb2)
        print("length scales", dict(zip(in_labels, np.round(h["length_scale"], 2))),
              f"amplitude2 {h['amplitude2']:.3g} sim2 {h['sim2']:.3g} noise2 {h['noise2']:.3g}")

        # ------------------------------------------------------------ blend calibration
        hc = train & np.char.startswith(sims.astype(str), "mpg_") & np.array([s[4:].isdigit() for s in sims])
        dmin = np.full(len(x), np.inf)
        for g in np.unique(sims[hc]):
            a, b = np.flatnonzero(sims == g), np.flatnonzero(train & (sims != g))
            d = np.sqrt(((x[a][:, None, :] - x[b][None, :, :]) ** 2).sum(-1)).min(1)
            dmin[a] = d
        p99, dmax = float(np.percentile(dmin[hc], 99)), float(dmin[hc].max())
        # w >= 0.9999 at the largest held-out distance: held-out simulations always see the full GP
        blend = {"d0": 2.0 * dmax, "width": 0.2 * dmax, "soft_h": 0.05 * dmax}
        if not args.blend:
            blend = {"d0": float("inf"), "width": 1.0, "soft_h": 1.0}
        print(f"held-out distance to the other simulations (training sd): median {np.median(dmin[hc]):.3f}, "
              f"99th {p99:.3f}, max {dmin[hc].max():.3f}; blend {blend}")

        metadata = {"name": args.name, "variant": {"inputs": args.inputs, "outputs": args.outputs,
                    "sigma_beta2": sb2, "sim_offset": args.sim_offset, "input_set": args.input_set,
                    "nugget_min": args.nugget_min}, "fit_key": f"joint_{FIT_KEY}", "fits_file": str(FITS.relative_to(ROOT)),
                    "model_domain": dict(meta7["model_domain"]),
                    "filtering": {**meta7["filtering"], "z_reion": "own" if args.z_reion == "own" else meta7["filtering"]["z_reion"]},
                    "input_transforms": list(in_kinds), "output_transforms": list(out_kinds),
                    "groups": sorted(set(sims[train]))}
        emu = B.ArinyoGP7bEmulator.fit(x[train], y[train], sims[train], im, isd, om, osd, h, blend, metadata, **kinds, input_labels=in_labels)
        emu.save(path)
        log(f"saved {path}")

        # ------------------------------------------------------------ leave-one-out covariance
        groups = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
        fit1 = D[f"model1_{FIT_KEY}"]
        zz = np.array(sorted(set(z)))
        rel = np.zeros((len(groups), len(zz), len(k)))
        orig, sm, emup = np.zeros_like(rel), np.zeros_like(rel), np.zeros_like(rel)
        mask = np.zeros(rel.shape[:2], bool)
        for ig, g in enumerate(groups):
            keep = train & (sims != g)
            held = np.flatnonzero((sims == g) & (resc == 0))
            e = B.ArinyoGP7bEmulator.fit(x[keep], y[keep], sims[keep], im, isd, om, osd, h, blend, metadata, **kinds, input_labels=in_labels)
            _, p1 = predict_batch(geo, batch.select(held), np.asarray(e.predict_physical(phys[held])))
            for j, hh in enumerate(held):
                iz = int(np.argmin(abs(zz - z[hh])))
                emup[ig, iz], sm[ig, iz], orig[ig, iz] = np.asarray(p1)[j], fit1[hh], D["p1d"][hh]
                rel[ig, iz] = np.asarray(p1)[j] / fit1[hh] - 1
                mask[ig, iz] = True
        rms = lambda a, s: 100 * np.sqrt(np.mean(a[..., s] ** 2))
        for lab, s in (("k 1-3", (k >= 1) & (k < 3)), ("k 3-5.5", (k >= 3) & (k < 5.5))):
            per = [rms(rel[ig][mask[ig]], s) for ig in range(len(groups))]
            print(f"leave-one-out P1D {lab}: median {np.median(per):.2f} 84th {np.percentile(per, 84):.2f} max {max(per):.2f} %")
        cov = {"emulator_label": args.name, "zz": zz, "k_iMpc": k, "k_iMpc_k": k,
               "zz_zk": np.repeat(zz, len(k)), "k_iMpc_zk": np.tile(k, len(zz)),
               "cov_k": np.cov(rel.reshape(-1, len(k)).T), "cov_zk": np.cov(rel.reshape(len(groups), -1).T),
               "P1D_Mpc_orig": orig, "P1D_Mpc_sm": sm, "P1D_Mpc_emu": emup, "rel_diff": rel, "mask": mask}
        cpath = ROOT / f"data/covariance/l1O_cov_{args.name}.npy"
        np.save(cpath, cov, allow_pickle=True)
        log(f"saved {cpath}")

    # ---------------------------------------------------------------- edge test (old; 7 inputs)
    if not (args.edge or args.edge_only):
        return
    emu7b = B.ArinyoGP7bEmulator.load(path)
    h = {k_: (np.asarray(v) if k_ == "length_scale" else v) for k_, v in emu7b.metadata["hyper"].items()}
    blend = emu7b.metadata["blend"]
    e7 = load_emulator("forest_mpg7")
    tr6 = load_emulator("forest_mpg_gp").transform
    out7 = list(ARINYO_PARAMETER_NAMES)
    om7 = np.array([tr6.stand_output["mean"][n] for n in out7])
    osd7 = np.array([tr6.stand_output["std"][n] for n in out7])
    tgt7 = params.copy()
    tgt7[:, 0], tgt7[:, 4] = np.log(-params[:, 0]), np.log(params[:, 4])
    hcs = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
    i3 = {s: np.flatnonzero((sims == s) & (resc == 0))[np.argmin(abs(z[(sims == s) & (resc == 0)] - 3.0))] for s in hcs}
    n_p = {s: phys[i3[s], 1] for s in hcs}
    d2p = {s: phys[i3[s], 0] for s in hcs}
    by_np, by_d2 = sorted(hcs, key=n_p.get), sorted(hcs, key=d2p.get)
    sets = ([("n_p low " + s, [s]) for s in by_np[:3]] + [("n_p high " + s, [s]) for s in by_np[-3:]]
            + [("Delta2_p low " + s, [s]) for s in by_d2[:2]] + [("Delta2_p high " + s, [s]) for s in by_d2[-2:]]
            + [("6 highest n_p together", by_np[-6:]), ("6 lowest n_p together", by_np[:6])])
    fit1 = D[f"model1_{FIT_KEY}"]
    bands = {"k 1-3": (k >= 1) & (k < 3), "k 3-5.5": (k >= 3) & (k < 5.5)}
    results = []
    for name, out_sims in sets:
        keep = train & ~np.isin(sims, out_sims)
        held = np.flatnonzero(np.isin(sims, out_sims) & (resc == 0))
        m7 = ArinyoGP7Emulator.fit(phys[keep], tgt7[keep], e7.input_mean, e7.input_std, om7, osd7, e7.length_scale,
                                   e7.noise2, e7.metadata)
        m7b = B.ArinyoGP7bEmulator.fit(x[keep], y[keep], sims[keep], im, isd, om, osd, h, blend, emu7b.metadata,
                                       input_transforms=emu7b.input_transforms, output_transforms=emu7b.output_transforms)
        row_out = {"set": name, "n_snapshots": int(len(held))}
        for lab, m in (("forest_mpg7", m7), ("forest_mpg7b", m7b)):
            _, p1 = predict_batch(geo, batch.select(held), np.asarray(m.predict_physical(phys[held])))
            r = np.asarray(p1) / fit1[held] - 1
            for bl, s in bands.items():
                row_out[f"{lab} {bl}"] = float(100 * np.sqrt(np.mean(r[:, s] ** 2)))
        if True:
            st = m7b.numerical_state()
            row_out["forest_mpg7b mean w"] = float(np.mean(st.parts(st.standardized(phys[held]))[2]))
        results.append(row_out)
        print(f"{name:30s} " + "  ".join(f"{kk.split(' ', 1)[1] if kk.startswith('forest') else kk} {v:.2f}"
                                          for kk, v in row_out.items() if kk not in ("set",)), flush=True)
    jpath = ROOT / f"data/gp_emulators/{args.name}_edge_test.json"
    json.dump(results, open(jpath, "w"), indent=1)
    log(f"saved {jpath}")


if __name__ == "__main__":
    main()
