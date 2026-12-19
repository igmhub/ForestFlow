"""Refit the Arinyo coefficients of every MP-Gadget training snapshot (and mpg_central, mpg_seed) with the batched
JAX fitter (forestflow.fitting.jax_fitter), for one pair of scale cuts.

    python scripts/fit_p3d/fit_archive_jax.py --kmax-1d 7 --kmax-3d 4.5 --out data/best_arinyo/jax_k3d4.5_k1d7

Starts: the stored arinyo_fixp3d fit (kmax_1d 6, kmax_3d 4.5), the model defaults and, after a first pass, the fit of
the neighbouring redshift of the same simulation; the best is kept. Writes one Arinyo_fit_<sim>.npy per simulation
(same payload as ArinyoFitter.save_results, readable by GadgetArchive3D.add_arinyo_fixp3d) and a summary
fit_summary.npz (labels, chi2, parameters, P3D/P1D model and data on the fitted grid for the residual checks).
"""
import argparse
import time
from pathlib import Path

import numpy as np

from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, fit_batch, predict_batch

DEFAULT = np.array([-0.18, -0.23, 0.4, 0.0, 0.58, 0.29, 1.55, 10.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kmax-1d", type=float, default=7.0)
    parser.add_argument("--kmax-3d", type=float, default=4.5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-iter", type=int, default=300)
    parser.add_argument("--sims", nargs="*", default=None, help="subset of simulation labels (default: all)")
    args = parser.parse_args()
    t0 = time.time()
    archive = GadgetArchive3D(average="both")
    snaps = list(archive.training_data)
    for label in ("mpg_central", "mpg_seed"):
        snaps += archive.get_testing_data(label)
    if args.sims:
        snaps = [s for s in snaps if s["sim_label"] in args.sims]
    fitter = ArinyoFitter(kmax_3d=args.kmax_3d, kmax_1d=args.kmax_1d)
    geometry = FitGeometry.from_fitter(fitter, snaps[0])
    batch = SnapshotBatch.from_snapshots(fitter, geometry, snaps, log=print)
    print(f"prepared {len(snaps)} snapshots in {time.time() - t0:.0f}s", flush=True)
    result = fit_batch(geometry, batch, [batch.initial, DEFAULT], n_iter=args.n_iter, log=print)
    # second pass: start from the best fit of the neighbouring redshift of the same simulation/rescaling
    key = [(l[0], l[2], l[3], l[4]) for l in batch.labels]
    z = np.array([l[1] for l in batch.labels])
    neighbour = result["params"].copy()
    for i in range(len(snaps)):
        same = [j for j in range(len(snaps)) if key[j] == key[i] and j != i]
        if same:
            j = same[int(np.argmin(np.abs(z[same] - z[i])))]
            neighbour[i] = result["params"][j]
    second = fit_batch(geometry, batch, [result["params"], neighbour], n_iter=args.n_iter, log=print)
    params, chi2 = second["params"], second["chi2"]
    chi2_stored = result["chi2_start"][:, 0]
    model3, model1 = predict_batch(geometry, batch, params)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "fit_summary.npz", labels=np.array(batch.labels, dtype=object), chi2=chi2,
             chi2_stored_start=chi2_stored, params=params, names=np.array(result["names"]),
             at_bound=second["at_bound"], k1d=geometry.k1d, p1d=batch.p1d, model_p1d=model1, mask1=batch.mask1,
             std1=batch.std1, p3d=batch.p3d, model_p3d=model3, mask3=batch.mask3, std3=batch.std3,
             p3d_shape=np.array(geometry.p3d_shape), k_bin_edges=fitter.k_bin_edges_fit, mu_bin_edges=fitter.mu_bin_edges,
             kmax_1d=args.kmax_1d, kmax_3d=args.kmax_3d, allow_pickle=True)
    for label in sorted({l[0] for l in batch.labels}):
        idx = [i for i, l in enumerate(batch.labels) if l[0] == label]
        fitter.save_results(
            args.out / f"Arinyo_fit_{label}.npy", snapshots=[snaps[i] for i in idx],
            initial_chi2=chi2_stored[idx], chi2=chi2[idx], success=np.isfinite(chi2[idx]),
            message=np.array([f"jax LM, kmax_1d {args.kmax_1d}, kmax_3d {args.kmax_3d}"] * len(idx), dtype=object),
            arinyo={n: params[idx, k] for k, n in enumerate(result["names"])}, simulation_label=label,
            postproc="Cabayol23_fixp3d")
    print(f"done in {time.time() - t0:.0f}s; median chi2 {np.median(chi2):.4f}; at a bound: "
          f"{dict(zip(result['names'], second['at_bound'].mean(0).round(3)))}", flush=True)


if __name__ == "__main__":
    main()
