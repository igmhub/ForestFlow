"""Arinyo fits of the mean-flux rescalings of the MP-Gadget test simulations, with the recipe of the hypercube targets.

    python scripts/fit_p3d/fit_rescalings.py SIM [--out DIR] [--rescalings 1 2 3 4]

The hypercube boxes have five mean fluxes (rescalings 0-4: optical depth times 1, 0.9, 0.95, 1.05, 1.1), all with a fit
(``arinyo_fixp3d``, scripts/fit_p3d/fit_pflux.py: kmax_3d 4.5, kmax_1d 6, 20 iterations). mpg_central, mpg_seed, mpg_reio and the
average mpg_central_seed have only rescaling 0. Here the others are fitted the same way (same minimizers and
tolerances; the objective is evaluated with the JAX version of ArinyoFitter.chi2, checked against it at every snapshot),
each from the fit of its box and redshift at rescaling 0 plus the mean change of the hypercube fits between the two rescalings.
SIM can be a hypercube box (left out of that mean), to check against its stored fits.
Writes OUT/Arinyo_fit_<SIM>.npy, format of ArinyoFitter.save_results.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from lace.archive.gadget_archive import GadgetArchive

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, _as_dict, _jnp, residuals_one

ROOT = Path(forestflow.__path__[0]).parent
OUT = ROOT / "data/best_arinyo/cabayol23_fixp3d_rescaled"


def average(central, seed):
    """As GadgetArchive3D.get_central_seed_average, for any rescaling."""
    out = []
    for c, s in zip(central, seed):
        assert np.isclose(c["z"], s["z"]) and c["ind_rescaling"] == s["ind_rescaling"]
        new = {**c, "sim_label": "mpg_central_seed"}
        for field in ("mF", "T0", "gamma", "sigT_Mpc", "kF_Mpc"):
            new[field] = 0.5 * (c[field] + s[field])
        for field in ("P1D_Mpc", "P3D_Mpc"):
            new[field] = (c["mF"]**2 * c[field] + s["mF"]**2 * s[field]) / (2 * new["mF"]**2)
        out.append(new)
    return out


def snapshots(archive, sim, rescaling):
    """Snapshots of one simulation at one rescaling, without fits for rescaling > 0."""
    if sim in archive.list_sim_cube:
        return [dict(r) for r in archive.training_data if r["sim_label"] == sim and r["ind_rescaling"] == rescaling]
    if sim == "mpg_central_seed":
        if rescaling == 0:
            return archive.get_central_seed_average()
        return average(*(snapshots(archive, s, rescaling) for s in ("mpg_central", "mpg_seed")))
    if rescaling == 0:
        return archive.get_testing_data(sim)
    return GadgetArchive.get_testing_data(archive, sim, ind_rescaling=rescaling)


def objective(geometry):
    """``f(params, snapshot batch of one)`` equal to ArinyoFitter.chi2."""
    jax, jnp = _jnp()
    g = _as_dict(geometry, jnp)
    return jax.jit(lambda p, *data: jnp.sum(residuals_one(g, p, *data, xp=jnp) ** 2))


FIELDS = ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sim")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rescalings", type=int, nargs="*", default=[1, 2, 3, 4])
    args = parser.parse_args()
    archive = GadgetArchive3D(average="both")
    names = ArinyoFitter.PARAM_NAMES
    zero = {round(float(r["z"]), 3): r["arinyo_fixp3d"] for r in snapshots(archive, args.sim, 0)}
    cube = {(r["sim_label"], round(float(r["z"]), 3), int(r["ind_rescaling"])): np.array([r["arinyo_fixp3d"][n] for n in names])
            for r in archive.training_data}
    boxes = [s for s in archive.list_sim_cube if s != args.sim and (s, 3.0, 0) in cube]

    def start(z, rescaling):
        change = np.mean([cube[s, z, rescaling] - cube[s, z, 0] for s in boxes], axis=0)
        return {n: float(zero[z][n] + change[i]) for i, n in enumerate(names)}

    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geometry = fast = None
    rows, params, before, after, success, message = [], [], [], [], [], []
    for rescaling in args.rescalings:
        for snap in snapshots(archive, args.sim, rescaling):
            tick = time.time()
            snap["arinyo_fixp3d"] = start(round(float(snap["z"]), 3), rescaling)
            geometry = geometry or FitGeometry.from_fitter(fitter, snap)
            fast = fast or objective(geometry)
            batch = SnapshotBatch.from_snapshots(fitter, geometry, [snap])  # also prepares the fitter
            data = [getattr(batch, f)[0] for f in FIELDS]
            fitter.chi2 = lambda p, data=data: (lambda v: v if np.isfinite(v) else 1e100)(float(fast(np.asarray(p, float), *data)))
            first = fitter.params_from_dict(fitter.data.ini_params)
            np.testing.assert_allclose(fitter.chi2(first), ArinyoFitter.chi2(fitter, first), rtol=1e-7)
            before.append(fitter.chi2(fitter.params_from_dict(fitter.data.ini_params)))
            result = fitter.fit_iterative(niter=20)
            rows.append(snap)
            params.append(fitter.params_to_dict(fitter.best_params))
            after.append(result.fun)
            success.append(result.success)
            message.append(result.message)
            print(f"{args.sim} {rescaling} z={snap['z']:.2f} chi2 {before[-1]:.4f} -> {after[-1]:.4f} {time.time() - tick:.0f} s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    print(fitter.save_results(
        args.out / f"Arinyo_fit_{args.sim}.npy", snapshots=rows, initial_chi2=np.array(before), chi2=np.array(after),
        success=np.array(success), message=np.array(message, dtype=object),
        arinyo={n: np.array([p[n] for p in params]) for n in fitter.PARAM_NAMES}, simulation_label=args.sim,
        postproc="Cabayol23_fixp3d"))


if __name__ == "__main__":
    main()
