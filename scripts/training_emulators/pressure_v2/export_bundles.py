"""Export emulators of the pressure campaign as ForestFlow bundles, with the covariances cup1d needs.

    python export_bundles.py CAMPAIGN_DIR [LABEL ...]      # after `source environment.sh`

For each emulator (trained on the 30 boxes only, never on mpg_central, mpg_seed or mpg_reio):

    label                inputs besides the common five     kernel        Arinyo targets
    forest_mpg7p_ratio   kF, ln(kF_filt / kF)               Matern-5/2    snapshot by snapshot (arinyo_fixp3d)
    forest_mpg7p_u0      kF, u0                             RBF           snapshot by snapshot (arinyo_fixp3d)
    forest_mpg7p_kfilt   kF, ln kF_filt                     Matern-5/2    joint in redshift

writes ``data/gp_emulators/<label>.npz``; ``data/covariance/l1O_cov_<label>.npy`` (GP refitted without each box with the
kernel of the bundle, P1D at the original mean flux against the P1D of the Arinyo fits it was trained on) and
``data/covariance/error_terms_<label>.npz`` (:mod:`forestflow.emulator.error_terms`). The bundle must reproduce the
stored campaign predictions for mpg_central, mpg_seed and mpg_reio, or the script stops.
"""
import argparse
from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator import error_terms as T
from forestflow.emulator.arinyo_gp7 import ArinyoGP7Emulator
from forestflow.emulator.loading import load_emulator
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
from nested_pressure import INPUTS
from problem import JITTER, Problem, Spec

ROOT = Path(forestflow.__path__[0]).parent
FIXP3D_CACHE = "pressure-features/optimization_v2/training_cache.npz"
#: label -> (cache, folder of the fits, candidate)
EMULATORS = {
    "forest_mpg7p_ratio": (FIXP3D_CACHE, "fits", Spec("full", "kF_kFfilt", "E", "matern52", ratio=True)),
    "forest_mpg7p_u0": (FIXP3D_CACHE, "fits", Spec("full", "kF_u0", "E", "rbf")),
    "forest_mpg7p_kfilt": ("joint_cache.npz", "fits_joint", Spec("full", "kF_kFfilt", "A", "matern52")),
}


def physical_targets(transformed):
    out = np.array(transformed, float)
    out[:, 0], out[:, 4] = -np.exp(out[:, 0]), np.exp(out[:, 4])
    return out


def bundle(problem, state, point, metadata):
    """The GP of ``Problem.predict`` as a bundle."""
    spec, dim = problem.spec, problem.dim
    nugget = np.exp(point[dim]) if problem.tune_nugget else 1e-7
    log_inputs = [True] + [False] * (dim - 1)
    ratio_to = [None] * dim
    if spec.model == "kF_kFfilt":
        log_inputs[-1] = True
        ratio_to[-1] = dim - 2 if spec.ratio else None
    return ArinyoGP7Emulator(
        problem.center, problem.spread, problem.mean, problem.scale, problem.x[problem.rows], state["alpha"],
        np.exp(point[:dim]), nugget + JITTER, metadata, problem.labels,
        log_inputs, kernel=spec.family, intercept=state["intercept"], ratio_to=ratio_to)


def prepare():
    """Model domain, snapshots at the original mean flux and the projection of the Arinyo fits."""
    domain = load_emulator("forest_mpg_gp").metadata["model_domain"]
    archive = GadgetArchive3D(average="both")
    records = list(archive.training_data)
    for sim in ("mpg_central", "mpg_seed", "mpg_reio"):
        records += archive.get_testing_data(sim)
    snapshot = {(r["sim_label"], round(float(r["z"]), 3)): r for r in records if np.isclose(r["val_scaling"], 1)}
    snapshot.update({("mpg_central_seed", round(float(r["z"]), 3)): r for r in archive.get_central_seed_average()})
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geometry = FitGeometry.from_fitter(fitter, records[0])
    return domain, snapshot, fitter, geometry


def export(label, data, spec, point, metadata, setup, fold_points=None, root=ROOT):
    """Bundle, leave-one-out covariance (every training box left out once, the kernel fixed) and error terms.

    ``fold_points``: ``{box: hyperparameters}`` tuned without each box, instead of ``point`` (strict leave-one-out).
    """
    _, snapshot, fitter, geometry = setup
    k = geometry.k1d
    problem = Problem(data, spec)
    emulator = bundle(problem, problem.predict(point)[1], point, metadata)
    raw = data["raw"][:, [INPUTS.index(name) for name in problem.labels]]
    np.testing.assert_allclose(np.asarray(emulator.predict_physical(raw[problem.held])),
                               physical_targets(problem.predict(point)[0]), rtol=1e-6, atol=1e-8)
    emulator.save(root / f"data/gp_emulators/{label}.npz")

    batches = {}  # the linear power is the slow part: once per box

    def p1d(params, rows):
        if rows[0] not in batches:
            snaps = [snapshot[str(data["group"][i]), round(float(data["z"][i]), 3)] for i in rows]
            batches[rows[0]] = SnapshotBatch.from_snapshots(fitter, geometry, snaps)
        batch = batches[rows[0]]
        return np.asarray(predict_batch(geometry, batch, np.asarray(params))[1]), np.asarray(batch.p1d)

    def original(group):
        rows = np.flatnonzero((data["group"] == group) & np.isclose(data["flux"], 1))
        return rows[np.argsort(data["z"][rows])]

    boxes = sorted(set(data["group"][problem.rows]), key=lambda s: (not s[4:].isdigit(), s.zfill(8)))
    zz = data["z"][original(boxes[0])]
    emu, fit, sim = (np.empty((len(boxes), len(zz), len(k))) for _ in range(3))
    for i, box in enumerate(boxes):
        rows = original(box)
        assert np.array_equal(data["z"][rows], zz)
        left_out = Problem(data, Spec(box, spec.model, spec.stage, spec.family, spec.mixture, spec.ratio))
        emu[i], sim[i] = p1d(physical_targets(left_out.predict(point if fold_points is None else fold_points[box], rows)[0]), rows)
        fit[i] = p1d(data["y"][rows], rows)[0]
    seed = original("mpg_seed")
    seed_emu, seed_sim = p1d(emulator.predict_physical(raw[seed]), seed)
    seed_fit = p1d(data["y"][seed], seed)[0]
    rel = emu / fit - 1
    flat = rel.reshape(len(boxes), -1)
    np.save(root / f"data/covariance/l1O_cov_{label}.npy", {
        "emulator_label": label, "boxes": np.array(boxes), "zz": zz, "k_iMpc": k, "k_iMpc_k": k,
        "zz_zk": np.repeat(zz, len(k)), "k_iMpc_zk": np.tile(k, len(zz)),
        "cov_k": np.cov(rel.reshape(-1, len(k)).T), "cov_zk": np.cov(flat.T),
        "P1D_Mpc_orig": sim, "P1D_Mpc_sm": fit, "P1D_Mpc_emu": emu, "rel_diff": rel,
        "mask": np.ones(rel.shape[:2], bool)})
    terms = T.build_error_terms(zz, k, rel, fit / sim - 1, seed_emu / seed_fit - 1, seed_fit / seed_sim - 1)
    np.savez_compressed(root / f"data/covariance/error_terms_{label}.npz", emulator_label=label, boxes=np.array(boxes), **terms)
    print(f"{label}: length scales {np.round(emulator.length_scale, 1)}, nugget {emulator.noise2:.2e}")
    for name, cov in [(n, terms[n]) for n in T.TERMS] + [("baseline", T.sum_terms(terms, T.BASELINE_TERMS))]:
        var = np.diag(cov).reshape(len(zz), len(k))
        print(f"  {name:16s}" + "".join(f" {100 * np.sqrt(var[:, (k >= a) & (k < b)].mean()):6.2f}"
                                        for a, b in ((0.09, 1), (1, 3), (3, 5.5))))



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path)
    parser.add_argument("labels", nargs="*", help="emulators to export (default: all)")
    args = parser.parse_args()
    campaign, labels = args.campaign, args.labels or list(EMULATORS)
    setup = prepare()

    for label in labels:
        cache, folder, spec = EMULATORS[label]
        data = dict(np.load(campaign / cache))
        with np.load(campaign / folder / "full" / spec.tag / "predictions.npz") as stored:
            point, target, held = stored["point"], stored["target"], stored["rows"]
        problem = Problem(data, spec)
        # the campaign's stored predictions for the boxes it never trained on
        np.testing.assert_allclose(problem.predict(point)[0], target, rtol=1e-6, atol=1e-8)
        np.testing.assert_array_equal(problem.held, held)
        metadata = {"name": label, "model_domain": dict(setup[0]), "filtering": {"z_reion": "own"},
                    "campaign": f"{folder}/full/{spec.tag}", "groups": sorted(set(data["group"][problem.rows]))}
        export(label, data, spec, point, metadata, setup)


if __name__ == "__main__":
    main()
