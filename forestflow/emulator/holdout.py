"""Refits of GP emulator bundles without some simulations, for extrapolation tests.

:class:`TrainingRows` holds the training rows of the forest_mpg7 family once (inputs, Arinyo targets, projection
geometry, the P1D of each joint fit); :func:`refit` refits a ``forest_mpg7*`` bundle
(:class:`~forestflow.emulator.arinyo_gp7.ArinyoGP7Emulator` or :class:`~forestflow.emulator.arinyo_gp7b.ArinyoGP7bEmulator`)
on a subset of rows with the bundle's own hyperparameters (exact refit: no hyperparameter search), and
:meth:`TrainingRows.p1d_error` gives the relative P1D error of an emulator on chosen rows against their joint fit
(the smooth reference of the l1O covariances).

Used by cup1d ``scripts/validation/emulator_eval/extrapolation.py``. forest_mpg_gp (sklearn) is not refitted here:
its single-simulation leave-one-out bundles already exist.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import forestflow
from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.emulator.arinyo_gp7 import INPUT_LABELS, ArinyoGP7Emulator, filtering_inputs, simulation_z_reion

ROOT = Path(forestflow.__path__[0]).parent
FITS = ROOT / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz"
FIT_KEY = "5543333_1"


class TrainingRows:
    """Rows of the joint Arinyo fits: 30 hypercube simulations, mpg_central, mpg_seed (every mean-flux rescaling).

    Attributes: ``sims``, ``z``, ``resc`` (rescaling index, 0 = original mean flux), ``phys`` (n, 7) physical inputs in
    :data:`INPUT_LABELS` order (kF_filt_Mpc for both conventions: ``kfilt_common`` z_r = 15, ``kfilt_own`` own
    z_rei), ``params`` (n, 8) physical Arinyo coefficients, ``fit_p1d`` (n, n_k) P1D of each joint fit, ``k``.
    """

    def __init__(self, cache=None):
        """``cache``: optional ``.npz`` path for the kF_filt columns (their T0-history integrals take minutes)."""
        from forestflow.archive.gadget_archive import GadgetArchive3D
        from forestflow.fitting import ArinyoFitter
        from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch

        D = dict(np.load(FITS, allow_pickle=True))
        labels = D["labels"]
        archive = GadgetArchive3D(average="both")
        records = (list(archive.training_data) + archive.get_testing_data("mpg_central")
                   + archive.get_testing_data("mpg_seed"))
        key = lambda sim, z, resc: (str(sim), round(float(z), 3), int(resc))
        rec = {key(r["sim_label"], r["z"], r["ind_rescaling"]): r for r in records}
        self.rows = [rec[key(l[0], l[1], l[2])] for l in labels]
        self.sims = np.array([str(l[0]) for l in labels])
        self.z = np.array([float(l[1]) for l in labels])
        self.resc = np.array([int(l[2]) for l in labels])
        six = np.column_stack([np.array([r[n] for r in self.rows], float) for n in INPUT_LABELS[:6]])
        kf = {}
        if cache is not None and Path(cache).exists():
            with np.load(cache) as c:
                kf = {conv: c[conv] for conv in ("common", "own")}
        else:
            for conv, zr in (("common", None), ("own", simulation_z_reion())):
                vals = filtering_inputs(records, z_reion=zr)
                of = {key(r["sim_label"], r["z"], r["ind_rescaling"]): v for r, v in zip(records, vals)}
                kf[conv] = np.array([of[key(l[0], l[1], l[2])] for l in labels])
            if cache is not None:
                np.savez(cache, **kf)
        self.phys_by_filtering = {c: np.column_stack([six, kf[c]]) for c in kf}
        self.params = D[f"params_{FIT_KEY}"].astype(float)
        self.fit_p1d = D[f"model1_{FIT_KEY}"]
        fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
        self.geo = FitGeometry.from_fitter(fitter, self.rows[0])
        self.batch = SnapshotBatch.from_snapshots(fitter, self.geo, self.rows)
        self.k = self.geo.k1d
        self.train = self.sims != "mpg_seed"

    def phys(self, emulator):
        """Physical inputs ``(n, n_in)`` in the emulator's input order and filtering convention."""
        conv = dict(emulator.metadata.get("filtering", {})).get("z_reion")
        full = self.phys_by_filtering["own" if conv == "own" else "common"]
        return full[:, [INPUT_LABELS.index(n) for n in emulator.input_labels]]

    def p1d_error(self, emulator, idx):
        """Relative P1D error ``(len(idx), n_k)`` of ``emulator`` on rows ``idx`` against their joint fit."""
        from forestflow.fitting.jax_fitter import predict_batch

        idx = np.asarray(idx)
        ari = np.asarray(emulator.predict_physical(self.phys(emulator)[idx]))
        _, p1 = predict_batch(self.geo, self.batch.select(idx), ari)
        return np.asarray(p1) / self.fit_p1d[idx] - 1


def refit(emulator, rows: TrainingRows, keep):
    """The bundle refitted on rows ``keep`` (boolean mask) with its own hyperparameters."""
    from forestflow.emulator import arinyo_gp7b as B

    keep = np.asarray(keep, bool)
    phys = rows.phys(emulator)[keep]
    if isinstance(emulator, B.ArinyoGP7bEmulator):
        x = (B.transform_inputs(phys, emulator.input_transforms) - emulator.input_mean) / emulator.input_std
        y = (B.transform_outputs(rows.params[keep], emulator.output_transforms) - emulator.output_mean) / emulator.output_std
        hyper = {k: (np.asarray(v) if k == "length_scale" else v) for k, v in emulator.metadata["hyper"].items()}
        return B.ArinyoGP7bEmulator.fit(x, y, rows.sims[keep], emulator.input_mean, emulator.input_std,
                                        emulator.output_mean, emulator.output_std, hyper, emulator.metadata["blend"],
                                        emulator.metadata, emulator.input_transforms, emulator.output_transforms,
                                        emulator.input_labels)
    if isinstance(emulator, ArinyoGP7Emulator):
        tgt = rows.params[keep].copy()
        out = list(ARINYO_PARAMETER_NAMES)
        tgt[:, out.index("bias")] = np.log(-tgt[:, out.index("bias")])
        tgt[:, out.index("kvav")] = np.log(tgt[:, out.index("kvav")])
        return ArinyoGP7Emulator.fit(phys, tgt, emulator.input_mean, emulator.input_std, emulator.output_mean,
                                     emulator.output_std, emulator.length_scale, emulator.noise2, emulator.metadata,
                                     input_labels=emulator.input_labels)
    raise TypeError(f"no refit for {type(emulator).__name__}")
