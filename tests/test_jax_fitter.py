"""The JAX batched Arinyo objective equals ArinyoFitter.chi2, and the batched fit does not worsen a stored fit."""
import numpy as np
import pytest

pytest.importorskip("jax")


@pytest.fixture(scope="module")
def setup():
    from forestflow.archive import GadgetArchive3D
    from forestflow.fitting import ArinyoFitter
    from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch

    archive = GadgetArchive3D()
    snaps = [s for s in archive.training_data if s["sim_label"] == "mpg_10"][::20][:3]
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geometry = FitGeometry.from_fitter(fitter, snaps[0])
    batch = SnapshotBatch.from_snapshots(fitter, geometry, snaps)
    return fitter, snaps, geometry, batch


def test_chi2_matches_numpy(setup):
    from forestflow.fitting.jax_fitter import chi2_batch

    fitter, snaps, geometry, batch = setup
    jax_chi2 = chi2_batch(geometry, batch, batch.initial)
    for i, snap in enumerate(snaps):
        fitter.prepare_simulation(snap, is_mpg=True)
        assert jax_chi2[i] == pytest.approx(fitter.chi2(fitter.params_from_dict(fitter.data.ini_params)), rel=1e-7)


def test_fit_improves_on_stored(setup):
    from forestflow.fitting.jax_fitter import chi2_batch, fit_batch

    _, _, geometry, batch = setup
    result = fit_batch(geometry, batch, [batch.initial], n_iter=50)
    assert np.all(result["chi2"] <= chi2_batch(geometry, batch, batch.initial) + 1e-10)
