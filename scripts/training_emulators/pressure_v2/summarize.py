"""Summarize accepted folds and plot mpg_reio relative to measured spectra."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

MODELS = {"kF": r"$k_F$", "kF_kFfilt": r"$k_F+k_{F,\mathrm{filt}}$",
          "kF_u0": r"$k_F+u_0$"}


def paired_box_statistics(results, draws=5000):
    """Bootstrap shared simulation IDs and retain within-box pairing."""
    reference = results["kF"]["boxes"]
    names = sorted(reference)
    rng = np.random.default_rng(72631)
    draws = rng.integers(len(names), size=(draws, len(names)))
    control = np.array([reference[name] for name in names])
    statistics = {}
    for model, result in results.items():
        scores = np.array([result["boxes"][name] for name in names])
        delta = scores - control
        differences = (np.sqrt(np.mean(scores[draws]**2, axis=1))
                       - np.sqrt(np.mean(control[draws]**2, axis=1)))
        statistics[model] = dict(
            median=np.median(scores, axis=0).tolist(),
            p90=np.percentile(scores, 90, axis=0).tolist(),
            worst_box=[names[index] for index in scores.argmax(axis=0)],
            worst_rms=scores.max(axis=0).tolist(),
            paired_delta={name: row.tolist() for name, row in zip(names, delta)},
            pooled_rms_delta=(np.sqrt(np.mean(scores**2, axis=0))
                              - np.sqrt(np.mean(control**2, axis=0))).tolist(),
            descriptive_interval=np.percentile(differences, [2.5, 97.5], axis=0).tolist())
    return statistics


def reio_components_plot(data, predictions, output, norm, cmap):
    reio = data["group"] == "mpg_reio"
    reference = data["reference"][reio]
    measured = data["simulation"][reio]
    z = data["z"][reio]
    model_delta = 100 * np.log(reference / measured)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharex=True, sharey=True,
                             layout="constrained")
    components = [(title, 100 * np.log(predictions[key][reio] / reference))
                  for key, title in MODELS.items()]
    components.append(("Arinyo fit / simulation", model_delta))
    for ax, (title, component) in zip(axes, components):
        for zi, values in sorted(zip(z, component)):
            ax.plot(data["k"], values, color=cmap(norm(zi)))
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set(xscale="log", title=title)
    fig.supxlabel(r"Comoving wavenumber $k$ [Mpc$^{-1}$]")
    fig.supylabel(r"$100\,\ln(P_{\rm numerator}/P_{\rm denominator})$")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                 label="mpg_reio redshift")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"mpg_reio_components.{suffix}", dpi=200)
    plt.close(fig)


def summarize(cache, folders, output):
    with np.load(cache) as archive:
        data = dict(archive)
    groups, k = data["group"], data["k"]
    cube = np.arange(len(groups)) < data["n"]
    nominal = np.isclose(data["flux"], 1)
    names = set(groups[cube])
    bands = [(k < 1), (k >= 1) & (k < 3), (k >= 3), np.ones_like(k, dtype=bool)]
    records = {model: {} for model in MODELS}
    for output_model, path in folders:
        config = json.loads((path / "manifest.json").read_text())
        model, fold = output_model or config["model"], config["fold"]
        if model != config["model"] and config["model"] != "kF":
            raise ValueError(f"Only the kF boundary may be reused in {model}")
        config["output_model"] = model
        config["uses_kF_boundary"] = model != config["model"]
        if fold in records[model]:
            raise ValueError(f"Duplicate selected candidate for {model} in {fold}")
        verdict = json.loads((path / "convergence.json").read_text())
        if not verdict["accepted"]:
            raise ValueError(f"Unaccepted optimization in {path}")
        with np.load(path / "predictions.npz") as fit:
            rows, spectra = fit["rows"], fit["spectra"]
            expected = np.flatnonzero(~cube if fold == "full" else groups == fold)
            if not np.array_equal(rows, expected) or not np.array_equal(fit["k"], k):
                raise ValueError(f"Unexpected held-out rows or k-grid in {path}")
            if not np.all(np.isfinite(spectra)) or np.any(spectra <= 0):
                raise ValueError(f"Invalid prediction in {path}")
            records[model][fold] = (rows, spectra, config, verdict)

    results = {}
    predictions = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True,
                             layout="constrained")
    redshifts = data["z"][groups == "mpg_reio"]
    norm = Normalize(redshifts.min(), redshifts.max())
    cmap = plt.get_cmap("viridis")
    for ax, (model, label) in zip(axes, MODELS.items()):
        fits = records[model]
        if set(fits) != names | {"full"}:
            raise ValueError(f"Incomplete folds for {model}: {sorted((names | {'full'}) - set(fits))}")
        pred = np.empty_like(data["reference"])
        for rows, spectra, _, _ in fits.values():
            pred[rows] = spectra
        predictions[model] = pred
        model_error = 100 * (pred / data["reference"] - 1)
        measured = 100 * (pred / data["simulation"] - 1)
        np.savez_compressed(output / f"{model}.npz", spectra=pred, k=k, group=groups,
                            flux=data["flux"], z=data["z"], model_error=model_error,
                            measured_error=measured, k_iMpc=k,
                            labels=np.column_stack((groups, data["z"])),
                            flux_scaling=data["flux"], fit_residual=model_error / 100,
                            sim_residual=measured / 100)

        def rms(mask, error=model_error):
            return [float(np.sqrt(np.mean(error[mask][:, band]**2))) for band in bands]

        results[model] = dict(
            cube_nominal=rms(cube & nominal), cube_all_flux=rms(cube),
            redshift_signed_bias={
                str(z): [float(model_error[cube & nominal & (data["z"] == z)][:, b].mean())
                         for b in bands]
                for z in np.unique(data["z"][cube])
            },
            boxes={name: rms((groups == name) & nominal) for name in sorted(names)},
            stress_tests={name: dict(fit=rms(groups == name),
                                     measured=rms(groups == name, measured))
                          for name in sorted(set(groups[~cube]))},
            selected={fold: fields[2] for fold, fields in fits.items()},
            convergence={fold: fields[3] for fold, fields in fits.items()})

        baseline = measured[cube & nominal]
        ax.fill_between(k, *np.percentile(baseline, [16, 84], axis=0),
                        color="#76879a", alpha=0.25, label="L1O 16–84%")
        ax.plot(k, baseline.mean(0), "--", color="#1c2d41", label="L1O mean")
        reio = groups == "mpg_reio"
        for z, line in sorted(zip(data["z"][reio], measured[reio])):
            ax.plot(k, line, color=cmap(norm(z)))
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set(xscale="log", title=label)
    axes[0].legend(frameon=False)
    fig.supxlabel(r"Comoving wavenumber $k$ [Mpc$^{-1}$]")
    fig.supylabel(r"$100(P_{\rm emu}/P_{\rm sim}-1)$ [%]")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                 label="mpg_reio redshift")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"mpg_reio_residuals.{suffix}", dpi=200)
    plt.close(fig)
    reio_components_plot(data, predictions, output, norm, cmap)
    (output / "metrics.json").write_text(json.dumps(dict(models=results, paired=paired_box_statistics(results)),
                                                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("selected", type=Path, help="Text file with one fit directory per line")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = []
    for line in args.selected.read_text().splitlines():
        if not line.strip():
            continue
        model, separator, path = line.partition("\t")
        selected.append((model, Path(path)) if separator else (None, Path(line)))
    summarize(args.cache, selected, args.output)
