"""Figures and numbers of the campaign README and results page.

python make_report.py CAMPAIGN OUT     (CAMPAIGN: fits/, fits_joint/, results/{fixp3d,joint}/, both caches)

Errors are 100 (P1D emulator / reference - 1) on 64 log-spaced k in 0.1-5.5 1/Mpc at nominal mean flux. "Procedure" =
kernel chosen in each outer fold from the inner loss only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cup1d.models.igm.mean_flux_measurements import get_mean_flux_measurements

from campaign_status import FOLDS, STAGE_E

MODELS = {"kF": r"$k_F$", "kF_kFfilt": r"$k_F+k_{\rm F,filt}$", "kF_u0": r"$k_F+u_0$"}
COLORS = {"kF": "#5b6770", "kF_kFfilt": "#0072b2", "kF_u0": "#d55e00"}
BOXES = FOLDS[:30]
STRESS = ("mpg_central", "mpg_seed", "mpg_reio")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--histories", type=Path, required=True, help="LaCE mpg_thermal_histories.csv")
    args = parser.parse_args()
    root, out = args.campaign, args.output
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    caches = {"fixp3d": root / "pressure-features/optimization_v2/training_cache.npz", "joint": root / "joint_cache.npz"}
    data = {name: dict(np.load(path)) for name, path in caches.items()}
    base = data["fixp3d"]
    k, group, z = base["k"], base["group"], base["z"]
    nominal = np.isclose(base["flux"], 1)
    cube = np.arange(len(group)) < base["n"]
    bands = [k < 1, (k >= 1) & (k < 3), k >= 3, k > 0]
    dirs = {"fixp3d": root / "fits", "joint": root / "fits_joint"}

    def gather(paths):
        spectra = np.full_like(base["reference"], np.nan)
        for path in paths:
            with np.load(path / "predictions.npz") as fit:
                spectra[fit["rows"]] = fit["spectra"]
        return spectra

    def boxes(spectra, reference):
        error = 100 * (spectra / reference - 1)
        return np.array([[np.sqrt(np.mean(error[(group == s) & nominal][:, b]**2)) for b in bands] for s in BOXES])

    def numbers(spectra, target):
        result = {}
        for name, reference in (("fit", data[target]["reference"]), ("simulation", base["simulation"])):
            table = boxes(spectra, reference)
            error = 100 * (spectra / reference - 1)
            result[name] = dict(
                pooled=np.sqrt((table**2).mean(0)).tolist(), median=np.median(table, 0).tolist(),
                p90=np.percentile(table, 90, axis=0).tolist(), worst=[BOXES[table[:, 3].argmax()], float(table[:, 3].max())],
                stress={s: [float(np.sqrt(np.mean(error[group == s][:, b]**2))) for b in bands] for s in STRESS})
        return result

    draws = np.random.default_rng(72631).integers(30, size=(5000, 30))

    def compare(a, b, ra, rb):
        x, y = boxes(a, ra)**2, boxes(b, rb)**2
        delta = np.sqrt(x[draws].mean(1)) - np.sqrt(y[draws].mean(1))
        return dict(delta=(np.sqrt(x.mean(0)) - np.sqrt(y.mean(0))).tolist(),
                    interval=np.percentile(delta, [2.5, 97.5], axis=0).tolist(), better=(x < y).sum(0).tolist())

    report = dict(bands=["0.1-1", "1-3", "3-5.5", "all"], targets={}, procedure={}, fixed={}, selection={}, compare={})
    pred = {}
    for target in data:
        reference = data[target]["reference"]
        report["targets"][target] = numbers(reference, target)["simulation"]
        choice = json.loads((root / f"results/{target}/selection.json").read_text())
        paths = {m: [Path(r["chosen"]["path"]) for r in choice["per_model"] if r["model"] == m] for m in MODELS}
        paths["unrestricted"] = [Path(r["path"]) for r in choice["unrestricted"].values()]
        for model, chosen in paths.items():
            pred[target, model] = gather(chosen)
            report["procedure"][f"{target}/{model}"] = numbers(pred[target, model], target)
            report["selection"][f"{target}/{model}"] = dict(
                boxes=dict(Counter(p.name for p in chosen if p.parent.name != "full")),
                full=[p.name for p in chosen if p.parent.name == "full"][0])
        for tag in STAGE_E + [f"{m}.{s}.matern52" for m in MODELS for s in "ABCD"]:
            found = [dirs[target] / fold / tag for fold in FOLDS if (dirs[target] / fold / tag / "predictions.npz").exists()]
            if len(found) != 31:
                continue
            pred[target, tag] = gather(found)
            row = numbers(pred[target, tag], target)
            row["inner_loss"] = float(np.mean([json.loads((p / "convergence.json").read_text())["loss"] for p in found
                                               if p.parent.name != "full"]))
            logs = (100 * np.log(pred[target, tag] / reference))**2
            row["outer_loss"] = float(np.mean([np.mean([logs[group == s][:, b].mean() for b in bands[:3]]) for s in BOXES]))
            report["fixed"][f"{target}/{tag}"] = row
    fit, sim = base["reference"], base["simulation"]
    ratio = "kF_kFfilt.E.matern52.ratio"
    for name, a, b, reference in (
            ("kF_kFfilt - kF (fixp3d, vs fit)", ("fixp3d", "kF_kFfilt"), ("fixp3d", "kF"), fit),
            ("kF_u0 - kF (fixp3d, vs fit)", ("fixp3d", "kF_u0"), ("fixp3d", "kF"), fit),
            ("kF_kFfilt - kF_u0 (fixp3d, vs fit)", ("fixp3d", "kF_kFfilt"), ("fixp3d", "kF_u0"), fit),
            ("joint - fixp3d, kF (vs simulation)", ("joint", "kF"), ("fixp3d", "kF"), sim),
            ("joint - fixp3d, kF_kFfilt (vs simulation)", ("joint", "kF_kFfilt"), ("fixp3d", "kF_kFfilt"), sim),
            ("joint - fixp3d, kF_u0 (vs simulation)", ("joint", "kF_u0"), ("fixp3d", "kF_u0"), sim),
            ("kF_kFfilt procedure - mpg7a recipe (vs simulation)", ("fixp3d", "kF_kFfilt"), ("joint", "kF_kFfilt.A.matern52"), sim),
            ("ratio kernel everywhere - mpg7a recipe (vs simulation)", ("fixp3d", ratio), ("joint", "kF_kFfilt.A.matern52"), sim)):
        report["compare"][name] = compare(pred[a], pred[b], reference, reference)

    # convergence and cost
    report["convergence"] = {}
    for target, folder in dirs.items():
        verdicts = [json.loads(p.read_text()) for p in folder.glob("*/*/convergence.json")]
        good = [v for v in verdicts if v["accepted"]]
        ties = [v["tied_prediction_percent"]["max"] for v in good if v["tied_prediction_percent"]]
        report["convergence"][target] = dict(
            accepted=len(good), stage_E=sum((folder / f / t / "convergence.json").exists() and json.loads(
                (folder / f / t / "convergence.json").read_text())["accepted"] for f in FOLDS for t in STAGE_E),
            strict_probe=sum(v["probe"]["base"] - v["probe"]["best_probe"] <= 1e-8 for v in good),
            largest_projected_gradient=max(v["projected"] for v in good),
            independent_starts=np.percentile([len(v["independent"]) for v in good], [0, 50, 100]).tolist(),
            several_basins=sum(len(v["basins"]) > 1 for v in good), tied_prediction_max_percent=np.percentile(ties, [50, 95, 100]).tolist(),
            core_hours=sum(v["cpu_seconds"] for v in verdicts) / 3600)

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, (label, key) in zip(axes, (("0.1–1", 0), ("1–3", 1), ("3–5.5", 2))):
        for i, model in enumerate(MODELS):
            values = boxes(pred["fixp3d", model], fit)[:, key]
            ax.scatter(i + np.linspace(-0.2, 0.2, 30), np.sort(values), s=14, color=COLORS[model], alpha=0.75)
            ax.plot([i - 0.28, i + 0.28], [np.sqrt((values**2).mean())] * 2, color="k", lw=2)
            ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color="k", lw=1.2, ls=":")
        ax.set(xticks=range(3), xticklabels=MODELS.values(), title=f"k = {label} 1/Mpc")
    axes[0].set_ylabel("RMS P1D error of a held-out box [%]")
    axes[0].plot([], [], "k", lw=2, label="pooled RMS"); axes[0].plot([], [], "k:", lw=1.2, label="median box"); axes[0].legend(frameon=False)
    fig.savefig(out / "held_out_boxes.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    markers = {"kF": "o", "kF_kFfilt": "s", "kF_u0": "^"}
    for ax, target in zip(axes, data):
        for tag in STAGE_E:
            row = report["fixed"].get(f"{target}/{tag}")
            if row is None:
                continue
            model = tag.split(".")[0]
            ax.scatter(row["inner_loss"], row["outer_loss"], color=COLORS[model], marker=markers[model], s=40)
            ax.annotate(tag.split(".E.")[1].replace("matern52.", ""), (row["inner_loss"], row["outer_loss"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=7.5)
        ax.plot([0.45, 1.4], [0.45, 1.4], color="0.6", lw=0.8)
        ax.set(xlabel="mean inner loss (used to select) [%²]", ylabel="mean held-out loss [%²]", title=f"{target} targets")
    for model in MODELS:
        axes[0].scatter([], [], color=COLORS[model], marker=markers[model], label=MODELS[model])
    axes[0].legend(frameon=False)
    fig.savefig(out / "inner_vs_held_out.png", dpi=200); plt.close(fig)

    order = np.unique(z[cube])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    with args.histories.open() as stream:
        table = list(csv.DictReader(stream))
    for name in sorted({r["simulation"] for r in table}):
        if name in BOXES or name in ("mpg_central", "mpg_reio"):
            rows = sorted(((float(r["z"]), float(r["T0_K"]) / 1e4) for r in table if r["simulation"] == name))
            style = dict(color="0.75", lw=0.8) if name in BOXES else dict(color="#009e73" if "central" in name else "#cc3311", lw=2.2, label=name)
            axes[0].plot(*zip(*rows), **style)
    axes[0].plot([], [], color="0.75", label="30 training boxes")
    zv, best, low, high = np.loadtxt(Path(__file__).parent / "villasenor22_T0.csv", delimiter=",", skiprows=2).T
    axes[0].fill_between(zv, low / 1e4, high / 1e4, color="#7b5ea7", alpha=0.35, lw=0, label="Villasenor+22 (95%)")
    axes[0].plot(zv, best / 1e4, color="#7b5ea7", lw=1.2)
    seen = get_mean_flux_measurements()[0]
    axes[0].errorbar(seen["z"], seen["T0"] / 1e4, seen["T0_err"] / 1e4, fmt="o", color="k", ms=4.5, capsize=2, zorder=5,
                     label=r"Gaikwad+21 (1$\sigma$)")
    axes[0].set(xlabel="z", ylabel=r"$T_0$ [$10^4$ K]", ylim=(0.5, 2.25), title="Temperature at mean density")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    snapshot = lambda values, name: [np.sqrt(np.mean(values[(group == name) & nominal & (z == zi)]**2)) for zi in order]
    typical = 100 * (pred["fixp3d", "kF_kFfilt"] / fit - 1)
    band = np.array([np.percentile(np.sqrt((typical[cube & nominal & (z == zi)]**2).mean(1)), [50, 90]) for zi in order])
    axes[1].fill_between(order, band[:, 0], band[:, 1], color=COLORS["kF_kFfilt"], alpha=0.18, lw=0,
                         label=r"left-out boxes, 50–90%, $k_F+k_{\rm F,filt}$")
    for model in MODELS:
        axes[1].plot(order, snapshot(100 * (pred["fixp3d", model] / fit - 1), "mpg_reio"), "o-", ms=4, color=COLORS[model], label=MODELS[model])
    axes[1].plot(order, snapshot(100 * (fit / sim - 1), "mpg_reio"), "k--", label="Arinyo fit vs simulation")
    axes[1].set(xlabel="z", ylabel="RMS P1D error, mpg_reio [%]", ylim=(0, 5.6), title="Emulator error"); axes[1].legend(frameon=False, fontsize=8)
    columns = [3, 4, 5]
    distance = {s: [] for s in STRESS}
    spread = []
    for zi in order:
        train = base["raw"][cube & nominal & (z == zi)][:, columns]
        def far(sample, value):
            offset = value - sample.mean(0)
            return np.sqrt(offset @ np.linalg.solve(np.cov(sample.T), offset))
        spread.append(np.percentile([far(np.delete(train, i, 0), train[i]) for i in range(30)], [50, 90]))
        for s in STRESS:
            distance[s].append(far(train, base["raw"][(group == s) & (z == zi)][0, columns]))
    spread = np.array(spread)
    axes[2].fill_between(order, spread[:, 0], spread[:, 1], color="0.85", label="left-out boxes, 50–90%")
    for s, color in zip(STRESS, ("#009e73", "#56b4e9", "#cc3311")):
        axes[2].plot(order, distance[s], "o-", ms=4, color=color, label=s)
    axes[2].set(xlabel="z", ylabel="distance from training center\n(sigT, gamma, kF; Mahalanobis)", ylim=(0, 3.9),
                title="Position of the inputs (not an error)")
    axes[2].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.savefig(out / "mpg_reio.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, model in zip(axes, MODELS):
        for target, color in (("fixp3d", COLORS[model]), ("joint", "0.55")):
            error = 100 * (pred[target, model] / sim - 1)[cube & nominal]
            ax.plot(k, np.sqrt((error**2).mean(0)), color=color, label=f"{target} emulator")
            ax.plot(k, np.sqrt(((100 * (data[target]["reference"] / sim - 1))[cube & nominal]**2).mean(0)), color=color, ls="--", lw=1, label=f"{target} fit alone")
        ax.set(xscale="log", xlabel="k [1/Mpc]", title=MODELS[model]); ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("RMS error vs simulation, held-out boxes [%]")
    fig.savefig(out / "targets_vs_simulation.png", dpi=200); plt.close(fig)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
