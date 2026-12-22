"""mpg_reio: is the emulator interpolating, and which input drives its error? No refit and no selection.

python diagnose_reio.py CACHE FITS OUT.json   (FITS/full/<candidate>/ from run_fold.py; Matern-5/2 stage E fits)

1. Position of the inputs within the training range at fixed redshift.
2. GP error after replacing one reio input at a time by the mpg_central value (same z). This changes the question
   asked to the GP, so it measures sensitivity, not accuracy.
3. Error against mean flux for held-out training boxes: distance above the remaining boxes' mF range at the same z.
4. Response to the filtering scale of forest_mpg7a (fitted z_rei) instead of the LaCE reconstruction.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from problem import Problem, Spec

MODELS = ("kF", "kF_kFfilt", "kF_u0")


def rms(error, k):
    bands = [k < 1, (k >= 1) & (k < 3), k >= 3, k > 0]
    return [float(np.sqrt(np.mean(error[:, b]**2))) for b in bands]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--histories", type=Path, help="ForestFlow data/mpg_filtering_histories.npy")
    args = parser.parse_args()
    with np.load(args.cache) as archive:
        data = dict(archive)
    group, z, k = data["group"], data["z"], data["k"]
    cube = np.arange(len(group)) < data["n"]
    reio = np.flatnonzero(group == "mpg_reio")
    reio = reio[np.argsort(z[reio])]
    central = np.array([np.flatnonzero((group == "mpg_central") & (z == z[i]))[0] for i in reio])
    names = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc", "kF_filt_Mpc", "u0_eV_per_mp")
    out = dict(z=z[reio].tolist(), arinyo_vs_simulation=rms(
        100 * (data["reference"][reio] / data["simulation"][reio] - 1), k), position={}, models={})
    for j, name in enumerate(names):
        rows = []
        for i in reio:
            values = data["raw"][cube & (z == z[i]), j]
            rows.append(dict(z=float(z[i]), value=float(data["raw"][i, j]), low=float(values.min()),
                             high=float(values.max()), inside=bool(values.min() <= data["raw"][i, j] <= values.max())))
        out["position"][name] = rows
    alternative = None
    if args.histories:
        history = np.load(args.histories, allow_pickle=True).item()["mpg_reio"]
        order = np.argsort(history["z"])
        alternative = np.interp(z[reio], np.asarray(history["z"])[order], np.asarray(history["kF_filt_Mpc"])[order])
    for model in MODELS:
        spec = Spec("full", model)
        point = json.loads((args.fits / "full" / spec.tag / "convergence.json").read_text())["point"]

        def error(raw):
            problem = Problem(dict(data, raw=raw), spec)
            spectra = problem.spectra(problem.predict(point, reio)[0], reio)
            return 100 * (spectra / data["reference"][reio] - 1)

        base = error(data["raw"])
        result = dict(rms=rms(base, k), by_redshift=[rms(row[None], k) for row in base],
                      signed_by_redshift=base.mean(1).tolist(), central_value={})
        for j, name in enumerate(names):
            if name not in Problem(data, spec).labels:
                continue
            raw = data["raw"].copy()
            raw[reio, j] = raw[central, j]
            shifted = error(raw)
            result["central_value"][name] = dict(rms=rms(shifted, k), change=rms(shifted - base, k))
        if alternative is not None and model == "kF_kFfilt":
            raw = data["raw"].copy()
            raw[reio, 6] = alternative
            result["mpg7a_filtering_scale"] = rms(error(raw), k)
        out["models"][model] = result
    rows = {model: [] for model in MODELS}
    for model in MODELS:
        for fold in np.unique(group[cube]):
            path = args.fits / fold / Spec(fold, model).tag / "predictions.npz"
            if not path.exists():
                continue
            with np.load(path) as fit:
                error = 100 * (fit["spectra"] / data["reference"][fit["rows"]] - 1)
                for i, e in zip(fit["rows"], error):
                    others = data["raw"][cube & (group != fold) & (z == z[i]), 2]
                    width = np.ptp(others)
                    rows[model].append([float((data["raw"][i, 2] - others.max()) / width), float(z[i]),
                                        *rms(e[None], k)])
    summary = {}
    for model, table in rows.items():
        if table:
            table = np.array(table)
            above = table[:, 0] > 0
            summary[model] = dict(rows_above=int(above.sum()), rows_inside=int((~above).sum()),
                                  rms_above=np.sqrt((table[above, 2:]**2).mean(0)).tolist() if above.any() else None,
                                  rms_inside=np.sqrt((table[~above, 2:]**2).mean(0)).tolist())
    out["held_out_boxes_above_mF_range"] = summary
    args.output.write_text(json.dumps(out, indent=1))
    print(json.dumps({m: {kk: v for kk, v in r.items() if "redshift" not in kk} for m, r in out["models"].items()},
                     indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
