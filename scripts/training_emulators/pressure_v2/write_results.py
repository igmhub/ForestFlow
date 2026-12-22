"""Publish the accepted optimization campaign in the comparison README."""
import argparse
import json
from pathlib import Path


def campaign_section(metrics, fit_scores, sim_scores, directory):
    lines = ["## Systematic reoptimization results", "",
             "All five flux rescalings entered grouped inner L1O training. "
             "Each reported hypercube prediction excludes its entire simulation "
             "from training and architecture selection.", "",
             "### P1D RMS relative to Arinyo fits (%)", "",
             "| Pressure inputs | Cube 0.1–1 | Cube 1–3 | Cube 3–5.5 | Cube overall "
             "| Cube all flux | Central | Seed | Reio |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, result in metrics["models"].items():
        nominal = result["cube_nominal"]
        stress = result["stress_tests"]
        values = [*nominal, result["cube_all_flux"][-1],
                  *(stress[f"mpg_{name}"]["fit"][-1] for name in ("central", "seed", "reio"))]
        lines.append(f"| `{model}` | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    lines.extend(["", "### DR1 + HIRES covariance-weighted squared residuals", "",
                  "| Pressure inputs | Central vs fit | Seed vs fit | Reio vs fit "
                  "| Central vs simulation | Seed vs simulation | Reio vs simulation |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for model in metrics["models"]:
        values = [reference[model][f"mpg_{name}"]
                  for reference in (fit_scores, sim_scores) for name in ("central", "seed", "reio")]
        lines.append(f"| `{model}` | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    lines.extend(["", "### Optimization checks for the selected fits", "",
                  "| Pressure inputs | Accepted fits | Largest projected gradient |",
                  "|---|---:|---:|"])
    for model, result in metrics["models"].items():
        records = result["convergence"]
        if len(records) != 31 or not all(record["accepted"] for record in records.values()):
            raise ValueError(f"{model} lacks 31 accepted fits")
        maximum = max(record["projected"] for record in records.values())
        lines.append(f"| `{model}` | 31/31 | {maximum:.2e} |")
    lines.extend(["", "### Use of the exact kF control", "",
                  "| Pressure inputs | Outer folds using kF limit | Full fit uses kF limit |",
                  "|---|---:|---|"])
    for model, result in metrics["models"].items():
        selected = result["selected"]
        count = sum(config["uses_kF_boundary"] for fold, config in selected.items()
                    if fold != "full")
        full = "yes" if selected["full"]["uses_kF_boundary"] else "no"
        lines.append(f"| `{model}` | {count}/30 | {full} |")
    lines.extend(["", f"![Residuals on mpg_reio]({directory}/mpg_reio_residuals.png)", "",
                  f"[Residual decomposition]({directory}/mpg_reio_components.pdf)", "",
                  f"[Full metrics and paired simulation statistics]({directory}/metrics.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readme", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("fit_scores", type=Path)
    parser.add_argument("sim_scores", type=Path)
    args = parser.parse_args()
    import os
    directory = os.path.relpath(args.results, args.readme.parent)
    for name in ("mpg_reio_residuals.png", "mpg_reio_components.pdf"):
        if not (args.results / name).is_file():
            raise ValueError(f"Missing figure {name}")
    section = campaign_section(
        *(json.loads(path.read_text()) for path in
          (args.results / "metrics.json", args.fit_scores, args.sim_scores)), directory)
    text = args.readme.read_text()
    start = text.index("## Systematic reoptimization")
    end = text.find("\n## ", start + 1)
    if end == -1:
        end = len(text)
    args.readme.write_text(text[:start] + section + "\n" + text[end:])


if __name__ == "__main__":
    main()
