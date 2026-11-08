"""Compare two runs only when data, sample alignment and training settings agree."""
import argparse
import copy
import csv
from pathlib import Path

from .config import read_json, write_json
from .metrics import write_csv


def compare(full_dir, reduced_dir, output):
    folders = [Path(full_dir), Path(reduced_dir)]
    reports = [read_json(p / "metrics.json") for p in folders]
    a, b = reports
    if a["subset"] != "test" or b["subset"] != "test" or a["manifest"] != b["manifest"]:
        raise ValueError("Both results must use the identical held-out test manifest")
    configs = []
    for report in reports:
        config = copy.deepcopy(report["config"])
        config.pop("name")
        config.pop("features")
        configs.append(config)
    if configs[0] != configs[1] or a["world_size"] != b["world_size"]:
        raise ValueError("Comparison requires identical hyperparameters and world size")
    if not set(b["features"]) < set(a["features"]):
        raise ValueError("Reduced features must be a strict subset of full features")
    rows = []
    for folder in folders:
        with (folder / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            rows.append(list(csv.DictReader(handle)))
    keys = ("episode", "row_index", "time_s", "mu_true")
    if [tuple(r[k] for k in keys) for r in rows[0]] != [tuple(r[k] for k in keys) for r in rows[1]]:
        raise ValueError("Predictions do not cover the same test samples/targets")
    table = [{"version": r["name"], "n_features": len(r["features"]), **r["metrics"]} for r in reports]
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Comparison output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", table)
    delta = {k: b["metrics"][k]-a["metrics"][k] for k in ("mae", "rmse", "bias", "p95_abs_error", "max_abs_error", "episode_macro_mae", "episode_macro_rmse")}
    write_json(output / "comparison.json", {"versions": table, "reduced_minus_full": delta,
               "interpretation": "Positive MAE/RMSE deltas mean larger error after input removal. This is not an identifiability proof."})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", required=True)
    parser.add_argument("--reduced", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    for row in compare(args.full, args.reduced, args.out):
        print(row)


if __name__ == "__main__":
    main()
