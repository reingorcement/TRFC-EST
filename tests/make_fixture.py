"""Artificial numbers for software checks ONLY; not CarSim/physical training data."""
import argparse
import csv
from pathlib import Path

import numpy as np

from trfc.config import FULL_FEATURES, load_config, write_json
from trfc.make_split import make_split


def make_fixture(out, episodes=8, rows=96):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    rng = np.random.default_rng(1234)
    for episode in range(episodes):
        folder = out / "data" / f"episode_{episode:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        time = np.arange(rows) * 0.01
        mu = 0.3 + 0.05 * episode + 0.03 * np.sin(time * 2)
        values = rng.normal(size=(rows, len(FULL_FEATURES))) * 0.01
        values[:, 0] = 50 + np.sin(time * 3)
        values[:, 1] += mu
        values[:, 2] += mu * 0.5
        values[:, 3] += np.sin(time * 4)
        values[:, 4] += np.cos(time * 4) * 10
        values[:, 5:9] += values[:, :1] * (1 - mu[:, None] * 0.03)
        values[:, 9:13] = (values[:, :1] - values[:, 5:9]) / values[:, :1]
        # Synthetic wheel torques for testing the new input channels, not a tire model.
        values[:, 13:17] += 100 * mu[:, None] + 5 * np.sin(time[:, None] * 4)
        with (folder / "dynamics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", *FULL_FEATURES, "rac"])
            for i in range(rows):
                writer.writerow([time[i], *values[i], mu[i]])
    project = Path(__file__).resolve().parents[1]
    for variant in ("full", "reduced"):
        config = load_config(project / "configs" / f"{variant}.json")
        config["data"]["seq_len"] = 8
        config["model"].update(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, out_dim=16, dropout=0.0, head_dropout=0.0)
        config["training"].update(epochs=2, batch_size_per_gpu=16, num_workers=0, amp=False)
        write_json(out / "configs" / f"{variant}.json", config)
    make_split(out / "data", out / "split.json")
    (out / "SYNTHETIC_ONLY.txt").write_text("Software fixture only; not vehicle simulation or evidence of friction estimation performance.\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    make_fixture(args.out)
