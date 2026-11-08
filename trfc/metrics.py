import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def error_metrics(targets, predictions):
    error = np.asarray(predictions, dtype=np.float64) - np.asarray(targets, dtype=np.float64)
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Empty or non-finite evaluation")
    return {"n": len(error), "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())), "bias": float(error.mean()),
            "p95_abs_error": float(np.quantile(np.abs(error), 0.95)), "max_abs_error": float(np.abs(error).max())}


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@torch.inference_mode()
def predict_rows(model, dataset, device, batch_size=256):
    # Full precision, unwrapped model, rank 0 only. No padded/duplicated eval samples.
    model.eval()
    rows = []
    for x, y, indices in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        prediction = model(x.to(device)).float().cpu().numpy()
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite model output")
        for index, target, estimate in zip(indices.tolist(), y.tolist(), prediction.tolist()):
            episode, _, end = dataset.locate(index)
            row = {"episode": episode.name, "row_index": end, "time_s": float(episode.time[end]),
                   "mu_pred": estimate}
            if episode.y is not None:
                row.update(mu_true=target, error=estimate-target)
            rows.append(row)
    return rows


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["episode"], []).append(row)
    per_episode = []
    for name, items in grouped.items():
        per_episode.append({"episode": name, **error_metrics([r["mu_true"] for r in items], [r["mu_pred"] for r in items])})
    total = error_metrics([r["mu_true"] for r in rows], [r["mu_pred"] for r in rows])
    total["episode_macro_mae"] = float(np.mean([r["mae"] for r in per_episode]))
    total["episode_macro_rmse"] = float(np.mean([r["rmse"] for r in per_episode]))
    return total, per_episode
