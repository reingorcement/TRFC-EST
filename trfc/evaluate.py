"""Evaluate a best checkpoint without fitting any new preprocessing statistics."""
import argparse
from pathlib import Path

import torch

from .config import write_json
from .data import WindowDataset, load_episodes, load_manifest, read_episode
from .metrics import predict_rows, summarize, write_csv
from .model import build_model
from .train import select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--split", help="Optional; must match the checkpoint's split manifest")
    parser.add_argument("--subset", choices=["train", "val", "test"], default="test")
    parser.add_argument("--csv", help="Single new episode for label-free inference; ignores data-root/subset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not args.csv and not args.data_root:
        parser.error("Provide --data-root for evaluation, or --csv for label-free inference")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}")
    device = select_device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config, manifest = state["config"], state["manifest"]
    if args.split and load_manifest(args.split) != manifest:
        raise ValueError("Evaluation split differs from training checkpoint")
    episodes = ([read_episode(args.csv, config, require_label=False)] if args.csv else
                load_episodes(args.data_root, manifest, args.subset, config))
    dataset = WindowDataset(episodes, config, state["stats"])
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    rows = predict_rows(model, dataset, device, args.batch_size)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "predictions.csv", rows)
    report = {"name": config["name"], "features": config["features"], "config": config, "manifest": manifest,
              "checkpoint_epoch": state["epoch"], "world_size": state["world_size"],
              "subset": "inference" if args.csv else args.subset, "n": len(rows)}
    if not args.csv:
        metrics, per_episode = summarize(rows)
        report["metrics"] = metrics
        write_csv(out / "per_episode.csv", per_episode)
        print(metrics)
    write_json(out / "metrics.json", report)


if __name__ == "__main__":
    main()
