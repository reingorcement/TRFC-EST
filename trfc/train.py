"""Single-device or torchrun DDP training for both input configurations."""
import argparse
import copy
import datetime
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .config import UPSTREAM_COMMIT, load_config, validate_config, write_json
from .data import WindowDataset, fit_stats, load_episodes, load_manifest
from .metrics import predict_rows, summarize, write_csv
from .model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested, local_rank=0):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def save_checkpoint(path, state):
    temp = Path(str(path) + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def comparable_config(config):
    config = copy.deepcopy(config)
    config["training"].pop("epochs", None)
    return config


def train(args):
    config = load_config(args.config)
    for arg, key in (("epochs", "epochs"), ("batch_size", "batch_size_per_gpu"), ("workers", "num_workers")):
        if getattr(args, arg) is not None:
            config["training"][key] = getattr(args, arg)
    validate_config(config)
    rank, local_rank, world_size = (int(os.environ.get(k, default)) for k, default in
                                    (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1")))
    device = select_device(args.device, local_rank)
    distributed = world_size > 1
    if distributed:
        if device.type == "cuda" and not dist.is_nccl_available():
            raise RuntimeError("CUDA DDP requires NCCL; use a Linux CUDA PyTorch environment")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=datetime.timedelta(minutes=10))
    try:
        seed_everything(config["seed"])
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
        manifest = load_manifest(args.split)
        out = Path(args.out)
        if rank == 0:
            if args.resume:
                if not (out / "best.pt").exists() or Path(args.resume).resolve() != (out / "last.pt").resolve():
                    raise ValueError("Resume from this run's last.pt, keeping its best.pt and output directory")
            elif out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Output is not empty: {out}; use a new output directory")
            out.mkdir(parents=True, exist_ok=True)
        if distributed:
            dist.barrier()

        training = config["training"]
        train_episodes = load_episodes(args.data_root, manifest, "train", config)
        stats = fit_stats(train_episodes)
        train_set = WindowDataset(train_episodes, config, stats)
        if len(train_set) < world_size:
            raise ValueError("Too few training windows for this world size")
        val_set = WindowDataset(load_episodes(args.data_root, manifest, "val", config), config, stats) if rank == 0 else None
        sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True,
                                     seed=config["seed"], drop_last=False) if distributed else None
        generator = torch.Generator()
        loader = DataLoader(train_set, batch_size=training["batch_size_per_gpu"], sampler=sampler,
                            shuffle=sampler is None, num_workers=training["num_workers"],
                            pin_memory=device.type == "cuda", generator=generator, drop_last=False,
                            persistent_workers=training["num_workers"] > 0)
        model = build_model(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
        amp = training["amp"] and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        start, best, best_epoch, history = 1, float("inf"), 0, []
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            if (comparable_config(state["config"]) != comparable_config(config) or state["manifest"] != manifest
                    or state["world_size"] != world_size or state["stats"] != stats):
                raise ValueError("Resume config/data/world size mismatch; start a new run for a new experiment")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            start, best, best_epoch, history = state["epoch"] + 1, state["best_val_rmse"], state["best_epoch"], state["history"]
        raw_model = model
        if distributed:
            model = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None,
                                            broadcast_buffers=False)
        if rank == 0:
            write_json(out / "config.resolved.json", config)
            write_json(out / "split.json", manifest)
            write_json(out / "normalization.json", {"features": config["features"], **stats})
            write_json(out / "environment.json", {
                "torch": str(torch.__version__), "numpy": str(np.__version__), "device": str(device),
                "world_size": world_size, "global_batch_size": training["batch_size_per_gpu"] * world_size,
                "upstream_commit": UPSTREAM_COMMIT,
                "train_windows": len(train_set), "val_windows": len(val_set),
                "parameters": sum(p.numel() for p in raw_model.parameters()),
            })
            print(f"{config['name']}: inputs={len(config['features'])}, world_size={world_size}, "
                  f"batch/GPU={training['batch_size_per_gpu']}, windows={len(train_set)}/{len(val_set)}", flush=True)
        for epoch in range(start, training["epochs"] + 1):
            # Explicit epoch seeds support restart at an epoch boundary without replaying previous epochs.
            seed_everything(config["seed"] + epoch * world_size + rank)
            generator.manual_seed(config["seed"] + epoch * world_size + rank)
            if sampler:
                sampler.set_epoch(epoch)
            model.train()
            totals = torch.zeros(2, dtype=torch.float64, device=device)
            for x, y, _ in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    prediction = model(x)
                    loss = torch.nn.functional.mse_loss(prediction, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if training["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                totals[0] += loss.detach().double() * len(x)
                totals[1] += len(x)
            if distributed:
                dist.all_reduce(totals)
            train_mse = (totals[0] / totals[1]).item()
            # Other ranks wait here; validation uses the raw model, avoiding DDP forward collectives.
            if rank == 0:
                val, _ = summarize(predict_rows(raw_model, val_set, device, training["batch_size_per_gpu"]))
                improved = val["rmse"] < best
                if improved:
                    best, best_epoch = val["rmse"], epoch
                history.append({"epoch": epoch, "train_mse": train_mse, "val_mae": val["mae"], "val_rmse": val["rmse"]})
                state = {"schema_version": 1, "config": config, "manifest": manifest, "stats": stats,
                         "epoch": epoch, "best_val_rmse": best, "best_epoch": best_epoch, "history": history,
                         "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                         "world_size": world_size, "upstream_commit": UPSTREAM_COMMIT}
                if improved:
                    save_checkpoint(out / "best.pt", state)
                save_checkpoint(out / "last.pt", state)
                write_csv(out / "history.csv", history)
                print(f"epoch={epoch} train_mse={train_mse:.6g} val_rmse={val['rmse']:.6g} "
                      f"val_mae={val['mae']:.6g} best_epoch={best_epoch}", flush=True)
            if distributed:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Per GPU/process batch size")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", help="Resume this run's last.pt")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
