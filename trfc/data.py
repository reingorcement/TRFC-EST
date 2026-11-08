import bisect
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import read_json


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path):
    manifest = read_json(path)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest version")
    seen_paths, seen_groups = set(), set()
    for split in ("train", "val", "test"):
        entries = manifest["splits"][split]
        if not entries:
            raise ValueError(f"Empty {split} split")
        groups = set()
        for entry in entries:
            relative = Path(entry["path"])
            if relative.is_absolute() or ".." in relative.parts or "\\" in entry["path"]:
                raise ValueError("Use safe POSIX relative paths in manifest")
            if entry["path"] in seen_paths:
                raise ValueError("An episode appears in multiple entries/splits")
            seen_paths.add(entry["path"])
            group = entry["group"]
            if not group or group in seen_groups:
                raise ValueError("A group appears in multiple splits or is empty")
            groups.add(group)
            if len(entry["sha256"]) != 64:
                raise ValueError("Missing/invalid content hash")
        seen_groups.update(groups)
    return manifest


@dataclass
class Episode:
    name: str
    x: np.ndarray
    y: np.ndarray | None
    time: np.ndarray


def read_episode(path, config, name=None, require_label=True):
    path = Path(path)
    features, data = config["features"], config["data"]
    columns = features + [data["time_column"]]
    if require_label:
        columns += [data["label"]]
    values = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate CSV headers: {path}")
        missing = set(columns) - set(fields)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)}: {path}")
        for line, row in enumerate(reader, start=2):
            try:
                values.append([float(row[c]) for c in columns])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid numeric value at {path}:{line}") from exc
    if len(values) < data["seq_len"]:
        raise ValueError(f"Episode shorter than window: {path}")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"NaN/Inf in selected signals/time/label: {path}")
    time = array[:, len(features)]
    dt = np.diff(time)
    if (dt <= 0).any() or not np.allclose(dt, data["sample_period_s"], atol=data["time_tolerance_s"], rtol=0):
        raise ValueError(f"Time must increase uniformly with dt={data['sample_period_s']}: {path}")
    x = array[:, :len(features)].astype(np.float32)
    y = array[:, -1].astype(np.float32) if require_label else None
    if not np.isfinite(x).all() or (y is not None and not np.isfinite(y).all()):
        raise ValueError(f"Float32 overflow: {path}")
    return Episode(name or path.name, x, y, time)


def load_episodes(root, manifest, split, config):
    root = Path(root).resolve()
    result = []
    for entry in manifest["splits"][split]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Episode outside data root")
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"CSV changed since split creation: {entry['path']}; rebuild split manifest explicitly")
        result.append(read_episode(path, config, entry["path"]))
    return result


def fit_stats(train_episodes):
    # Count each training row once; validation/test and overlapping windows do not contribute.
    count, total, squares = 0, None, None
    for episode in train_episodes:
        x = episode.x.astype(np.float64)
        total = x.sum(0) if total is None else total + x.sum(0)
        squares = (x*x).sum(0) if squares is None else squares + (x*x).sum(0)
        count += len(x)
    if not count:
        raise ValueError("No training rows")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean * mean, 0))
    std[std < 1e-6] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist(), "training_rows": count}


class WindowDataset(Dataset):
    def __init__(self, episodes, config, stats):
        self.episodes = episodes
        self.seq_len = config["data"]["seq_len"]
        self.stride = config["data"]["stride"]
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        if self.mean.shape != (len(config["features"]),) or self.std.shape != self.mean.shape or (self.std <= 0).any():
            raise ValueError("Normalization statistics do not match features")
        self.ends = np.cumsum([(len(ep.x)-self.seq_len)//self.stride+1 for ep in episodes]).tolist()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[episode_index-1] if episode_index else 0)
        start = offset * self.stride
        return self.episodes[episode_index], start, start + self.seq_len - 1

    def __getitem__(self, index):
        episode, start, end = self.locate(index)
        x = (episode.x[start:end+1] - self.mean) / self.std
        target = float(episode.y[end]) if episode.y is not None else float("nan")
        return torch.from_numpy(x), torch.tensor(target, dtype=torch.float32), index
