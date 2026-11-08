"""Split complete episodes/groups before creating temporal windows."""
import argparse
import csv
import random
from pathlib import Path

from .config import write_json
from .data import file_sha256, load_manifest


def make_split(root, output, seed=42, val_ratio=0.15, test_ratio=0.15, groups_csv=None):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace split: {output}")
    if val_ratio <= 0 or test_ratio <= 0 or val_ratio + test_ratio >= 1:
        raise ValueError("Require positive val/test ratios summing to less than one")
    files = sorted(root.glob("*/dynamics.csv"))
    mapping = {}
    if groups_csv:
        with open(groups_csv, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name, group = row["episode"], row["group"]
                if name in mapping or not group.strip():
                    raise ValueError("Duplicate episode/empty group in groups CSV")
                mapping[name] = group
        if set(mapping) != {p.parent.name for p in files}:
            raise ValueError("groups.csv must cover exactly all episode directory names")
    grouped = {}
    for path in files:
        group = mapping.get(path.parent.name, path.parent.name)
        grouped.setdefault(group, []).append({
            "path": path.relative_to(root).as_posix(), "group": group, "sha256": file_sha256(path),
        })
    if len(grouped) < 3:
        raise ValueError("Need at least three independent episode groups for train/val/test")
    groups = sorted(grouped)
    random.Random(seed).shuffle(groups)
    n_val = max(1, int(len(groups) * val_ratio))
    n_test = max(1, int(len(groups) * test_ratio))
    if n_val + n_test >= len(groups):
        raise ValueError("Not enough groups for requested split")
    subsets = {"val": groups[:n_val], "test": groups[n_val:n_val+n_test], "train": groups[n_val+n_test:]}
    manifest = {"schema_version": 1, "seed": seed, "grouping": "groups_csv" if groups_csv else "episode",
                "splits": {key: [entry for g in subset for entry in grouped[g]] for key, subset in subsets.items()}}
    write_json(output, manifest)
    load_manifest(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--groups-csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()
    result = make_split(args.data_root, args.out, args.seed, args.val_ratio, args.test_ratio, args.groups_csv)
    print({key: len(value) for key, value in result["splits"].items()})


if __name__ == "__main__":
    main()
