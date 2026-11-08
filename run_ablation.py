"""Run full and reduced experiments sequentially, each using the requested GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.processes < 1:
        parser.error("--processes must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run this launcher with python, not torchrun")
    if args.device == "cuda" and torch.cuda.device_count() < args.processes:
        parser.error(f"Requested {args.processes} GPUs, but only {torch.cuda.device_count()} are visible")
    if args.device == "cuda" and args.processes > 1 and not torch.distributed.is_nccl_available():
        parser.error("CUDA DDP requires a PyTorch build with NCCL; use the Linux server")
    project = Path(__file__).resolve().parent
    root, split, output, configs = (Path(value).resolve() for value in
                                   (args.data_root, args.split, args.out, args.config_dir))
    if not split.is_file():
        parser.error("Create a shared split manifest first with python -m trfc.make_split")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new comparison output directory; resume individual runs separately")
    prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.processes}", "--module"] if args.processes > 1 else [sys.executable, "-m"]
    for name in ("full", "reduced"):
        command = prefix + ["trfc.train", "--config", str(configs / f"{name}.json"),
                            "--data-root", str(root), "--split", str(split), "--out", str(output / name), "--device", args.device]
        for key in ("epochs", "batch_size", "workers"):
            value = getattr(args, key)
            if value is not None:
                command.extend(["--" + key.replace("_", "-"), str(value)])
        print("Running:", command, flush=True)
        subprocess.run(command, cwd=project, check=True)
        subprocess.run([sys.executable, "-m", "trfc.evaluate", "--checkpoint", str(output / name / "best.pt"),
                        "--data-root", str(root), "--split", str(split), "--out", str(output / name / "test"),
                        "--device", args.device], cwd=project, check=True)
    subprocess.run([sys.executable, "-m", "trfc.compare", "--full", str(output / "full" / "test"),
                    "--reduced", str(output / "reduced" / "test"), "--out", str(output / "comparison")], cwd=project, check=True)


if __name__ == "__main__":
    main()
