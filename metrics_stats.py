#!/usr/bin/env python3
import argparse
import json
import os
from itertools import islice
from pathlib import Path
from statistics import fmean

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lingbot-va-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_INPUT = Path("/workspace/lingbot-va/train_out/libero_1000step/metrics.jsonl")
METRICS = ("latent_loss", "action_loss", "grad_norm")


def main():
    parser = argparse.ArgumentParser(description="Summarize LingBot-VA JSONL metrics.")
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("max_steps", nargs="?", type=int, default=1000)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("max_steps must be positive")

    with args.input.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in islice((line for line in file if line.strip()), args.max_steps)]

    if not rows:
        raise SystemExit("no metrics found")

    steps = [row.get("step", index) for index, row in enumerate(rows)]
    series = {metric: [float(row[metric]) for row in rows] for metric in METRICS}

    print(f"input={args.input} steps={len(rows)}")
    print(f"{'metric':<14} {'mean':>12} {'min':>12} {'max':>12} {'last':>12}")
    for metric, values in series.items():
        print(f"{metric:<14} {fmean(values):12.6f} {min(values):12.6f} {max(values):12.6f} {values[-1]:12.6f}")

    output = args.output or args.input.with_name("metrics_stats.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, (loss_axis, grad_axis) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    loss_axis.plot(steps, series["latent_loss"], label="latent_loss")
    loss_axis.plot(steps, series["action_loss"], label="action_loss")
    loss_axis.set_ylabel("Loss")
    loss_axis.legend()
    loss_axis.grid(alpha=0.25)
    grad_axis.plot(steps, series["grad_norm"], color="tab:green")
    grad_axis.set(xlabel="Step", ylabel="Grad norm")
    grad_axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"plot={output}")


if __name__ == "__main__":
    main()
