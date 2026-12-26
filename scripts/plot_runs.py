"""Plot training score and mean Q-value of one or more runs from their logs.

    uv run --group plots python scripts/plot_runs.py runs/Pong_standard_... runs/Pong_double_...
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load(events, tag, window):
    """Steps in millions and the moving average of one logged value."""
    points = events.Scalars(tag)
    window = min(window, len(points))
    steps = np.array([p.step for p in points]) / 1e6
    values = np.array([p.value for p in points])
    return steps[window - 1 :], np.convolve(values, np.ones(window) / window, "valid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="outputs/runs.png")
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        parser.error(f"at most {len(COLORS)} runs per plot")

    fig, (score, q) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for run, color in zip(args.runs, COLORS):
        events = EventAccumulator(run, size_guidance={"scalars": 0})
        events.Reload()
        score.plot(*load(events, "charts/episodic_return", 20), color=color, lw=2, label=Path(run).name)
        q.plot(*load(events, "losses/mean_q_value", 50), color=color, lw=2)

    score.set_title("Training score, average of last 20 games", loc="left", fontweight="bold")
    q.set_title("Mean Q-value, average of last 50 logged batches", loc="left", fontweight="bold")
    q.set_xlabel("Environment steps (millions)")
    score.legend(frameon=False)
    for ax in (score, q):
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)
