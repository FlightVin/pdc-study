"""Report §2.1 figures: the four tasks as the agent sees them, and the network.

Usage: .venv-analysis/bin/python analysis/task_figures.py <task_frames_results_dir> <out_dir>
Input: the harvested output of analysis/task_frames.py (<game>.npz, facts.json; job pdc-task-frames).
Output: fig_tasks.png (per game: the colour screen, then the four 84x84 gray frames that form one network input),
        fig_network.png (the network: shared trunk, then the output heads of each arm family).
"""
import json
import os
import sys

import numpy as np

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
INK, INK2 = "#0b0b0b", "#52514e"


def fig_tasks(plt, src, out):
    facts = json.load(open(os.path.join(src, "facts.json")))
    fig, axes = plt.subplots(len(GAMES), 5, figsize=(11, 2.75 * len(GAMES)),
                             gridspec_kw=dict(width_ratios=[1.35, 1, 1, 1, 1]))
    for gi, g in enumerate(GAMES):
        d = np.load(os.path.join(src, f"{g}.npz"))
        rgb, stack = d["rgb"], d["stack"]
        f = facts[g]
        ax = axes[gi, 0]
        ax.imshow(rgb, interpolation="nearest", aspect="auto")
        ax.set_title(f"{g}: game screen (210×160, colour)", fontsize=9, loc="left", color=INK, fontweight="bold")
        for k in range(4):
            ax = axes[gi, k + 1]
            ax.imshow(stack[..., k], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            lag = (3 - k) * 4
            ax.set_title("network input, frame t" + (f" − {lag}" if lag else " (newest)"), fontsize=8, color=INK2)
        for ax in axes[gi]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[gi, 1].set_ylabel(f"{f['n_actions']} actions", fontsize=8, color=INK2)
    fig.text(0.5, 0.005, "Each network input stacks the 4 most recent 84×84 gray frames; one agent step = 4 emulator "
             "frames, so the stack spans the last 12 emulator frames (t − 12 to t, in emulator frames).",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig_tasks.png"), dpi=130)
    plt.close(fig)


def fig_network(plt, out):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.4); ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f1ed", ec=INK2, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))

    trunk = [("input\n4 × 84 × 84\ngray frames", "#e8f0fb"), ("conv 8×8, stride 4\n32 maps → 21×21", None),
             ("conv 4×4, stride 2\n64 maps → 11×11", None), ("conv 3×3, stride 1\n64 maps → 11×11", None),
             ("dense 7,744 → 512\nfeatures φ(s)", "#e8f6ef")]
    y, h, w = 2.55, 1.0, 1.35
    for i, (t, fc) in enumerate(trunk):
        x = 0.15 + i * 1.62
        box(x, y, w, h, t, fc=fc or "#f2f1ed")
        if i:
            arrow(x - 0.27, y + h / 2, x, y + h / 2)
    ax.text(0.15, 3.85, "Shared trunk (Nature DQN, ReLU after every layer): the same in all 13 arms",
            fontsize=9, color=INK, fontweight="bold")
    heads = [("mse", "one value per action: |A| numbers"),
             ("twohot, hlgauss, c51", "51 probabilities per action over the returns −10 … +10 (points or bins): |A| × 51"),
             ("qr", "200 quantiles per action: |A| × 200"),
             ("pdc-*", "base head (as mse or hlgauss) + 4 level heads (each |A| × 51 for C51 or |A| × 200 for QR)")]
    ax.text(0.15, 2.05, "Output head (one per arm); |A| = number of actions in the game", fontsize=9, color=INK,
            fontweight="bold")
    for i, (arm, t) in enumerate(heads):
        yy = 1.55 - i * 0.45
        box(0.15, yy, 2.1, 0.36, arm, fc="#fbf3e6", fs=8)
        ax.text(2.45, yy + 0.18, t, va="center", fontsize=8, color=INK)
    arrow(7.3, 2.55, 7.3, 2.15)
    ax.text(7.45, 2.3, "φ(s) feeds every head", fontsize=7.5, color=INK2, va="center")
    ax.text(8.0, 1.55, "Action choice: the action with the\nhighest predicted mean return\n(the mean of the "
            "distribution\nfor distributional heads).", fontsize=8, color=INK, va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_network.png"), dpi=130)
    plt.close(fig)


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_network(plt, out)
    if os.path.exists(os.path.join(src, "facts.json")):
        fig_tasks(plt, src, out)


if __name__ == "__main__":
    main()
