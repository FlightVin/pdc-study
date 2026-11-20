"""Per-state measures and the compact table (project.md §6.7 items 4, 6, 7; Atari sketch §7.5–§7.6).

At each saved state s_0, with a_0 = the first action the rollouts took there (the acting head's greedy action; the
most frequent one over the K rollouts, which differs from a separate forward pass only at near-ties):
- every head's law at (s_0, a_0) is compared with the full-return GT (the K rollout returns) by
  `pdc_wdist.summary`: W1, W2, mean and standard-deviation errors (prediction - GT), 10/50/90 % quantiles;
- every PDC level k is also compared with its own level-k GT (the K level-k samples).
HL-Gauss heads are marked judge = "mean" (sketch §7.6: judged on the mean only). A scalar (MSE) head is a point mass,
so its W1 equals the mean absolute deviation of the GT around its value. The GT is an empirical law of K samples;
its own estimation error is roughly 1/sqrt(K) of its spread (sketch §7.7).

The compact table has one row per (game, head, reference) with the mean, standard deviation and 10/50/90 %
percentiles over states of w1, w2, mean_err, |mean_err|, sd_err and the GT standard deviation.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

import pdc_wdist

KEYS = ("w1", "w2", "mean_err", "sd_err", "mean_a", "mean_b", "sd_a", "sd_b",
        "q10_a", "q10_b", "q50_a", "q50_b", "q90_a", "q90_b")
TABLE_METRICS = ("w1", "w2", "mean_err", "abs_mean_err", "sd_err", "sd_b")
STATS = ("mean", "sd", "p10", "p50", "p90")


def predictions(policy, reader, obs: np.ndarray, actions: np.ndarray | None = None, chunk: int = 32):
    """Forward pass at the saved stacks.

    Returns (a0 (n,) the acting head's greedy action, rows {head: (n, size)} = each head's output at (s_0, action)),
    where action = `actions[i]` if given (the first action the rollouts took), else a0[i]."""
    n = obs.shape[0]
    a0 = np.zeros(n, np.int64)
    rows = {h.name: np.zeros((n, h.size)) for h in reader.heads}
    for lo in range(0, n, chunk):
        x = np.zeros((chunk,) + obs.shape[1:], np.uint8)
        m = min(chunk, n - lo)
        x[:m] = obs[lo:lo + m]
        out = policy.outputs(x)
        a, _ = reader.policy_values(out, np)
        for b in range(m):
            a0[lo + b] = int(a[b])
            act = int(a[b]) if actions is None else int(actions[lo + b])
            for h in reader.heads:
                rows[h.name][lo + b] = reader.row(h.name, out, b, act)
    return a0, rows


def modal_first_action(a0_rollouts: np.ndarray) -> np.ndarray:
    """Per state, the most frequent first action over the K rollouts (ties: the smallest action index)."""
    return np.array([np.bincount(r, minlength=18).argmax() for r in np.asarray(a0_rollouts, np.int64)], np.int64)


def measure_states(reader, rows: dict, returns: np.ndarray, levels: np.ndarray | None) -> dict:
    """Per-state summaries. Returns {(head, ref): {key: (n,) float64}}, ref "full" (full-return GT) or "level"
    (the head's own level-k GT; PDC levels only)."""
    n = returns.shape[0]
    out = {}
    for h in reader.heads:
        refs = ["full"] + (["level"] if h.level > 0 else [])
        for ref in refs:
            d = {k: np.zeros(n) for k in KEYS}
            for i in range(n):
                gt = returns[i] if ref == "full" else levels[i, :, h.level - 1]
                s = pdc_wdist.summary(reader.dist(h.name, rows[h.name][i]), pdc_wdist.empirical(gt))
                for k in KEYS:
                    d[k][i] = s[k]
            out[(h.name, ref)] = d
    return out


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if x.size > 1 else 0.0,
                p10=float(p10), p50=float(p50), p90=float(p90))


def table_rows(game: str, reader, per_state: dict) -> list[dict]:
    """Compact rows for one game (module docstring)."""
    rows = []
    for (head, ref), d in per_state.items():
        h = reader.by_name[head]
        r = dict(game=game, head=head, kind=h.kind, level=h.level, ref=ref, judge=reader.judge(head),
                 n_states=int(d["w1"].size))
        vals = dict(d)
        vals["abs_mean_err"] = np.abs(d["mean_err"])
        for m in TABLE_METRICS:
            for s, v in _stats(vals[m]).items():
                r[f"{m}_{s}"] = v
        rows.append(r)
    return rows


def game_info(game: str, roll: dict, a0: np.ndarray, states: dict) -> dict:
    """Per-game sanity numbers: rollout lengths and end reasons, first-action agreement, greedy episode scores."""
    end = roll["end"]
    return dict(
        game=game, n_states=int(a0.size), K=int(end.shape[1]),
        mean_length=float(roll["length"].mean()),
        share_end_horizon=float(np.mean(end == 0)), share_end_life=float(np.mean(end == 1)),
        share_end_game=float(np.mean(end == 2)),
        a0_agreement=float(np.mean(roll["a0"] == a0[:, None])),   # rollout first actions vs the prediction pass
        gt_mean_of_means=float(roll["returns"].mean()), gt_mean_sd=float(roll["returns"].std(axis=1).mean()),
        episode_returns=[float(x) for x in states["episode_return"]],
        episode_lengths=[int(x) for x in states["episode_length"]],
        agent_steps=int(roll.get("agent_steps", 0)), seconds=float(roll.get("seconds", 0.0)),
    )


def write_tables(out_dir: str, rows: list[dict], games: list[dict], meta: dict) -> None:
    """Write table.csv, table.json (rows + per-game info + meta) under out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    if rows:
        cols = list(rows[0].keys())
        with open(os.path.join(out_dir, "table.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(out_dir, "table.json"), "w") as f:
        json.dump(dict(meta=meta, games=games, rows=rows), f, separators=(",", ":"))
