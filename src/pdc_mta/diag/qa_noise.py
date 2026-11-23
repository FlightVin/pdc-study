"""Noise check of the action-value diagnostic (owner H6): how much of the measured spread of Q over actions is real?

run_qa estimates Q(s, a) from K rollouts per action. With small K, the spread of the estimates over the 18 actions
can be mostly rollout noise; then no head can rank actions against it, and a low rank correlation says nothing
about the head. This script reads the raw per-game npz files of run_qa and reports, per network:
- noise: the variance of an action's K-rollout mean (within-action variance / K), next to the measured variance of the
  18 action means; signal = measured - noise (pooled over states); reliability = signal / measured;
- split-half rank correlation of the GT with itself (rollouts 1..K/2 vs K/2+1..K), the ceiling for any head's
  rank correlation against a half-sample GT;
- per head: rank correlation (average ranks, ties handled) with the full GT and with each half; rank correlation with
  the acting head; regret vs the acting head with its standard error; the share of states in which the head's
  argmax is its most frequent action (does it nearly always pick one action?); the predicted spread over actions.
- states in which all 18 GT means are equal (no measurable action effect).
Summaries: median over games of the per-game value (states averaged within a game). Writes one JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def rankdata(x):
    """Average ranks (ties share the mean rank), as scipy.stats.rankdata."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def game_stats(gt, means, acting):
    """gt (n, A, K) rollout returns; means {head: (n, A)}. Per-game summary dict."""
    n, A, K = gt.shape
    q = gt.mean(2)
    h1, h2 = gt[:, :, : K // 2].mean(2), gt[:, :, K // 2:].mean(2)
    w = gt.var(2, ddof=1)                                  # within-action variance (n, A)
    noise = (w / K).mean(1)                                # variance of one action mean, per state
    meas = q.var(1, ddof=1)                                # measured variance over actions, per state
    flat = np.all(q == q[:, :1], axis=1)
    out = dict(n=int(n), K=int(K), noise_var=float(noise.mean()), meas_var=float(meas.mean()),
               signal_var=float(max(0.0, meas.mean() - noise.mean())),
               reliability=float(max(0.0, meas.mean() - noise.mean()) / meas.mean()) if meas.mean() > 0 else float("nan"),
               split_half=float(np.nanmean([spearman(h1[i], h2[i]) for i in range(n)])) if not flat.all() else float("nan"),
               flat_states=float(flat.mean()), heads={})
    a_act = means[acting].argmax(1)
    rows = np.arange(n)
    for h, m in means.items():
        a_h = m.argmax(1)
        reg = q[rows, a_act] - q[rows, a_h]
        se = np.sqrt((w[rows, a_act] + w[rows, a_h]) / K) * (a_act != a_h)
        vals, cnt = np.unique(a_h, return_counts=True)
        out["heads"][h] = dict(
            sp_full=float(np.nanmean([spearman(m[i], q[i]) for i in range(n)])),
            sp_half=float(np.nanmean([0.5 * (spearman(m[i], h1[i]) + spearman(m[i], h2[i])) for i in range(n)])),
            sp_acting=float(np.nanmean([spearman(m[i], means[acting][i]) for i in range(n)])),
            regret=float(reg.mean()), regret_se=float(np.sqrt((se ** 2).sum()) / n),
            top_action_share=float(cnt.max() / n), top_action=int(vals[cnt.argmax()]),
            pred_sd=float(m.std(1).mean()))
    return out


def summarise(per_game):
    games = list(per_game)
    keys = ["noise_var", "meas_var", "signal_var", "reliability", "split_half", "flat_states"]
    s = {k: float(np.nanmedian([per_game[g][k] for g in games])) for k in keys}
    heads = per_game[games[0]]["heads"]
    s["heads"] = {h: {k: float(np.nanmedian([per_game[g]["heads"][h][k] for g in games]))
                      for k in heads[h] if k != "top_action"} for h in heads}
    return s


def self_check():
    """A constructed case: signal sd 1 over actions, noise sd 2 per rollout, K 6: reliability 1 / (1 + 4/6) = 0.6."""
    rng = np.random.default_rng(0)
    n, A, K = 400, 18, 6
    true = rng.normal(0, 1, (n, A))
    gt = true[:, :, None] + rng.normal(0, 2, (n, A, K))
    g = game_stats(gt, {"base": true, "noise": rng.normal(0, 1, (n, A))}, "base")
    assert abs(g["reliability"] - 0.6) < 0.05, g["reliability"]
    assert g["heads"]["base"]["sp_full"] > 0.6 and abs(g["heads"]["noise"]["sp_full"]) < 0.05
    assert abs(spearman([1, 1, 2], [1, 1, 2]) - 1.0) < 1e-12


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", required=True, help="directory holding <network>/<game>.npz from run_qa")
    p.add_argument("--nets", nargs="+", required=True)
    p.add_argument("--acting", default="base")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    self_check()
    res = {}
    for net in a.nets:
        files = sorted(f for f in glob.glob(os.path.join(a.raw_root, net, "*.npz")) if not f.endswith(".tmp.npz"))
        if not files:
            continue
        per_game = {}
        for f in files:
            r = np.load(f)
            means = {k[6:]: r[k].astype(np.float64) for k in r.files if k.startswith("mean__")}
            acting = a.acting if a.acting in means else ("main" if "main" in means else sorted(means)[0])
            per_game[os.path.basename(f)[:-4]] = game_stats(r["gt"].astype(np.float64), means, acting)
        res[net] = dict(n_games=len(per_game), summary=summarise(per_game), games=per_game)
        print(net, len(per_game), json.dumps(res[net]["summary"])[:400], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
