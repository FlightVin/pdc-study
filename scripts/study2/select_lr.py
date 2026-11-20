"""Phase 2 grid selection (project.md §6.4 item 4, §6.5): per anchor, pick the learning rate by the IQM of HNS over
the 26 games of the training return in the last 10 % of training, subject to the tie rule.

Tie rule (§6.5): keep the centre value (lr 1e-4) unless another value beats it by more than the margin
(0.0087 HNS, DECISIONS 2026-11-19 23:42). Edge rule (§6.5): if the value kept by the tie rule is an edge of the grid,
the anchor needs one more lr further out (a second, small wave); the script names it and does not select.

Input: harvested run folders that hold summary.json and config.json (results/<expid>/s<seed>-lr<lr>/). The script
recomputes HNS and the IQM from the stored per-game training scores and the reference table, and fails if its value
differs from the run's own train_hns_iqm by more than 5e-6 (the stored value has 5 decimals). It refuses unfinished runs unless --allow-partial is
given (then each row is marked PARTIAL and no selection is final).

Usage: python scripts/study2/select_lr.py [--margin 0.0087] [--centre 1e-4] [--allow-partial] [--json OUT] DIR...
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

GRID = [3e-5, 1e-4, 3e-4]          # §6.5 first row
FURTHER = {3e-5: 1e-5, 3e-4: 1e-3}  # one step further out on the same half-decade ladder


def iqm(xs):
    """Mean of the middle 50 %, the same definition as scipy.stats.trim_mean(x, 0.25), written out here so the
    check does not reuse project code."""
    x = sorted(xs)
    n = len(x)
    cut = int(math.floor(0.25 * n))
    mid = x[cut:n - cut]
    return sum(mid) / len(mid)


def hns_table():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from pdc_mta import atari_refs  # verified against DQN Zoo in audit 3 (52/52 values)
    return atari_refs


def load_run(d, refs):
    s = json.load(open(os.path.join(d, "summary.json")))
    c = json.load(open(os.path.join(d, "config.json")))
    cfg = c.get("cfg", c)
    anchor = cfg.get("anchor")
    lr = float(c.get("lr", cfg.get("lr")))
    games = s["games"]
    if s.get("train_score") is None:
        hn = None
        val = float("nan")
    else:
        hn = [refs.hns(g, x) for g, x in zip(games, s["train_score"])]
        val = iqm(hn)
        own = s.get("train_hns_iqm")
        # summary.json stores train_hns_iqm rounded to 5 decimals, so an exact recomputation differs by up to 5e-6.
        if own is not None and abs(own - val) > 5e-6 + 1e-12:
            raise SystemExit(f"{d}: recomputed IQM {val:.6f} != run's train_hns_iqm {own:.6f}")
    finished = s.get("status") == "done" and int(s.get("step", 0)) >= int(s.get("steps_target", 1))
    return dict(dir=d, anchor=anchor, lr=lr, seed=c.get("seed", cfg.get("seed")), iqm=val, step=s.get("step"),
                steps_target=s.get("steps_target"), status=s.get("status"), finished=finished,
                n_games=len(games), fallback=sum(bool(f) for f in (s.get("train_fallback") or [])))


def select(rows, centre, margin):
    """rows: one anchor's runs (one per lr). Returns the decision dict."""
    by_lr = {r["lr"]: r for r in rows}
    best = max(rows, key=lambda r: (r["iqm"] if r["iqm"] == r["iqm"] else -1e9))
    if centre not in by_lr:
        return dict(selected=None, reason=f"centre lr {centre:g} missing", best_lr=best["lr"])
    c = by_lr[centre]["iqm"]
    if best["lr"] != centre and best["iqm"] - c > margin:
        sel, why = best["lr"], f"beats centre by {best['iqm'] - c:.4f} > margin {margin}"
    else:
        sel, why = centre, (f"centre kept: best other value is within the margin ({best['iqm'] - c:+.4f})"
                            if best["lr"] != centre else "centre is best")
    edge = sel in FURTHER
    return dict(selected=sel, reason=why, best_lr=best["lr"], edge=bool(edge),
                add_lr=FURTHER.get(sel) if edge else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result folders or globs (results/pmt-grid-*)")
    ap.add_argument("--margin", type=float, default=0.0087)
    ap.add_argument("--centre", type=float, default=1e-4)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    refs = hns_table()
    runs = []
    for pat in a.dirs:
        for d in sorted(glob.glob(pat)):
            for sub in sorted(glob.glob(os.path.join(d, "s*-lr*"))) or [d]:
                if os.path.exists(os.path.join(sub, "summary.json")):
                    runs.append(load_run(sub, refs))
    if not runs:
        raise SystemExit("no runs found")
    out = {}
    print(f"{'anchor':<14}{'lr':>9}{'seed':>6}{'step':>9}{'status':>9}{'IQM HNS':>10}{'fallback':>9}")
    for r in sorted(runs, key=lambda r: (r["anchor"], r["lr"])):
        flag = "" if r["finished"] else "  PARTIAL"
        print(f"{r['anchor']:<14}{r['lr']:>9.0e}{r['seed']!s:>6}{r['step']!s:>9}{r['status']!s:>9}"
              f"{r['iqm']:>10.4f}{r['fallback']:>9}{flag}")
    unfinished = [r for r in runs if not r["finished"]]
    if unfinished and not a.allow_partial:
        raise SystemExit(f"{len(unfinished)} unfinished run(s); selection refused (use --allow-partial to preview)")
    print()
    for anchor in sorted({r["anchor"] for r in runs}):
        rows = [r for r in runs if r["anchor"] == anchor]
        dec = select(rows, a.centre, a.margin)
        dec["partial"] = any(not r["finished"] for r in rows)
        dec["runs"] = {f"{r['lr']:g}": r["iqm"] for r in rows}
        out[anchor] = dec
        tag = " (PREVIEW: partial runs)" if dec["partial"] else ""
        extra = f"; EDGE: add lr {dec['add_lr']:g}" if dec.get("edge") else ""
        sel = "none" if dec["selected"] is None else f"{dec['selected']:g}"
        print(f"{anchor}: selected lr {sel} — {dec['reason']}{extra}{tag}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return out


if __name__ == "__main__":
    main()
