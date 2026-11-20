"""Report 01 analysis (multi-task Atari, Phase 2): harvested run folders -> tables, JSON and figures.

CLI:
    PYTHONPATH=src python -m pdc_mta.report01 --final GLOB... --grid GLOB... --out DIR [--boot 5000] [--seed 0]

Inputs: final runs `results/pmt-final-<anchor>-s<seed>/` and grid runs `results/pmt-grid-<anchor>-lr<lr>/` (each holds
run folders `s<seed>-lr<lr>/`; see `pdc_mta.analysis.runs`). The anchor key is cfg.anchor.

Outputs in --out: `report01_tables.md` (every table with its denominators and PARTIAL flags), `report01.json` (every
number) and PNG figures (dpi 100). The output depends only on the inputs, --boot and --seed.

Sections (requirements: project.md §6.5, §6.6, §6.8; brief pmt-report01):
 1. main comparison: per anchor, IQM of HNS over 26 games x the final seeds at the final evaluation, with a
    stratified-bootstrap 95 % interval; the training-return HNS (selection metric) beside it;
 2. all 15 pairwise comparisons: IQM difference (paired by game and seed index), probability of improvement,
    per-game win counts;
 3. grid view: each anchor at lr 1e-4, and the full anchor x lr table;
 4. PDC per-head evaluation (final record `heads`);
 5. value bias; 6. PDC horizon check; 7. curves; 8. per-task loss and gradient-norm spread, per-head gradient norms.
Sections 5-8 use the final runs; with no final run they use the grid runs at lr 1e-4 (centre setting), and say so.

numpy/scipy/matplotlib only: this module never imports JAX (nor a pdc_mta module that does).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import warnings

import numpy as np

from .analysis import runs as R
from .analysis import stats as S

CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)        # fractions of steps_target for the over-training tables
LR_CENTRE = 1e-4


# ================================================================================================ formatting
def _num(x) -> float | None:
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def f(x, nd: int = 3) -> str:
    x = _num(x)
    return "—" if x is None else f"{x:.{nd}f}"


def fci(d: dict, nd: int = 3) -> str:
    if d is None or _num(d.get("point")) is None:
        return "—"
    if _num(d.get("lo")) is None:
        return f(d["point"], nd)
    return f"{f(d['point'], nd)} [{f(d['lo'], nd)}, {f(d['hi'], nd)}]"


def fci_n(d: dict, n_seeds: int, nd: int = 3) -> str:
    """fci, but with one seed the stratified bootstrap has no spread: say so instead of a zero-width interval."""
    if n_seeds == 1 and d is not None and _num(d.get("point")) is not None:
        return f"{f(d['point'], nd)} (1 seed: no interval)"
    return fci(d, nd)


def _cat(parts: list) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0)


def fq(q: dict, nd: int = 3) -> str:
    if not q or q.get("median") is None:
        return "—"
    return f"{f(q['median'], nd)} [{f(q['q25'], nd)}, {f(q['q75'], nd)}]"


def table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def clean(o):
    """JSON-safe copy: numpy types to Python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _num(o)
    return o


def head_key(h: str) -> tuple:
    m = re.fullmatch(r"L(\d+)", h)
    return (0, 0, h) if h in ("base", "main") else ((1, int(m.group(1)), h) if m else (2, 0, h))


def denom(runs: list, n_games: int, extra: str = "") -> str:
    partial = [r.label for r in runs if r.partial]
    seeds = sorted({r.seed for r in runs})
    p = f"PARTIAL {len(partial)}: {', '.join(partial)}" if partial else "PARTIAL: none"
    return f"_Denominators: runs {len(runs)}; seeds {seeds}; games {n_games}; {p}.{(' ' + extra) if extra else ''}_"


# ================================================================================================ grouping
def _pick(cands: list, notes: list, what: str):
    """One run among duplicates: finished first, then the larger step; the choice is recorded."""
    best = sorted(cands, key=lambda r: (r.finished, r.step or 0, r.label))[-1]
    if len(cands) > 1:
        notes.append(f"{what}: {len(cands)} runs ({', '.join(r.label for r in cands)}); kept {best.label}")
    return best


def group_final(runs: list, notes: list) -> dict:
    """anchor -> runs (one per seed, sorted by seed)."""
    by = {}
    for r in runs:
        by.setdefault(r.anchor, {}).setdefault(r.seed, []).append(r)
    out = {}
    for a in sorted(by, key=R.anchor_key):
        out[a] = [_pick(by[a][s], notes, f"final {a} seed {s}") for s in sorted(by[a])]
    return out


def group_grid(runs: list, notes: list) -> dict:
    """(anchor, setting) -> {lr: run}."""
    by = {}
    for r in runs:
        by.setdefault((r.anchor, r.setting), {}).setdefault(r.lr, []).append(r)
    out = {}
    for key in sorted(by, key=lambda k: (R.anchor_key(k[0]), k[1] != "centre", k[1])):
        out[key] = {lr: _pick(by[key][lr], notes, f"grid {key[0]} {key[1]} lr {lr:g}") for lr in sorted(by[key])}
    return out


# ================================================================================================ score matrices
def eval_matrix(runs: list) -> dict:
    """Final-evaluation HNS (S, G) of the runs that have an evaluation; flags runs whose record is not at target."""
    rows, seeds, info = [], [], []
    for r in runs:
        rec, at = r.final_eval()
        if rec is None:
            info.append(dict(run=r.label, seed=r.seed, eval_step=None, at_target=False, used=False))
            continue
        rows.append(r.eval_hns(rec))
        seeds.append(r.seed)
        info.append(dict(run=r.label, seed=r.seed, eval_step=int(rec["step"]), at_target=at, used=True,
                         stored_hns_iqm=_num(rec.get("hns_iqm"))))
    G = len(runs[0].games) if runs else 0
    X = np.array(rows) if rows else np.zeros((0, G))
    return dict(X=X, seeds=seeds, info=info)


def train_matrix(runs: list) -> dict:
    rows, seeds, info = [], [], []
    for r in runs:
        th = r.train_hns()
        if th is None:
            info.append(dict(run=r.label, seed=r.seed, used=False))
            continue
        rows.append(th)
        seeds.append(r.seed)
        info.append(dict(run=r.label, seed=r.seed, used=True, summary_step=r.step,
                         stored_train_hns_iqm=_num(r.summary.get("train_hns_iqm")),
                         fallback_games=int(sum(bool(x) for x in (r.summary.get("train_fallback") or [])))))
    G = len(runs[0].games) if runs else 0
    X = np.array(rows) if rows else np.zeros((0, G))
    return dict(X=X, seeds=seeds, info=info)


def _restrict(m: dict, seeds: list) -> np.ndarray:
    idx = [m["seeds"].index(s) for s in seeds]
    return m["X"][idx] if idx else np.zeros((0, m["X"].shape[1]))


# ================================================================================================ 1. main table
def main_comparison(final: dict, boot: int, seed: int) -> dict:
    out = {}
    for a, runs in final.items():
        em, tm = eval_matrix(runs), train_matrix(runs)
        ev = S.bootstrap_iqm(em["X"], boot, S.rng_for(seed, f"main/eval/{a}"))
        tr = S.bootstrap_iqm(tm["X"], boot, S.rng_for(seed, f"main/train/{a}"))
        per_seed = []
        for r in runs:
            rec, at = r.final_eval()
            th = r.train_hns()
            per_seed.append(dict(seed=r.seed, run=r.label, status=r.status, step=r.step,
                                 steps_target=r.steps_target, finished=r.finished,
                                 eval_step=None if rec is None else int(rec["step"]), eval_at_target=at,
                                 eval_iqm=None if rec is None else S.iqm(r.eval_hns(rec)),
                                 train_iqm=None if th is None else S.iqm(th),
                                 eval_hns=None if rec is None else r.eval_hns(rec),
                                 train_hns=th))
        partial = [r.label for r in runs if r.partial] + \
                  [i["run"] for i in em["info"] if i["used"] and not i["at_target"] and
                   i["run"] not in [r.label for r in runs if r.partial]]
        out[a] = dict(lrs=sorted({r.lr for r in runs}), seeds_eval=em["seeds"], seeds_train=tm["seeds"],
                      n_games=int(em["X"].shape[1]), eval=ev, train=tr, per_seed=per_seed,
                      eval_info=em["info"], train_info=tm["info"], partial=partial,
                      missing_eval=[i["run"] for i in em["info"] if not i["used"]],
                      missing_train=[i["run"] for i in tm["info"] if not i["used"]])
    return out


# ================================================================================================ 2. pairwise
def pairwise(final: dict, boot: int, seed: int) -> list:
    anchors = list(final)
    mats = {a: dict(eval=eval_matrix(final[a]), train=train_matrix(final[a])) for a in anchors}
    out = []
    for A, B in itertools.combinations(anchors, 2):
        row = dict(a=A, b=B)
        for metric in ("eval", "train"):
            ma, mb = mats[A][metric], mats[B][metric]
            common = sorted(set(ma["seeds"]) & set(mb["seeds"]))
            diff = S.bootstrap_iqm_diff(_restrict(ma, common), _restrict(mb, common), boot,
                                        S.rng_for(seed, f"pair/diff/{metric}/{A}/{B}"))
            poi = S.bootstrap_poi(ma["X"], mb["X"], boot, S.rng_for(seed, f"pair/poi/{metric}/{A}/{B}"))
            row[metric] = dict(diff=diff, poi=poi, wins=S.win_counts(ma["X"], mb["X"]), paired_seeds=common,
                               seeds_a=ma["seeds"], seeds_b=mb["seeds"],
                               per_game_poi=S.per_game_poi(ma["X"], mb["X"]))
        row["partial"] = [r.label for r in final[A] + final[B] if r.partial]
        out.append(row)
    return out


# ================================================================================================ 3. grid
def grid_view(grid: dict) -> dict:
    cells = []
    for (a, setting), by_lr in grid.items():
        for lr, r in by_lr.items():
            rec, at = r.final_eval()
            th = r.train_hns()
            cells.append(dict(anchor=a, setting=setting, lr=lr, run=r.label, seed=r.seed, status=r.status,
                              step=r.step, steps_target=r.steps_target, finished=r.finished,
                              eval_step=None if rec is None else int(rec["step"]), eval_at_target=at,
                              eval_iqm=None if rec is None else S.iqm(r.eval_hns(rec)),
                              train_iqm=None if th is None else S.iqm(th),
                              partial=bool(r.partial or (rec is not None and not at))))
    return dict(cells=cells, lrs=sorted({c["lr"] for c in cells}))


# ================================================================================================ 4. PDC heads
def pdc_heads(final: dict, boot: int, seed: int) -> dict:
    out = {}
    for a, runs in final.items():
        if a not in R.PDC_ANCHORS:
            continue
        per_head, per_seed, checks = {}, {}, []
        for r in runs:
            rec, at = r.final_eval()
            if rec is None:
                continue
            per_head.setdefault("base", {})[r.seed] = r.eval_hns(rec)
            for h, d in (rec.get("heads") or {}).items():
                hv = R.hns_vector(r.games, R.nan_list(d.get("mean") or []))
                per_head.setdefault(h, {})[r.seed] = hv
                st = _num(d.get("hns_iqm"))
                if st is not None:
                    checks.append(abs(S.iqm(hv) - st))
            per_seed[r.seed] = dict(run=r.label, eval_step=int(rec["step"]), at_target=at,
                                    has_heads=bool(rec.get("heads")), partial=r.partial)
        rows = []
        for h in sorted(per_head, key=head_key):
            seeds = sorted(per_head[h])
            X = np.array([per_head[h][s] for s in seeds])
            rows.append(dict(head=h, seeds=seeds, per_seed_iqm={s: S.iqm(per_head[h][s]) for s in seeds},
                             pooled=S.bootstrap_iqm(X, boot, S.rng_for(seed, f"heads/{a}/{h}"))))
        out[a] = dict(rows=rows, runs=per_seed, max_stored_iqm_diff=max(checks) if checks else None,
                      any_heads=any(v["has_heads"] for v in per_seed.values()))
    return out


# ================================================================================================ 5. value bias
def _vb(run) -> list:
    out = []
    for rec in run.eval_records():
        vb = rec.get("value_bias")
        if not vb or vb.get("bias") is None:
            continue
        out.append(dict(step=int(rec["step"]), bias=R.nan_list(vb["bias"]), n=vb.get("n")))
    return out


def value_bias(mech: dict) -> dict:
    res = {}
    for a, runs in mech.items():
        per_run, steps = {}, set()
        for r in runs:
            ser = _vb(r)
            if not ser:
                continue
            st = np.array([s["step"] for s in ser], np.float64)
            B = np.array([s["bias"] for s in ser])                      # (n_eval, G)
            G = B.shape[1]
            slopes = np.array([S.slope(st / 1e5, B[:, g]) for g in range(G)])
            abs_slopes = np.array([S.slope(st / 1e5, np.abs(B[:, g])) for g in range(G)])
            rec, at = r.final_eval()
            sp = None
            if rec is not None and rec.get("value_bias"):
                sp = S.spearman(R.nan_list(rec["value_bias"]["bias"]), r.eval_hns(rec))
                sp.update(step=int(rec["step"]), at_target=at)
            per_step = []
            for s_, b in zip(st, B):
                fin = b[np.isfinite(b)]
                q = S.quartiles(b)
                per_step.append(dict(step=int(s_), median=q["median"], q25=q["q25"], q75=q["q75"],
                                     std=float(np.std(fin)) if fin.size else None,
                                     mean_abs=float(np.mean(np.abs(fin))) if fin.size else None,
                                     n_pos=int((fin > 0).sum()), n_neg=int((fin < 0).sum()), n_games=int(fin.size)))
                steps.add(int(s_))
            per_run[r.seed] = dict(run=r.label, partial=r.partial, steps=st.astype(int).tolist(), bias=B,
                                   slope_per_100k=slopes, abs_slope_per_100k=abs_slopes, spearman_final=sp,
                                   per_step=per_step)
        if not per_run:
            res[a] = dict(per_run={}, per_step=[], growth=None, spearman=None)
            continue
        # per evaluation step: mean over the seeds that reached it
        agg = []
        for s_ in sorted(steps):
            rows = [ps for pr in per_run.values() for ps in pr["per_step"] if ps["step"] == s_]
            keyv = lambda k: [x[k] for x in rows if x[k] is not None]  # noqa: E731
            agg.append(dict(step=s_, n_runs=len(rows),
                            **{k: (float(np.mean(keyv(k))) if keyv(k) else None)
                               for k in ("median", "std", "mean_abs", "n_pos", "n_neg", "n_games")},
                            median_min=min(keyv("median")) if keyv("median") else None,
                            median_max=max(keyv("median")) if keyv("median") else None))
        # growth: per game, the mean over seeds of the per-run slope
        SL = np.array([pr["slope_per_100k"] for pr in per_run.values()])
        AS = np.array([pr["abs_slope_per_100k"] for pr in per_run.values()])
        with np.errstate(invalid="ignore"):
            ms = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in SL.T])
            ma = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in AS.T])
        pos_seeds = [int((np.isfinite(c) & (c > 0)).sum()) for c in SL.T]
        growth = dict(mean_slope_per_game=ms, games_slope_pos=int((ms > 0).sum()),
                      games_slope_neg=int((ms < 0).sum()), games_slope_na=int((~np.isfinite(ms)).sum()),
                      games_abs_grows=int((ma > 0).sum()), median_slope=S.quartiles(ms)["median"],
                      seeds_with_positive_slope_per_game=pos_seeds, runs_with_2plus_evals=int(
                          sum(len(pr["steps"]) >= 2 for pr in per_run.values())))
        # Spearman over games, final bias vs final HNS: per seed, and on the seed means
        rhos = [pr["spearman_final"]["rho"] for pr in per_run.values()
                if pr["spearman_final"] and pr["spearman_final"]["rho"] is not None]
        fin_b, fin_h = [], []
        for r in runs:
            rec, _ = r.final_eval()
            if rec is not None and rec.get("value_bias"):
                fin_b.append(R.nan_list(rec["value_bias"]["bias"]))
                fin_h.append(r.eval_hns(rec))
        with np.errstate(invalid="ignore"):
            mb = np.nanmean(np.array(fin_b), axis=0) if fin_b else None
            mh = np.nanmean(np.array(fin_h), axis=0) if fin_h else None
        sp = dict(per_seed={s: pr["spearman_final"] for s, pr in per_run.items()},
                  mean_rho=float(np.mean(rhos)) if rhos else None, n_rho=len(rhos),
                  on_seed_means=S.spearman(mb, mh) if mb is not None else None,
                  final_bias_seed_mean=mb, final_hns_seed_mean=mh)
        res[a] = dict(per_run=per_run, per_step=agg, growth=growth, spearman=sp)
    return res


# ================================================================================================ 6. horizon
def horizon_records(run, min_windows: int) -> list:
    """Per record with `horizon`: share (G, L), kept windows (G, L), KS and bias (G, L; NaN when too few)."""
    out = []
    for rec in run.evals:
        h = rec.get("horizon")
        if not h:
            continue
        nwin = np.array(h.get("n_windows") or [], np.float64)
        share = np.array([R.nan_list(row) for row in h.get("share") or []])
        if share.ndim != 2 or share.shape[0] != nwin.size:
            continue
        kept = np.rint(np.nan_to_num(share) * nwin[:, None]).astype(int)
        too_few = kept < min_windows
        ks = np.array([R.nan_list(row) for row in h["ks"]])
        bias = np.array([R.nan_list(row) for row in h["bias"]])
        ks[too_few] = np.nan
        bias[too_few] = np.nan
        out.append(dict(step=int(rec["step"]), kind=rec.get("kind") or "", n_windows=nwin.astype(int), share=share,
                        kept=kept, too_few=too_few, ks=ks, bias=bias, drawn_at_count=h.get("drawn_at_count")))
    return out


def horizon(mech: dict, min_windows: int) -> dict:
    res = {}
    for a, runs in mech.items():
        if a not in R.PDC_ANCHORS:
            continue
        per_run = {r.seed: dict(run=r.label, partial=r.partial, records=horizon_records(r, min_windows))
                   for r in runs}
        for pr in per_run.values():   # per run: median and IQR over games, per record and level
            pr["summary"] = [dict(step=x["step"], kind=x["kind"], level=lv + 1,
                                  share=S.quartiles(x["share"][x["n_windows"] > 0, lv]),
                                  ks=S.quartiles(x["ks"][:, lv]), bias=S.quartiles(x["bias"][:, lv]),
                                  too_few=int(x["too_few"][:, lv].sum()))
                             for x in pr["records"] for lv in range(x["share"].shape[1])]
        keys = sorted({(x["step"], x["kind"]) for pr in per_run.values() for x in pr["records"]})
        L = max((x["share"].shape[1] for pr in per_run.values() for x in pr["records"]), default=0)
        summary = []
        for step, kind in keys:
            recs = [x for pr in per_run.values() for x in pr["records"] if x["step"] == step and x["kind"] == kind]
            for lv in range(L):
                sh = _cat([x["share"][x["n_windows"] > 0, lv] for x in recs if x["share"].shape[1] > lv])
                ks = _cat([x["ks"][:, lv] for x in recs if x["ks"].shape[1] > lv])
                bi = _cat([x["bias"][:, lv] for x in recs if x["bias"].shape[1] > lv])
                tf = int(sum(x["too_few"][:, lv].sum() for x in recs if x["too_few"].shape[1] > lv))
                summary.append(dict(step=step, kind=kind, level=lv + 1, n_runs=len(recs),
                                    share=S.quartiles(sh), ks=S.quartiles(ks), bias=S.quartiles(bi),
                                    eligible=int(np.isfinite(ks).sum()), too_few=tf))
        res[a] = dict(per_run=per_run, summary=summary, L=L)
    return res


# ================================================================================================ 7. curves
def rolling_train_iqm(run, window: int, every: int) -> dict | None:
    """IQM over games of the HNS of the training return, rolling over `window` steps, at every `every` steps.
    Per game: mean raw return of the games that ended in (t - window, t]; with none, the last completed game
    (the convention of logging_utils.training_scores); NaN before the first completed game."""
    if not run.episodes:
        return None
    G = len(run.games)
    ep = np.array([[e[0], e[1], np.nan if e[2] is None else e[2]] for e in run.episodes], np.float64)
    end = int(max(ep[:, 0].max(), run.step or 0, max((c.get("step", 0) for c in run.curve), default=0)))
    pts = np.arange(window, end + 1, every, dtype=np.int64)
    if pts.size == 0:
        pts = np.array([end], np.int64)
    per_game = []
    for g in range(G):
        m = ep[:, 1] == g
        per_game.append((ep[m, 0], ep[m, 2]))
    vals, nfb, nmiss = [], [], []
    for t in pts:
        raw, fb, miss = np.full(G, np.nan), 0, 0
        for g, (sg, rg) in enumerate(per_game):
            lo = np.searchsorted(sg, t - window, side="right")
            hi = np.searchsorted(sg, t, side="right")
            if hi > lo:
                raw[g] = np.nanmean(rg[lo:hi])
            elif hi > 0:
                raw[g] = rg[hi - 1]
                fb += 1
            else:
                miss += 1
        vals.append(S.iqm(R.hns_vector(run.games, raw)))
        nfb.append(fb)
        nmiss.append(miss)
    return dict(steps=pts, iqm=np.array(vals), n_fallback=nfb, n_missing=nmiss)


def curves(mech: dict, window: int, every: int) -> dict:
    res = {}
    for a, runs in mech.items():
        per_run = {r.seed: rolling_train_iqm(r, window, every) for r in runs}
        per_run = {s: c for s, c in per_run.items() if c is not None}
        pts = sorted({int(t) for c in per_run.values() for t in c["steps"]})
        lookup = [dict(zip(c["steps"].tolist(), c["iqm"].tolist())) for c in per_run.values()]
        mean, lo, hi, n = [], [], [], []
        for t in pts:
            v = [d[t] for d in lookup if t in d and np.isfinite(d[t])]
            mean.append(float(np.mean(v)) if v else None)
            lo.append(min(v) if v else None)
            hi.append(max(v) if v else None)
            n.append(len(v))
        res[a] = dict(steps=pts, mean=mean, min=lo, max=hi, n_seeds=n, per_run=per_run,
                      partial=[r.label for r in runs if r.partial])
    return res


# ================================================================================================ 8. spread
def _cv(x):
    x = x[np.isfinite(x)]
    if x.size < 2 or x.mean() <= 0:
        return np.nan
    return float(x.std() / x.mean())


def _maxmin(x):
    x = x[np.isfinite(x)]
    if x.size < 2 or x.min() <= 0:
        return np.nan
    return float(x.max() / x.min())


SPREAD_KEYS = ("loss_cv", "loss_maxmin", "head_loss_cv", "head_loss_maxmin", "gn_cv", "gn_maxmin")


def spread_rows(run) -> list:
    """Per curve row with `diag`: spread over games of the per-task loss (all heads: task/loss), of the acting
    head's loss (task/loss/main or task/loss/base) and of the per-task gradient norm (task/grad_norm)."""
    acting = "base" if run.is_pdc else "main"
    out = []
    for r in run.curve:
        d = r.get("diag")
        if not d:
            continue
        loss = R.nan_list(d.get("task/loss") or [])
        hl = R.nan_list(d.get(f"task/loss/{acting}") or [])
        gn = R.nan_list(d.get("task/grad_norm") or [])
        out.append(dict(step=int(r["step"]), loss_cv=_cv(loss), loss_maxmin=_maxmin(loss), head_loss_cv=_cv(hl),
                        head_loss_maxmin=_maxmin(hl), gn_cv=_cv(gn), gn_maxmin=_maxmin(gn)))
    return out


def gn_series(run) -> dict:
    """curve rows `gn`: {metric: [[step, value], ...]} -> {metric: (steps, values)} over the whole run."""
    acc = {}
    for r in run.curve:
        for m, pairs in (r.get("gn") or {}).items():
            for s_, v in pairs:
                acc.setdefault(m, []).append((int(s_), np.nan if v is None else float(v)))
    return {m: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for m, v in acc.items()}


def _window_mean(steps, vals, end, width):
    steps = np.asarray(steps, np.float64)
    vals = np.asarray(vals, np.float64)
    m = (steps > end - width) & (steps <= end) & np.isfinite(vals)
    return float(vals[m].mean()) if m.any() else np.nan


def spread(mech: dict) -> dict:
    """Per anchor: spread over games at CHECKPOINTS x steps_target (mean of the rows in the last 10 % of steps
    before each checkpoint; mean and min-max over seeds); per-head gradient norms likewise."""
    res = {}
    for a, runs in mech.items():
        per_run, gnr = {}, {}
        for r in runs:
            rows = spread_rows(r)
            T = r.steps_target
            st = [x["step"] for x in rows]
            at = {}
            for c in CHECKPOINTS:
                at[c] = {k: _window_mean(st, [x[k] for x in rows], c * T, 0.1 * T) for k in SPREAD_KEYS}
            per_run[r.seed] = dict(run=r.label, partial=r.partial, rows=rows, at=at)
            g = gn_series(r)
            gnr[r.seed] = dict(n_points={m: int(len(v)) for m, (_, v) in g.items()},
                               at={m: {c: _window_mean(s_, v, c * T, 0.1 * T) for c in CHECKPOINTS}
                                   for m, (s_, v) in g.items()})
        agg = {}
        for c in CHECKPOINTS:
            agg[c] = {}
            for k in SPREAD_KEYS:
                v = [pr["at"][c][k] for pr in per_run.values() if np.isfinite(pr["at"][c][k])]
                agg[c][k] = dict(mean=float(np.mean(v)) if v else None, min=min(v) if v else None,
                                 max=max(v) if v else None, n=len(v))
        metrics = sorted({m for x in gnr.values() for m in x["at"]},
                         key=lambda m: (m.split("/")[0], head_key(m.split("/", 1)[-1])))
        gagg = {}
        for m in metrics:
            gagg[m] = {}
            for c in CHECKPOINTS:
                v = [x["at"][m][c] for x in gnr.values() if m in x["at"] and np.isfinite(x["at"][m][c])]
                gagg[m][c] = dict(mean=float(np.mean(v)) if v else None, n=len(v))
        res[a] = dict(per_run=per_run, at=agg, gn_per_run=gnr, gn_at=gagg,
                      partial=[r.label for r in runs if r.partial])
    return res


# ================================================================================================ figures
def figures(out_dir: str, cur: dict, main: dict, spr: dict, games: list, mech_label: str) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    colors = {a: plt.get_cmap("tab10")(i) for i, a in enumerate(R.ANCHOR_ORDER)}

    # training-return IQM vs step
    fig, ax = plt.subplots(figsize=(9, 5))
    for a, c in cur.items():
        if not c["steps"]:
            continue
        st = np.array(c["steps"], np.float64)
        mean = np.array([np.nan if v is None else v for v in c["mean"]])
        lo = np.array([np.nan if v is None else v for v in c["min"]])
        hi = np.array([np.nan if v is None else v for v in c["max"]])
        col = colors.get(a, "k")
        ax.plot(st, mean, color=col, label=f"{a} (n={max(c['n_seeds'], default=0)})")
        ax.fill_between(st, lo, hi, color=col, alpha=0.2, linewidth=0)
    ax.set_xlabel("joint step (agent steps per game)")
    ax.set_ylabel("IQM over games of training-return HNS")
    ax.set_title(f"Training return, rolling window ({mech_label}); line = mean over seeds, band = min-max")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_train_return_iqm.png")
    fig.savefig(p, dpi=100)
    plt.close(fig)
    files.append(os.path.basename(p))

    # final-evaluation HNS per game
    if main:
        fig, ax = plt.subplots(figsize=(12, 5))
        n = len(main)
        x = np.arange(len(games))
        for i, (a, m) in enumerate(main.items()):
            rows = [ps["eval_hns"] for ps in m["per_seed"] if ps["eval_hns"] is not None]
            if not rows:
                continue
            X = np.array(rows)
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(X, 0)
            off = (i - (n - 1) / 2) * 0.12
            col = colors.get(a, "k")
            ax.vlines(x + off, np.nanmin(X, 0), np.nanmax(X, 0), color=col, linewidth=1)
            ax.plot(x + off, mu, "o", color=col, markersize=4, label=f"{a} (n={X.shape[0]})")
        ax.set_xticks(x)
        ax.set_xticklabels(games, rotation=60, ha="right", fontsize=8)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.axhline(1, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_ylabel("final-evaluation HNS (symlog)")
        ax.set_title("Final evaluation per game: marker = mean over seeds, line = min-max over seeds")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        p = os.path.join(out_dir, "fig_final_eval_hns_per_game.png")
        fig.savefig(p, dpi=100)
        plt.close(fig)
        files.append(os.path.basename(p))

    # per-task spread over training
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, s in spr.items():
        col = colors.get(a, "k")
        for ax, key, lab in ((axes[0], "head_loss_cv", "CV over games of the acting head's per-task loss"),
                             (axes[1], "gn_cv", "CV over games of the per-task gradient norm")):
            first = True
            for pr in s["per_run"].values():
                st = [x["step"] for x in pr["rows"]]
                v = [x[key] for x in pr["rows"]]
                if st:
                    ax.plot(st, v, color=col, alpha=0.7, linewidth=1, label=a if first else None)
                    first = False
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("joint step")
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Per-task spread ({mech_label}); one line per run", fontsize=10)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_task_spread.png")
    fig.savefig(p, dpi=100)
    plt.close(fig)
    files.append(os.path.basename(p))
    return files


# ================================================================================================ markdown
def markdown(res: dict, final_runs: list, grid_runs: list, mech_runs: list) -> str:
    meta = res["meta"]
    G = meta["n_games"]
    L = []
    all_runs = final_runs + grid_runs
    n_part = sum(r.partial for r in all_runs)
    L += ["# Report 01: analysis tables (generated by `pdc_mta.report01`)", ""]
    status = ("ALL RUNS FINISHED." if n_part == 0 else
              f"PARTIAL DATA: {n_part} of {len(all_runs)} runs are not finished. Every table that uses one says so.")
    L += [f"**Status:** {status}", "",
          f"Inputs: {len(final_runs)} final runs, {len(grid_runs)} grid runs. Bootstrap: {meta['boot']} replicates, "
          f"seed {meta['seed']}, 95 % percentile intervals. Sections 5–8 use: {meta['mechanism_set']}.", ""]

    # 0 inventory
    L += ["## 0. Run inventory", "",
          "A run is finished only if summary status is `done` and step ≥ steps_target. `dropped` counts the rows "
          "removed by the restart dedupe (curve / eval / episodes). `HNS check`: largest relative difference "
          "between the recomputed and the stored HNS (rounding gives up to about 5e-5).", ""]
    rows = []
    for setname, rs in (("final", final_runs), ("grid", grid_runs)):
        for r in sorted(rs, key=lambda r: (R.anchor_key(r.anchor), r.lr, r.seed)):
            chk = res["hns_checks"][f"{setname}:{r.label}"]
            ev = ",".join(str(int(x["step"])) for x in r.eval_records()) or "—"
            rows.append([setname, r.label, r.anchor, r.seed, f"{r.lr:g}", r.setting, r.status or "—",
                         f"{r.step if r.step is not None else '—'}/{r.steps_target}",
                         "finished" if r.finished else "**PARTIAL**", ev,
                         "/".join(str(r.dropped[k]) for k in ("curve.jsonl", "eval.jsonl", "episodes.jsonl")),
                         f"{max(chk['eval'], chk['train']):.1e}" + ("" if chk["ok"] else " **CHECK**"),
                         "; ".join(r.notes) or ""])
    L += table(["set", "run", "anchor", "seed", "lr", "setting", "status", "step/target", "state", "eval steps",
                "dropped c/e/ep", "HNS check", "notes"], rows)
    if res["notes"]:
        L += ["", "Duplicate runs: " + "; ".join(res["notes"])]
    L += [""]

    # 1 main
    L += ["## 1. Main comparison (project.md §6.6)", "",
          "IQM of HNS over all game × seed scores of the final runs, with a stratified-bootstrap 95 % interval "
          "(seeds resampled within each game). Evaluation: the `eval.jsonl` record at step = steps_target "
          "(cfg.eval_games games per task, ε = 0.001). Training: summary `train_hns` (the selection metric: mean raw score of "
          "the games that ended in the last 10 % of steps). A PARTIAL run without a record at steps_target "
          "uses its last evaluation and its latest summary (see the eval step column).", ""]
    main = res["main"]
    if not main:
        L += ["No final runs.", ""]
    else:
        L += [denom(final_runs, G, f"IQM over (seeds × {G}) scores per anchor.")]
        L += [""]
        rows = []
        for a, m in main.items():
            ps = m["per_seed"]
            esteps = sorted({p["eval_step"] for p in ps if p["eval_step"] is not None})
            per = ", ".join(f"s{p['seed']}: {f(p['eval_iqm'])}" for p in ps)
            flag = f"**PARTIAL** ({len(m['partial'])})" if m["partial"] else "final"
            rows.append([a, ",".join(f"{x:g}" for x in m["lrs"]), len(m["seeds_eval"]),
                         ",".join(map(str, esteps)) or "—", fci_n(m["eval"], len(m["seeds_eval"])),
                         fci_n(m["train"], len(m["seeds_train"])), per, flag])
        L += table(["anchor", "lr", "seeds (eval)", "eval step", "IQM eval HNS [95 % CI]",
                    "IQM train HNS [95 % CI]", "per-seed eval IQM", "status"], rows)
        miss = [(a, m["missing_eval"]) for a, m in main.items() if m["missing_eval"]]
        if miss:
            L += ["", "Runs without any evaluation record (left out of the eval column): " +
                  "; ".join(f"{a}: {', '.join(x)}" for a, x in miss)]
        L += [""]

    # 2 pairwise
    L += ["## 2. Pairwise comparisons (all pairs, none singled out)", "",
          "Δ IQM = IQM(A) − IQM(B), paired by game and seed index (common seeds only), stratified-bootstrap 95 % "
          "interval. P(A > B): rliable's probability of improvement (per game Mann–Whitney U / (n_A n_B), ties "
          "1/2, mean over games), interval from an independent stratified bootstrap. Wins: games where the mean over "
          "seeds of A is above / below that of B; ties = equal means; n/a = a mean is missing.", ""]
    for metric, title in (("eval", "Final-evaluation HNS (the reported metric)"),
                          ("train", "Training-return HNS (secondary)")):
        if not res["pairwise"]:
            L += ["No pairs (fewer than 2 anchors).", ""]
            break
        L += [f"### {title}", "", denom(final_runs, G), ""]
        rows = []
        for p in res["pairwise"]:
            d = p[metric]
            w = d["wins"]
            n_poi = 1 if len(d["seeds_a"]) == 1 and len(d["seeds_b"]) == 1 else 2
            rows.append([p["a"], p["b"], len(d["paired_seeds"]), fci_n(d["diff"], len(d["paired_seeds"])),
                         fci_n(d["poi"], n_poi),
                         f"{w['a_wins']} / {w['b_wins']} / {w['ties']} / {w['missing']}",
                         f"**PARTIAL** ({len(p['partial'])})" if p["partial"] else "final"])
        L += table(["A", "B", "paired seeds", "Δ IQM [95 % CI]", "P(A > B) [95 % CI]",
                    "wins A / B / ties / n/a", "status"], rows)
        L += [""]

    # 3 grid
    L += ["## 3. Grid view (project.md §6.5)", ""]
    gv = res["grid"]
    if not gv["cells"]:
        L += ["No grid runs.", ""]
    else:
        L += ["One run per cell (seed 0); no interval. Eval = IQM over games of the final-evaluation HNS; "
              "train = IQM of the training-return HNS (selection metric).", "", denom(grid_runs, G), ""]
        L += ["### Each anchor at lr 1e-4 (centre setting)", ""]
        rows = []
        for c in gv["cells"]:
            if abs(c["lr"] - LR_CENTRE) < 1e-12 and c["setting"] == "centre":
                rows.append([c["anchor"], c["seed"], f"{c['step']}/{c['steps_target']}", c["eval_step"] or "—",
                             f(c["eval_iqm"]), f(c["train_iqm"]), "**PARTIAL**" if c["partial"] else "final"])
        L += table(["anchor", "seed", "step/target", "eval step", "IQM eval HNS", "IQM train HNS", "status"], rows)
        L += ["", "### Full grid (cell: eval IQM / train IQM; * = PARTIAL)", ""]
        lrs = gv["lrs"]
        keys = []
        for c in gv["cells"]:
            if (c["anchor"], c["setting"]) not in keys:
                keys.append((c["anchor"], c["setting"]))
        rows = []
        for a, st in keys:
            row = [a, st]
            for lr in lrs:
                c = [x for x in gv["cells"] if x["anchor"] == a and x["setting"] == st and x["lr"] == lr]
                row.append("—" if not c else f"{f(c[0]['eval_iqm'])} / {f(c[0]['train_iqm'])}"
                           + ("*" if c[0]["partial"] else ""))
            rows.append(row)
        L += table(["anchor", "setting"] + [f"lr {x:g}" for x in lrs], rows)
        L += [""]

    # 4 PDC heads
    L += ["## 4. PDC per-head evaluation (final record `heads`)", "",
          "Acting with each head at the final evaluation. HNS per head is recomputed from the stored per-game mean "
          "scores. Pooled = IQM over game × seed scores with a stratified-bootstrap 95 % interval.", ""]
    ph = res["pdc_heads"]
    if not ph:
        L += ["No PDC final runs.", ""]
    for a, d in ph.items():
        runs_a = [r for r in final_runs if r.anchor == a]
        L += [f"### {a}", "", denom(runs_a, G), ""]
        if not d["any_heads"]:
            L += ["No final record holds `heads` (the run did not use --eval-all-heads, or has not finished). "
                  "Only the base head is shown.", ""]
        seeds = sorted(d["runs"])
        rows = []
        for row in d["rows"]:
            rows.append([row["head"] + (" (acting)" if row["head"] == "base" else "")]
                        + [f(row["per_seed_iqm"].get(s)) for s in seeds]
                        + [len(row["seeds"]), fci_n(row["pooled"], len(row["seeds"]))])
        L += table(["head"] + [f"seed {s}" for s in seeds] + ["seeds", "pooled IQM [95 % CI]"], rows)
        if d["max_stored_iqm_diff"] is not None:
            L += ["", f"Largest |recomputed − stored| head IQM: {d['max_stored_iqm_diff']:.1e}."]
        L += [""]

    # 5 value bias
    mech_label = meta["mechanism_set"]
    L += ["## 5. Value bias (project.md §6.8)", "",
          "Bias = predicted Q(s_t, a_t) − realised discounted return of the same policy, normalised units, "
          "from the evaluation games (`eval.jsonl` `value_bias.bias`, one value per game). A positive bias is an "
          "over-estimate. The normalisation differs per game (Ḡ), so compare games with care.", "",
          denom(mech_runs, G, f"Set: {mech_label}."), ""]
    vb = res["value_bias"]
    rows = []
    for a, d in vb.items():
        for s_ in d["per_step"]:
            rows.append([a, s_["step"], s_["n_runs"], f(s_["median"]), f"{f(s_['median_min'])} – {f(s_['median_max'])}",
                         f(s_["std"]), f(s_["mean_abs"]), f(s_["n_pos"], 1), f(s_["n_neg"], 1)])
    L += ["### Bias over games, per evaluation step (mean over seeds)", ""]
    L += table(["anchor", "step", "runs", "median", "median min–max over seeds", "std over games",
                "mean |bias|", "games > 0", "games < 0"], rows) if rows else ["No value-bias records."]
    L += ["", "### Growth over training", "",
          "Per run and game: least-squares slope of the bias against step (per 100k steps) over the evaluation "
          "points; per game the mean over seeds. Needs ≥ 2 evaluation points.", ""]
    rows = []
    for a, d in vb.items():
        g = d["growth"]
        if g is None:
            continue
        rows.append([a, g["runs_with_2plus_evals"], g["games_slope_pos"], g["games_slope_neg"], g["games_slope_na"],
                     g["games_abs_grows"], f(g["median_slope"])])
    L += table(["anchor", "runs with ≥ 2 evals", "games: slope > 0", "slope < 0", "n/a", "games: |bias| grows",
                "median slope / 100k"], rows) if rows else ["No growth data."]
    L += ["", "### Spearman correlation over games: final bias vs final-evaluation HNS", "",
          "Per seed, over the games with both values; and on the seed means per game.", ""]
    rows = []
    for a, d in vb.items():
        sp = d["spearman"]
        if sp is None:
            continue
        per = ", ".join(f"s{s}: {f((v or {}).get('rho'))} (n {(v or {}).get('n', 0)})" for s, v in sp["per_seed"].items())
        osm = sp["on_seed_means"] or {}
        rows.append([a, per, f(sp["mean_rho"]), f"{f(osm.get('rho'))} (p {f(osm.get('p'))}, n {osm.get('n', 0)})"])
    L += table(["anchor", "per seed ρ", "mean ρ over seeds", "ρ on seed means"], rows) if rows else ["No data."]
    L += ["", "### Final bias per game (mean over seeds)", ""]
    anchors_vb = [a for a, d in vb.items() if d["spearman"] and d["spearman"]["final_bias_seed_mean"] is not None]
    if anchors_vb:
        rows = []
        for gi, g in enumerate(meta["games"]):
            rows.append([g] + [f(vb[a]["spearman"]["final_bias_seed_mean"][gi], 2) for a in anchors_vb])
        L += table(["game"] + anchors_vb, rows)
    else:
        L += ["No final value-bias records."]
    L += [""]

    # 6 horizon
    hz = res["horizon"]
    L += ["## 6. Horizon check (PDC, project.md §6.8)", "",
          f"Per game and level: share of probe windows kept (on-policy), KS distance of the PIT values from uniform, "
          f"mean(level-k mean − y_k). Kept windows = share × n_windows. A (game, level) with fewer than "
          f"{meta['min_windows']} kept windows is \"too few\": its KS and bias are left out (its share is still "
          f"counted). Summary: median [25 %, 75 %] over game × seed pairs.", ""]
    if not hz:
        L += ["No PDC runs in the set.", ""]
    for a, d in hz.items():
        runs_a = [r for r in mech_runs if r.anchor == a]
        L += [f"### {a}", "", denom(runs_a, G, f"Set: {mech_label}."), ""]
        rows = [[s_["step"], s_["kind"], f"L{s_['level']}", s_["n_runs"], fq(s_["share"]), fq(s_["ks"]),
                 fq(s_["bias"]), s_["eligible"], s_["too_few"]] for s_ in d["summary"]]
        L += table(["step", "record", "level", "runs", "share", "KS", "mean(level − y_k)", "eligible (game×seed)",
                    "too few"], rows) if rows else ["No horizon records."]
        # per game at the last evaluation step
        last = max((x["step"] for pr in d["per_run"].values() for x in pr["records"] if x["kind"] == "eval"),
                   default=None)
        if last is not None:
            recs = [x for pr in d["per_run"].values() for x in pr["records"] if x["step"] == last and x["kind"] == "eval"]
            Lv = d["L"]
            L += ["", f"KS per game and level at step {last} (mean over the seeds with enough windows; (k/n) = only "
                      f"k of n seeds had enough):", ""]
            rows = []
            for gi, g in enumerate(meta["games"]):
                row = [g]
                for lv in range(Lv):
                    v = [x["ks"][gi, lv] for x in recs if gi < x["ks"].shape[0] and lv < x["ks"].shape[1]]
                    ok = [y for y in v if np.isfinite(y)]
                    if not ok:
                        row.append("too few")
                    else:
                        row.append(f(np.mean(ok), 2) + ("" if len(ok) == len(v) else f" ({len(ok)}/{len(v)})"))
                rows.append(row)
            L += table(["game"] + [f"L{k + 1}" for k in range(Lv)], rows)
        L += [""]

    # 7 curves
    cur = res["curves"]
    L += ["## 7. Curves", "",
          f"`fig_train_return_iqm.png`: IQM over games of the training-return HNS (rolling window of "
          f"{meta['curve_window']} steps; a game without a completed game in the window uses its last completed "
          f"game), mean over seeds with the min–max band. `fig_final_eval_hns_per_game.png`: final-evaluation HNS "
          f"per game. Set: {mech_label}.", "", denom(mech_runs, G), "", "Training-return IQM at fractions of the "
          f"run (mean [min, max] over seeds):", ""]
    rows = []
    for a, c in cur.items():
        T = max((r.steps_target for r in mech_runs if r.anchor == a), default=0)
        row = [a]
        for frac in CHECKPOINTS:
            t = int(round(frac * T))
            le = [i for i, x in enumerate(c["steps"]) if x <= t]
            if le:
                i = le[-1]
                at = "" if c["steps"][i] == t else f" at {c['steps'][i]}"
                row.append(f"{f(c['mean'][i])} [{f(c['min'][i])}, {f(c['max'][i])}] (n {c['n_seeds'][i]}){at}")
            else:
                row.append("—")
        rows.append(row)
    L += table(["anchor"] + [f"{int(fr * 100)} %" for fr in CHECKPOINTS], rows) if rows else ["No episodes."]
    L += [""]

    # 8 spread
    spr = res["spread"]
    L += ["## 8. Per-task loss and gradient-norm spread; per-head gradient norms", "",
          "From `curve.jsonl` `diag` (per-task loss and gradient norm on each game's 9 batch rows, every "
          "`diag_every` steps). CV = std / mean over games; max/min over games. Head loss = the acting head "
          "(`main`, or `base` for PDC); all-head loss = `task/loss` (PDC: base + levels). For c51_precond "
          "`task/loss` is the preconditioner surrogate (its sign varies), so its CV is not defined (—). Each cell: "
          "mean over the rows in the last 10 % of steps before the checkpoint, then the mean over seeds. CV and "
          "max/min are left out (—) where the mean or the minimum over games is ≤ 0.", "",
          denom(mech_runs, G, f"Set: {mech_label}."), ""]
    rows = []
    for a, s in spr.items():
        for c in CHECKPOINTS:
            x = s["at"][c]
            rows.append([a, f"{int(c * 100)} %", x["head_loss_cv"]["n"], f(x["head_loss_cv"]["mean"]),
                         f(x["head_loss_maxmin"]["mean"], 2), f(x["loss_cv"]["mean"]), f(x["gn_cv"]["mean"]),
                         f(x["gn_maxmin"]["mean"], 2)])
    L += table(["anchor", "checkpoint", "runs", "CV head loss", "max/min head loss", "CV all-head loss",
                "CV grad norm", "max/min grad norm"], rows) if rows else ["No diag rows."]
    L += ["", "### Per-head gradient norms (curve `gn`; mean over the last 10 % of steps before each checkpoint, "
              "mean over seeds)", "",
          "`gnorm_shared/<head>` = ‖∂loss_head/∂shared parameters‖; `gnorm_feat/<head>` = ‖∂loss_head/∂torso "
          "features‖ (train.py gradnorm_one).", ""]
    rows = []
    for a, s in spr.items():
        for m, by_c in s["gn_at"].items():
            rows.append([a, m] + [f(by_c[c]["mean"], 4) for c in CHECKPOINTS])
    L += table(["anchor", "metric"] + [f"{int(c * 100)} %" for c in CHECKPOINTS], rows) if rows else ["No gn rows."]
    L += ["", f"Figure: `fig_task_spread.png`.", ""]
    return "\n".join(L) + "\n"


# ================================================================================================ driver
def analyse(final_patterns, grid_patterns, out_dir: str, boot: int = 5000, seed: int = 0, min_windows: int = 20,
            curve_window: int = 5000, curve_every: int = 1000) -> dict:
    with warnings.catch_warnings():
        # all-NaN slices (a game without data) give NaN, which every table shows as "—"
        warnings.filterwarnings("ignore", message=".*(empty slice|All-NaN).*", category=RuntimeWarning)
        return _analyse(final_patterns, grid_patterns, out_dir, boot, seed, min_windows, curve_window, curve_every)


def _analyse(final_patterns, grid_patterns, out_dir, boot, seed, min_windows, curve_window, curve_every) -> dict:
    final_runs = R.find_runs(final_patterns)
    grid_runs = R.find_runs(grid_patterns)
    if not final_runs and not grid_runs:
        raise SystemExit("no run folders found (each needs config.json)")
    notes = []
    final = group_final(final_runs, notes)
    grid = group_grid(grid_runs, notes)
    if final:
        mech, mech_label = final, "final runs"
    else:
        mech = {}
        for (a, st), by_lr in grid.items():
            for lr, r in by_lr.items():
                if st == "centre" and abs(lr - LR_CENTRE) < 1e-12:
                    mech.setdefault(a, []).append(r)
        mech_label = "grid runs at lr 1e-4 (no final runs given)"
    mech_runs = [r for rs in mech.values() for r in rs]
    used_final = [r for rs in final.values() for r in rs]
    used_grid = [r for by in grid.values() for r in by.values()]
    games = list((final_runs or grid_runs)[0].games)

    res = dict(meta=dict(boot=boot, seed=seed, min_windows=min_windows, curve_window=curve_window,
                         curve_every=curve_every, games=games, n_games=len(games), mechanism_set=mech_label,
                         n_final_runs=len(used_final), n_grid_runs=len(used_grid),
                         checkpoints=list(CHECKPOINTS)),
               notes=notes)
    res["runs"] = []
    res["hns_checks"] = {}
    for setname, rs in (("final", used_final), ("grid", used_grid)):
        for r in rs:
            chk = R.hns_check(r)
            res["hns_checks"][f"{setname}:{r.label}"] = chk
            res["runs"].append(dict(set=setname, run=r.label, anchor=r.anchor, seed=r.seed, lr=r.lr,
                                    setting=r.setting, status=r.status, step=r.step, steps_target=r.steps_target,
                                    finished=r.finished, eval_steps=[int(x["step"]) for x in r.eval_records()],
                                    dropped=r.dropped, bad_lines=r.bad_lines, hns_check=chk, notes=r.notes))
    res["main"] = main_comparison(final, boot, seed)
    res["pairwise"] = pairwise(final, boot, seed)
    res["grid"] = grid_view(grid)
    res["pdc_heads"] = pdc_heads(final, boot, seed)
    res["value_bias"] = value_bias(mech)
    res["horizon"] = horizon(mech, min_windows)
    res["curves"] = curves(mech, curve_window, curve_every)
    res["spread"] = spread(mech)

    os.makedirs(out_dir, exist_ok=True)
    md = markdown(res, used_final, used_grid, mech_runs)
    with open(os.path.join(out_dir, "report01_tables.md"), "w") as fh:
        fh.write(md)
    res["figures"] = figures(out_dir, res["curves"], res["main"], res["spread"], games, mech_label)
    with open(os.path.join(out_dir, "report01.json"), "w") as fh:
        json.dump(clean(res), fh, separators=(",", ":"))
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--final", nargs="*", default=[], help="globs of final result folders (results/pmt-final-*)")
    ap.add_argument("--grid", nargs="*", default=[], help="globs of grid result folders (results/pmt-grid-*)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-windows", type=int, default=20, help="horizon check: fewer kept windows = too few")
    ap.add_argument("--curve-window", type=int, default=5000, help="rolling window of the training-return curve")
    a = ap.parse_args(argv)
    res = analyse(a.final, a.grid, a.out, boot=a.boot, seed=a.seed, min_windows=a.min_windows,
                  curve_window=a.curve_window)
    n_part = sum(not r["finished"] for r in res["runs"])
    print(f"report01: {res['meta']['n_final_runs']} final + {res['meta']['n_grid_runs']} grid runs "
          f"({n_part} PARTIAL); wrote report01_tables.md, report01.json and {len(res['figures'])} figures to --out")
    drops = [(r["set"], r["run"], r["dropped"]) for r in res["runs"] if any(r["dropped"].values())]
    print(f"  restart dedupe: {len(drops)} runs with dropped rows"
          + "".join(f"\n    {s_}:{run} {d}" for s_, run, d in drops))
    for a_, m in res["main"].items():
        print(f"  {a_:<12} eval IQM {fci(m['eval'])}  train IQM {fci(m['train'])}  seeds {m['seeds_eval']}"
              + ("  PARTIAL" if m["partial"] else ""))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
