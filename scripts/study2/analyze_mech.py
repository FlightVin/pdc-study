"""Part B mechanism checks C1-C3: reproduction check and one table per registered prediction.

Design and predictions: research-artifacts/DECISIONS.md, entries 2026-11-20 13:30 and the 13:32 correction (brief
p1d-mech). Runs on the laptop with numpy and json only; it does not import ``pdc_*``.

Usage::

    python3 scripts/study2/analyze_mech.py --ref REF_DIR [REF_DIR ...] --new NEW_DIR [NEW_DIR ...] --out OUT_DIR
        [--boot 2000] [--boot-seed 20261120] [--warmup-base 200] [--warmup-long 1000] [--m3-T 0.05]
        [--p21-N 10] [--p21-T 0.05] [--p21-after 100]

Inputs: the compact files ``m1_*.npz``, ``m2_*.npz`` and ``m3_*.npz`` found recursively under each folder (files
ending in ``_raw.npz`` are skipped). ``--ref`` holds the registered measurements (p1d-b-m13 m1 and m3, p1d-b-m2 m2);
``--new`` holds the mechanism-check runs, with or without a tag. The script classifies each file by its ``meta``
(measurement, task, arm, warm-up and the options q_step, level_step, fixed_q_target and n_cand; an untagged file has
the defaults), not by its name.

Outputs ``mech_tables.md`` and ``mech_tables.json`` in ``--out``:
1. Reproduction. Each new file whose name equals a registered file's name, and whose settings agree, is compared
   with that file array by array: same dtype, same shape, exact equality (NaN equals NaN). ``meta`` is compared as
   JSON without the clock fields (``CLOCK_FIELDS``). Arrays that only the new file holds are listed. When the new
   file holds more explorer depths than the registered one, the rows of the registered depths are compared.
2. One table per prediction P1.1-P3.5: the measured value, the paired difference against the baseline (mean over
   seeds, 95 % percentile bootstrap interval over seeds), the threshold and the verdict. Each verdict rule is one
   function ``verdict_*`` whose docstring quotes DECISIONS. Where DECISIONS gives no refutation threshold, the coded
   rule uses the 95 % interval: "supported" if it lies on the predicted side, "refuted" if it lies on the other side,
   "undecided" otherwise.
3. Descriptive tables for P1.3 and P3.2.

Baselines: the default-option new files when they hold the needed array, else the registered files (both are the
same runs when the reproduction check passes). Bootstrap: ``--boot`` resamples of the seeds with replacement, drawn
from ``numpy.random.default_rng(--boot-seed)``; the same resamples pair the arrays of one statistic.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import warnings

import numpy as np

CLOCK_FIELDS = ("wall_s", "train_wall_s")              # meta fields that hold wall-clock time
SETTINGS_FIELDS = ("measure", "N", "T", "variant", "arm", "p", "k", "seeds", "episodes", "warmup", "level_init",
                   "checkpoints")
SUBSET_META = ("params", "steps_total", "lockstep_iters", "n_runs")   # differ when the new file has more depths
MECH_DEFAULTS = {"q_step": "const", "level_step": None, "fixed_q_target": "none", "n_cand": 4}
EXPLORERS = ("learned", "oracle", "oracle_model", "actions")
COIN_ACTION = 1        # task B2: the fork action that enters the coin path (pdc_toy1d.explore.tasks.task_B2)
P31_SMALL, P31_EXCESS = 0.5, 0.10
VERDICTS = ("supported", "refuted", "undecided")


# --------------------------------------------------------------------------------------------------------------------
# Verdict rules (one function per prediction; each docstring quotes DECISIONS 2026-11-20 13:30)
# --------------------------------------------------------------------------------------------------------------------

def verdict_p11(n_hold: int, n_seeds: int) -> str:
    """P1.1. DECISIONS: "P1.1 (trace) exploiter B2a: in ≥ 24/30 seeds, after the first post-warm-up snapshot (every 10
    episodes) with Q0(fork, coin) − Q0(fork, safe) < −0.05, the coin share of all later episodes is < 0.05; refuted
    below 15/30."

    Coded: ``n_hold`` = seeds that have such a snapshot and a later coin share < 0.05 (a seed without such a snapshot
    does not count as holding). Supported if n_hold ≥ 24/30 of the seeds, refuted if n_hold < 15/30 of the seeds,
    undecided otherwise.
    """
    if n_seeds <= 0:
        return "undecided"
    if 30 * n_hold >= 24 * n_seeds:
        return "supported"
    if 30 * n_hold < 15 * n_seeds:
        return "refuted"
    return "undecided"


def verdict_p12(b2a: float, b2b: float | None) -> str:
    """P1.2. DECISIONS: "P1.2 (control: Q0 step 1/n(s, a) instead of 0.1) exploiter late coin share (last 500
    episodes, seed mean) ≥ 0.2 in B2a (registered 0.001) and ≤ 0.1 in B2b; refuted if B2a < 0.05."

    Coded: supported if B2a ≥ 0.2 and B2b ≤ 0.1; refuted if B2a < 0.05; undecided otherwise (also when B2a or B2b
    is missing and the refutation rule does not apply).
    """
    if b2a is None or not math.isfinite(b2a):
        return "undecided"
    if b2a < 0.05:
        return "refuted"
    if b2a >= 0.2 and b2b is not None and math.isfinite(b2b) and b2b <= 0.1:
        return "supported"
    return "undecided"


def describe_p13(mean: float) -> str:
    """P1.3 (descriptive, no verdict). DECISIONS: "P1.3 (descriptive) with 1/n, k = 1 explorers in B2a end between
    0.3 and 0.7."

    Coded: reports whether the late coin share (last 500 episodes, seed mean) lies in [0.3, 0.7].
    """
    if mean is None or not math.isfinite(mean):
        return "n/a"
    return "inside [0.3, 0.7]" if 0.3 <= mean <= 0.7 else "outside [0.3, 0.7]"


def verdict_p20(max_excess: float | None, tol: float = 1e-6) -> str:
    """P2.0. DECISIONS: "P2.0 (identity, a code check) disagreement ≤ choice share (share of steps whose candidates
    hold ≥ 2 distinct actions)."

    Coded: ``max_excess`` = the largest (disagree_mean − choice_mean) over every checked block. Checked: every new
    file with ``choice_mean``, every arm except ε-greedy (its random action can differ from the exploiter's when all
    candidates agree), the blocks after the warm-up (warm-up actions are uniform, not the arm's rule). Supported if
    max_excess ≤ tol, refuted if it is larger, undecided if nothing was checked.
    """
    if max_excess is None or not math.isfinite(max_excess):
        return "undecided"
    return "supported" if max_excess <= tol else "refuted"


def verdict_p21(lo: float, hi: float, thr: float = 0.2) -> str:
    """P2.1. DECISIONS: "P2.1 where the explorers matched the exploiter (task B, N 10, T 0.05) the median choice share
    after episode 100 is < 0.2."

    DECISIONS gives no refutation threshold. Coded per explorer arm and depth: the choice share of each run after
    episode 100, its median over seeds, and the 95 % bootstrap interval [lo, hi] of that median. Supported if
    hi < 0.2, refuted if lo ≥ 0.2, undecided otherwise. The overall verdict combines the rows with :func:`combine`.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "undecided"
    if hi < thr:
        return "supported"
    if lo >= thr:
        return "refuted"
    return "undecided"


def verdict_p22(rows) -> str:
    """P2.2. DECISIONS: "P2.2 with N_c 16 at least one explorer arm changes its final success (task B) or late coin
    share (B2a) by ≥ 0.1 against N_c 4 (paired interval excludes 0), more than the exploiter changes; refuted if no
    explorer arm moves by 0.1."

    ``rows``: one dict per explorer arm and depth in each setting (task B (N, T) or B2a), with ``diff`` (paired mean
    change N_c 16 − N_c 4), ``lo``, ``hi`` (its 95 % interval) and ``exploiter_diff`` (the exploiter's mean change in
    the same setting; NaN if unknown). Coded: supported if some row has |diff| ≥ 0.1, an interval that excludes 0,
    and |diff| > |exploiter_diff|; refuted if no row has |diff| ≥ 0.1; undecided otherwise (or with no rows).
    """
    rows = [r for r in rows if math.isfinite(r["diff"])]
    if not rows:
        return "undecided"
    moved = [r for r in rows if abs(r["diff"]) >= 0.1]
    if not moved:
        return "refuted"
    for r in moved:
        excl = math.isfinite(r["lo"]) and math.isfinite(r["hi"]) and (r["lo"] > 0 or r["hi"] < 0)
        ex = r["exploiter_diff"]
        if excl and math.isfinite(ex) and abs(r["diff"]) > abs(ex):
            return "supported"
    return "undecided"


def verdict_p31(small_new: float, small_reg: float, excess_new: float, excess_reg: float) -> str:
    """P3.1. DECISIONS: "P3.1 (moving target is the source) with the frozen target and step 0.1, every learned gap
    whose projected exact gap is below one atom spacing is ≤ 0.5 spacing (registered 0.6–2 at N 10, up to 4.6 at
    N 20), and the p 0.7 excess over the exact gap is ≤ 10 % (registered 18–86 %); refuted if both stay above half
    their registered sizes."

    Coded with two summaries per run family (see :func:`m1_cell_stats`): ``small`` = the largest, over (N, p, k)
    cells, of the median learned gap (over seeds and the pairs whose projected exact gap is below one spacing), in
    atom spacings; ``excess`` = the largest, over (N, k) at p 0.7, of (median over pairs with exact gap above one
    spacing of seed-median learned gap / exact gap) − 1. Supported if small_new ≤ 0.5 and excess_new ≤ 0.10; refuted
    if small_new > 0.5 small_reg and excess_new > 0.5 excess_reg; undecided otherwise.
    """
    vals = (small_new, small_reg, excess_new, excess_reg)
    fin = [v is not None and math.isfinite(v) for v in vals]
    if fin[0] and fin[2] and small_new <= P31_SMALL and excess_new <= P31_EXCESS:
        return "supported"
    if all(fin) and small_new > 0.5 * small_reg and excess_new > 0.5 * excess_reg:
        return "refuted"
    return "undecided"


def describe_p32() -> str:
    """P3.2 (descriptive, no verdict). DECISIONS: "P3.2 (descriptive) the step-0.01 arm separates constant-step noise
    from the rest."

    Coded: the P3.1 summaries and the median W1(learned, exact) per (N, p, k) cell for the registered run, the frozen
    target at level step 0.1 and every other frozen-target run family found (for example level step 0.01).
    """
    return "descriptive"


def verdict_p33(lo: float, hi: float) -> str:
    """P3.3. DECISIONS: "P3.3 (deep-level lag) in B2a the learned-minus-oracle late coin share at k 4 and 8 shrinks by
    at least half against the 200-episode run."

    DECISIONS gives no refutation threshold. Coded per k: D_w = seed mean of (learned − oracle) late coin share after
    w warm-up episodes; s = |D_long| − 0.5 |D_200|, with the paired 95 % bootstrap interval [lo, hi] over seeds.
    Supported if hi ≤ 0, refuted if lo > 0, undecided otherwise. Overall (k 4 and 8): :func:`combine`.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "undecided"
    if hi <= 0:
        return "supported"
    if lo > 0:
        return "refuted"
    return "undecided"


def verdict_p34(lo: float, hi: float) -> str:
    """P3.4. DECISIONS: "P3.4 (direct lag measure) at the end of the warm-up, W1(learned level k, data-consistent exact
    level k) at (fork, coin) for k 4 and 8 is at least 2× smaller after 1,000 warm-up episodes than after 200."

    DECISIONS gives no refutation threshold. Coded per k: s = mean W1 after the long warm-up − 0.5 × mean W1 after
    200 (means over seeds, NaN ignored), with the paired 95 % bootstrap interval [lo, hi]. Supported if hi ≤ 0,
    refuted if lo > 0, undecided otherwise. Overall (k 4 and 8): :func:`combine`.
    """
    return verdict_p33(lo, hi)


def verdict_p35(lo: float, hi: float, thr: float = 0.2) -> str:
    """P3.5. DECISIONS: "P3.5 learned k 1 still ends ≥ 0.2 in B2a (its coin preference comes from spread, not lag)."

    DECISIONS gives no refutation threshold. Coded: the late coin share (last 500 episodes) after the long warm-up,
    seed mean with its 95 % bootstrap interval [lo, hi]. Supported if lo ≥ 0.2, refuted if hi < 0.2, undecided
    otherwise.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "undecided"
    if lo >= thr:
        return "supported"
    if hi < thr:
        return "refuted"
    return "undecided"


def combine(verdicts) -> str:
    """Overall verdict of a prediction made of several rows: refuted if any row is refuted, supported if every row is
    supported, undecided otherwise (and with no rows)."""
    v = list(verdicts)
    if not v:
        return "undecided"
    if "refuted" in v:
        return "refuted"
    if all(x == "supported" for x in v):
        return "supported"
    return "undecided"


# --------------------------------------------------------------------------------------------------------------------
# Loading and selection
# --------------------------------------------------------------------------------------------------------------------

def load(dirs, src: str) -> list:
    recs = []
    for d in dirs or []:
        for path in sorted(set(glob.glob(os.path.join(d, "**", "m[123]_*.npz"), recursive=True))):
            if path.endswith("_raw.npz"):
                continue
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            meta = json.loads(str(arrays.pop("meta")))
            recs.append(dict(path=path, name=os.path.basename(path)[:-4], src=src, meta=meta, z=arrays))
    return recs


def mech_key(meta) -> tuple:
    """(q_step, level_step, fixed_q_target, n_cand) of a file; level_step None when it equals the step."""
    m = {k: meta.get(k, v) for k, v in MECH_DEFAULTS.items()}
    ls = m["level_step"]
    if ls is not None and meta.get("step") is not None and abs(float(ls) - float(meta["step"])) < 1e-12:
        ls = None
    return (m["q_step"], None if ls is None else round(float(ls), 12), m["fixed_q_target"], int(m["n_cand"]))


def key_of(**over) -> tuple:
    d = dict(MECH_DEFAULTS)
    d.update(over)
    ls = d["level_step"]
    return (d["q_step"], None if ls is None else round(float(ls), 12), d["fixed_q_target"], int(d["n_cand"]))


DEFAULT_KEY = key_of()


def _eq(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


def matches(rec, measure: int, key=DEFAULT_KEY, **kv) -> bool:
    meta = rec["meta"]
    if meta.get("measure") != measure or mech_key(meta) != key:
        return False
    return all(_eq(meta.get(k), v) for k, v in kv.items())


def select(recs, measure: int, key=DEFAULT_KEY, need=None, **kv) -> list:
    return [r for r in recs if matches(r, measure, key, **kv) and (need is None or need in r["z"])]


def param_index(rec, param):
    prm = np.asarray(rec["z"].get("params", []), dtype=float)
    idx = np.flatnonzero(np.isclose(prm, float(param)))
    return int(idx[0]) if idx.size else None


def find_row(recs, measure: int, name: str, param, key=DEFAULT_KEY, **kv):
    """The [n, ...] row of array ``name`` for explorer depth / parameter ``param`` in the first matching file."""
    for rec in select(recs, measure, key, need=name, **kv):
        i = param_index(rec, param)
        if i is not None:
            return np.asarray(rec["z"][name][i]), rec
    return None, None


# --------------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------------

NAN = float("nan")


def boot(fn, arrays, n_boot: int, seed: int):
    """(point, lo, hi): ``fn(*arrays)`` and the 2.5 / 97.5 % percentiles of ``fn`` over seed resamples. All arrays
    share the resampled seed indices (paired). Resamples where ``fn`` is not finite are dropped."""
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
    n = arrays[0].shape[0]
    if n == 0:
        return NAN, NAN, NAN
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        point = float(fn(*arrays))
        vals = np.array([fn(*[a[i] for a in arrays]) for i in idx], dtype=np.float64)
    ok = vals[np.isfinite(vals)]
    if not ok.size:
        return point, NAN, NAN
    return point, float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))


def _nanmean(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(x)) if np.size(x) else NAN


def paired_diff(new, base, rec_new, rec_base, a):
    """Mean over seeds of new − base with its bootstrap interval; NaNs if the seeds differ."""
    if new is None or base is None:
        return NAN, NAN, NAN
    sn, sb = rec_new["z"].get("seeds"), rec_base["z"].get("seeds")
    if sn is None or sb is None or not np.array_equal(sn, sb):
        return NAN, NAN, NAN
    return boot(lambda x, y: np.nanmean(x - y), [new, base], a.boot, a.boot_seed)


def lockin_seed(gap, coin_cnt, warmup: int, every: int, n_total: int, thr: float = -0.05, share: float = 0.05):
    """P1.1 for one seed. ``gap`` [V]: Q0(fork, coin) − Q0(fork, safe) at the snapshots after episodes every, 2 every,
    ...; ``coin_cnt`` [V]: coin-path episodes per block of ``every`` episodes (the last block keeps any remainder).
    A snapshot counts as post-warm-up when it is taken at or after the end of the warm-up (episode count ≥ warmup).
    Returns dict(snap: index of the first post-warm-up snapshot with gap < thr or None, later: coin share of all later
    episodes, holds: later < share)."""
    gap = np.asarray(gap, dtype=np.float64)
    V = gap.size
    e_at = (np.arange(V) + 1) * every
    hit = np.flatnonzero((e_at >= warmup) & (gap < thr))
    if not hit.size:
        return dict(snap=None, later=NAN, holds=False)
    v = int(hit[0])
    n_later = n_total - e_at[v]
    if n_later <= 0:
        return dict(snap=v, later=NAN, holds=False)
    later = float(np.asarray(coin_cnt)[v + 1:].sum()) / n_later
    return dict(snap=v, later=later, holds=bool(later < share))


def m1_cell_stats(rec, i: int, dz: float) -> dict:
    """P3.1 / P3.2 statistics of the m1 file ``rec``, policy row ``i`` (one p), for every k.

    - ``small`` [K]: median learned gap over seeds and the (s, a) pairs whose projected exact gap (``proj_gap``) is
      below ``dz``, in units of ``dz``; ``small_seed`` [K, n]: the same per seed (median over those pairs);
    - ``excess`` [K]: (median over pairs with exact gap above ``dz`` of the seed-median learned gap / exact gap) − 1;
      ``excess_seed`` [K, n]: per seed, median over those pairs of learned gap / exact gap, minus 1;
    - ``w1`` [K]: median W1(learned, exact) over seeds and pairs.
    NaN where no pair qualifies.
    """
    z = rec["z"]
    ks = [int(k) for k in z["k"]]
    lg_all = np.asarray(z["learned_gap"][i], dtype=np.float64)          # [n, ns, 2, K]
    eg_all = np.asarray(z["exact_gap"][i], dtype=np.float64)            # [ns, 2, K]
    pg_all = np.asarray(z["proj_gap"][i], dtype=np.float64)
    n = lg_all.shape[0]
    out = dict(k=ks, small=[], small_seed=[], excess=[], excess_seed=[], w1=[])
    for j in range(len(ks)):
        lg, eg, pg = lg_all[..., j], eg_all[..., j], pg_all[..., j]
        small = pg < dz
        if small.any():
            x = lg[:, small]                                            # [n, n_small]
            out["small"].append(float(np.median(x)) / dz)
            out["small_seed"].append(np.median(x, axis=1) / dz)
        else:
            out["small"].append(NAN)
            out["small_seed"].append(np.full(n, NAN))
        big = eg > dz
        if big.any():
            out["excess"].append(float(np.median(np.median(lg, axis=0)[big] / eg[big])) - 1.0)
            out["excess_seed"].append(np.median(lg[:, big] / eg[big][None], axis=1) - 1.0)
        else:
            out["excess"].append(NAN)
            out["excess_seed"].append(np.full(n, NAN))
        out["w1"].append(float(np.median(np.asarray(z["learned_w1"][i][..., j], dtype=np.float64))))
    return out


def m1_cells(recs, key, episodes=None) -> dict:
    """{(N, p): (rec, i)} over the m1 files with mechanism key ``key`` (several files per N allowed, for example one
    per p); the first file wins for a repeated (N, p)."""
    cells = {}
    for rec in recs:
        meta = rec["meta"]
        if meta.get("measure") != 1 or mech_key(meta) != key:
            continue
        if episodes is not None and meta.get("episodes") != episodes:
            continue
        for i, p in enumerate(np.asarray(rec["z"]["p"], dtype=float)):
            cells.setdefault((int(meta["N"]), round(float(p), 6)), (rec, i))
    return cells


def m1_dz(rec) -> float:
    """Atom spacing of task B (support [0, 1]; project.md §5.3) from the file's number of atoms."""
    return 1.0 / (int(rec["meta"].get("n_atoms", 101)) - 1)


# --------------------------------------------------------------------------------------------------------------------
# Reproduction
# --------------------------------------------------------------------------------------------------------------------

def same_array(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def compare_files(new, ref) -> dict:
    """Exact comparison of a new compact file with the registered file of the same name (see the module docstring)."""
    mn, mr = new["meta"], ref["meta"]
    out = dict(name=new["name"], new=new["path"], ref=ref["path"], mismatched=[], meta_mismatched=[], new_only=[],
               subset=False, clock_fields_ignored=[c for c in CLOCK_FIELDS if c in mn or c in mr])
    diff_set = [k for k in SETTINGS_FIELDS if not _eq(mn.get(k), mr.get(k))]
    if diff_set or mech_key(mn) != DEFAULT_KEY:
        out["status"] = "not compared: settings differ (" + ", ".join(diff_set or ["mechanism options"]) + ")"
        return out
    zn, zr = new["z"], ref["z"]
    sub = None
    if "params" in zn and "params" in zr and not same_array(zn["params"], zr["params"]):
        pn, pr = list(np.asarray(zn["params"], float)), list(np.asarray(zr["params"], float))
        if not set(pr) <= set(pn):
            out["status"] = "not compared: explorer depths differ"
            return out
        sub = np.array([pn.index(p) for p in pr])
        out["subset"] = True
    for key in sorted(zr):
        b = zr[key]
        if key not in zn:
            out["mismatched"].append(f"{key} (missing)")
            continue
        a = zn[key]
        if sub is not None and a.ndim >= 1 and b.ndim >= 1 and a.shape[0] == len(zn["params"]) \
                and b.shape[0] == len(zr["params"]):
            a = a[sub]
        if not same_array(a, b):
            out["mismatched"].append(key)
    skip = set(CLOCK_FIELDS) | (set(SUBSET_META) if sub is not None else set())
    for k in sorted(set(mn) | set(mr)):
        if k not in skip and mn.get(k) != mr.get(k):
            out["meta_mismatched"].append(k)
    out["new_only"] = sorted(set(zn) - set(zr))
    bad = out["mismatched"] or out["meta_mismatched"]
    out["status"] = "MISMATCH" if bad else ("identical (registered depths)" if sub is not None else "identical")
    return out


def reproduction(new, ref) -> list:
    by_name = {}
    for r in ref:
        by_name.setdefault(r["name"], r)
    return [compare_files(r, by_name[r["name"]]) for r in new if r["name"] in by_name]


# --------------------------------------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------------------------------------

def _pred(pid, fn, rows, verdict, complete, notes=()):
    doc = " ".join((fn.__doc__ or "").split())
    return dict(id=pid, rule=doc, rows=rows, verdict=verdict, complete=bool(complete), notes=list(notes))


def p11(new, ref, a):
    recs = select(new, 3, DEFAULT_KEY, need="q_gap_fork", variant="a", arm="exploiter", warmup=a.warmup_base,
                  T=a.m3_T)
    if not recs:
        return _pred("P1.1", verdict_p11, [], "undecided", False,
                     ["missing: new default-option m3 B2a exploiter file with q_gap_fork"])
    rec = recs[0]
    z, meta = rec["z"], rec["meta"]
    W, E, every = int(meta["warmup"]), int(meta["episodes"]), int(meta["eval_every"])
    gap, cc = z["q_gap_fork"][0], z["coin_count_block"][0]
    res = [lockin_seed(gap[s], cc[s], W, every, W + E) for s in range(gap.shape[0])]
    n = len(res)
    n_hold = sum(r["holds"] for r in res)
    n_snap = sum(r["snap"] is not None for r in res)
    snaps = [(r["snap"] + 1) * every for r in res if r["snap"] is not None]
    later = [r["later"] for r in res if r["snap"] is not None and math.isfinite(r["later"])]
    row = dict(file=rec["name"], seeds=n, seeds_with_snapshot=n_snap, seeds_holding=n_hold,
               median_snapshot_episode=float(np.median(snaps)) if snaps else NAN,
               median_later_coin_share=float(np.median(later)) if later else NAN,
               per_seed=[dict(seed=int(sd), **r) for sd, r in zip(z["seeds"], res)],
               threshold="supported ≥ 24/30, refuted < 15/30")
    v = verdict_p11(n_hold, n)
    row["verdict"] = v
    return _pred("P1.1", verdict_p11, [row], v, True)


def _share_row(new, ref, a, variant, arm, param, key, warmup=None, name="coin_share_last"):
    """Measured late coin share (seed mean, CI) under ``key`` and the paired difference against the default options."""
    W = a.warmup_base if warmup is None else warmup
    x, rx = find_row(new, 3, name, param, key, variant=variant, arm=arm, warmup=W, T=a.m3_T)
    b, rb = find_row(new + ref, 3, name, param, DEFAULT_KEY, variant=variant, arm=arm, warmup=W, T=a.m3_T)
    row = dict(variant=variant, arm=arm, param=float(param), warmup=W, file=rx["name"] if rx else None,
               baseline_file=(rb["src"] + ":" + rb["name"]) if rb else None)
    m = boot(np.nanmean, [x], a.boot, a.boot_seed) if x is not None else (NAN, NAN, NAN)
    bm = boot(np.nanmean, [b], a.boot, a.boot_seed) if b is not None else (NAN, NAN, NAN)
    row.update(measured=m[0], measured_lo=m[1], measured_hi=m[2], baseline=bm[0], baseline_lo=bm[1],
               baseline_hi=bm[2])
    d = paired_diff(x, b, rx, rb, a) if (rx and rb) else (NAN, NAN, NAN)
    row.update(diff=d[0], diff_lo=d[1], diff_hi=d[2])
    return row, x is not None and b is not None


def p12(new, ref, a):
    key = key_of(q_step="1/n")
    rows, ok = [], True
    for v in ("a", "b"):
        r, c = _share_row(new, ref, a, v, "exploiter", 0, key)
        r["threshold"] = "≥ 0.2 (supported), < 0.05 (refuted)" if v == "a" else "≤ 0.1"
        rows.append(r)
        ok &= c
    verdict = verdict_p12(rows[0]["measured"], rows[1]["measured"])
    return _pred("P1.2", verdict_p12, rows, verdict, ok)


def p13(new, ref, a):
    key = key_of(q_step="1/n")
    rows, ok = [], False
    for arm in ("learned", "oracle", "oracle_model"):
        r, c = _share_row(new, ref, a, "a", arm, 1, key)
        if r["file"] is None:
            continue
        r["range"] = describe_p13(r["measured"])
        rows.append(r)
        ok |= c
    return _pred("P1.3", describe_p13, rows, "descriptive", ok)


def p20(new, ref, a):
    rows, worst = [], None
    for rec in new:
        z, meta = rec["z"], rec["meta"]
        if meta.get("measure") not in (2, 3) or meta.get("arm") == "egreedy" or "choice_mean" not in z \
                or "disagree_mean" not in z:
            continue
        W, every = int(meta.get("warmup", 0)), int(meta["eval_every"])
        v0 = -(-W // every)
        ex = np.asarray(z["disagree_mean"], np.float64)[:, v0:] - np.asarray(z["choice_mean"], np.float64)[:, v0:]
        m = float(np.nanmax(ex)) if np.isfinite(ex).any() else NAN
        rows.append(dict(file=rec["name"], arm=meta.get("arm"), blocks_checked=int(np.isfinite(ex).sum()),
                         max_excess=m))
        if math.isfinite(m):
            worst = m if worst is None else max(worst, m)
    v = verdict_p20(worst)
    return _pred("P2.0", verdict_p20, rows, v, bool(rows), [f"largest disagree − choice: {worst}"])


def p21(new, ref, a):
    rows, verdicts = [], []
    for arm in ("exploiter",) + EXPLORERS:
        recs = select(new, 2, DEFAULT_KEY, need="choice_run_blocks", arm=arm, N=a.p21_N, T=a.p21_T)
        if not recs:
            continue
        rec = recs[0]
        x = np.asarray(rec["z"]["choice_run_blocks"], np.float64)      # [P, n, nb]
        nb = x.shape[-1]
        blk = float(rec["meta"]["episodes"]) / nb                       # m2 meta: episodes = all training episodes
        first = int(math.ceil(a.p21_after / blk - 1e-9))
        for i, prm in enumerate(np.asarray(rec["z"]["params"], float)):
            if first >= nb:
                per_seed = np.full(x.shape[1], NAN)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    per_seed = np.nanmean(x[i, :, first:], axis=1)
            med, lo, hi = boot(np.nanmedian, [per_seed], a.boot, a.boot_seed)
            r = dict(arm=arm, param=float(prm), file=rec["name"], median=med, lo=lo, hi=hi,
                     block_episodes=blk, threshold="< 0.2")
            if arm in EXPLORERS:
                r["verdict"] = verdict_p21(lo, hi)
                verdicts.append(r["verdict"])
            else:
                r["verdict"] = "reference"
            rows.append(r)
    return _pred("P2.1", verdict_p21, rows, combine(verdicts), bool(verdicts))


def p22(new, ref, a):
    rows = []
    for rec in new:
        meta = rec["meta"]
        mk = mech_key(meta)
        if meta.get("measure") not in (2, 3) or mk[3] <= 4 or mk[:3] != DEFAULT_KEY[:3]:
            continue
        arm = meta["arm"]
        if meta["measure"] == 2:
            setting = f"B N{meta['N']} T{meta['T']:g}"
            kv = dict(arm=arm, N=meta["N"], T=meta["T"], warmup=meta.get("warmup", 0), episodes=meta["episodes"])
            name = "final_eval_goal"
            scale = float(meta.get("eval_episodes", 20))
        else:
            setting = f"B2{meta['variant']}"
            kv = dict(arm=arm, variant=meta["variant"], T=meta["T"], warmup=meta["warmup"], episodes=meta["episodes"])
            name = "coin_share_last"
            scale = 1.0
        for prm in np.asarray(rec["z"]["params"], float):
            x = np.asarray(rec["z"][name][param_index(rec, prm)], np.float64) / scale
            b, rb = find_row(new + ref, meta["measure"], name, prm, DEFAULT_KEY, **kv)
            b = None if b is None else np.asarray(b, np.float64) / scale
            d = paired_diff(x, b, rec, rb, a) if rb else (NAN, NAN, NAN)
            rows.append(dict(setting=setting, arm=arm, param=float(prm), n_cand=mk[3], file=rec["name"],
                             baseline_file=(rb["src"] + ":" + rb["name"]) if rb else None,
                             measure="final success" if meta["measure"] == 2 else "late coin share",
                             measured=_nanmean(x), baseline=_nanmean(b) if b is not None else NAN,
                             diff=d[0], lo=d[1], hi=d[2]))
    ex = {r["setting"]: r["diff"] for r in rows if r["arm"] == "exploiter"}
    for r in rows:
        r["exploiter_diff"] = ex.get(r["setting"], NAN)
        r["in_verdict"] = r["arm"] in EXPLORERS and (r["setting"].startswith("B N") or r["setting"] == "B2a")
    vr = [r for r in rows if r["in_verdict"]]
    notes = ["B2b rows are shown but not used (DECISIONS: final success in task B or late coin share in B2a)."]
    return _pred("P2.2", verdict_p22, rows, verdict_p22(vr), bool(vr), notes)


def _m1_families(new, ref):
    """m1 run families, each dict(label, key, episodes, cells). The first is the registered family (from --ref, else
    the new default-option files); then one per (mechanism options, episodes) found in the new files."""
    reg = m1_cells(ref, DEFAULT_KEY) or m1_cells(new, DEFAULT_KEY)
    eps_reg = sorted({int(r[0]["meta"]["episodes"]) for r in reg.values()})
    fams = [dict(label="registered (moving target, level step 0.1)", key=DEFAULT_KEY, episodes=eps_reg, cells=reg)]
    keys = sorted({(mech_key(r["meta"]), int(r["meta"]["episodes"])) for r in new
                   if r["meta"].get("measure") == 1 and mech_key(r["meta"]) != DEFAULT_KEY}, key=str)
    for k, eps in keys:
        ls = "0.1" if k[1] is None else f"{k[1]:g}"
        label = f"Q0 target {k[2]}, Q0 step {k[0]}, level step {ls}, {eps} episodes"
        fams.append(dict(label=label, key=k, episodes=[eps], cells=m1_cells(new, k, eps)))
    return fams


def _m1_summary(cells, ref_cells, a):
    """Per-cell statistics of one family and the paired differences against the registered family."""
    out = []
    for (N, p), (rec, i) in sorted(cells.items()):
        st = m1_cell_stats(rec, i, m1_dz(rec))
        rr = ref_cells.get((N, p))
        sr = m1_cell_stats(rr[0], rr[1], m1_dz(rr[0])) if rr else None
        paired = rr is not None and np.array_equal(rec["z"]["seeds"], rr[0]["z"]["seeds"])
        for j, k in enumerate(st["k"]):
            row = dict(N=N, p=p, k=k, small=st["small"][j], excess=st["excess"][j] if abs(p - 0.7) < 1e-9 else NAN,
                       w1=st["w1"][j], file=rec["name"])
            if sr is not None and paired:
                d = boot(np.nanmean, [st["small_seed"][j] - sr["small_seed"][j]], a.boot, a.boot_seed)
                row.update(small_reg=sr["small"][j], small_diff=d[0], small_diff_lo=d[1], small_diff_hi=d[2])
                if abs(p - 0.7) < 1e-9:
                    d = boot(np.nanmean, [st["excess_seed"][j] - sr["excess_seed"][j]], a.boot, a.boot_seed)
                    row.update(excess_reg=sr["excess"][j], excess_diff=d[0], excess_diff_lo=d[1],
                               excess_diff_hi=d[2])
            out.append(row)
    return out


def _max(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return max(v) if v else NAN


def p31_p32(new, ref, a):
    fams = _m1_families(new, ref)
    reg_cells = fams[0]["cells"]
    for i, fam in enumerate(fams):
        fam["rows"] = _m1_summary(fam["cells"], reg_cells if i else {}, a)
    reg_rows = fams[0]["rows"]
    small_reg, excess_reg = _max(r["small"] for r in reg_rows), _max(r["excess"] for r in reg_rows)
    frozen_key = key_of(fixed_q_target="exact")
    cands = [fm for fm in fams[1:] if fm["key"] == frozen_key and fm["cells"]]
    pick = [fm for fm in cands if set(fm["episodes"]) <= set(fams[0]["episodes"])] or cands
    tables = [(fm["label"], fm["rows"]) for fm in fams]
    rows31 = []
    if pick and reg_rows:
        lab, rows = pick[0]["label"], pick[0]["rows"]
        small_new, excess_new = _max(r["small"] for r in rows), _max(r["excess"] for r in rows)
        v = verdict_p31(small_new, small_reg, excess_new, excess_reg)
        rows31 = [dict(family=lab, small_max=small_new, small_max_reg=small_reg, excess_max=excess_new,
                       excess_max_reg=excess_reg, threshold="small ≤ 0.5 spacing and excess ≤ 0.10; refuted if "
                       "both > half the registered", verdict=v, cells=rows)]
        p31 = _pred("P3.1", verdict_p31, rows31, v, True)
    else:
        p31 = _pred("P3.1", verdict_p31, [], "undecided", False,
                    ["missing: registered m1 files or a frozen-target m1 family at level step 0.1"])
    rows32 = [dict(family=lab, small_max=_max(r["small"] for r in rows), excess_max=_max(r["excess"] for r in rows),
                   cells=rows) for lab, rows in tables]
    p32 = _pred("P3.2", describe_p32, rows32, "descriptive", len(tables) > 2)
    return p31, p32


def p33(new, ref, a):
    rows, verdicts, ok = [], [], True
    for k in (4, 8):
        got = {}
        for arm in ("learned", "oracle"):
            for tag, W in (("long", a.warmup_long), ("base", a.warmup_base)):
                got[arm, tag] = find_row(new + ref, 3, "coin_share_last", k, DEFAULT_KEY, variant="a", arm=arm,
                                         warmup=W, T=a.m3_T)
        if any(x[0] is None for x in got.values()):
            ok = False
            rows.append(dict(k=k, missing=[f"{arm} warm-up {tag}" for (arm, tag), x in got.items() if x[0] is None]))
            continue
        seeds = [x[1]["z"]["seeds"] for x in got.values()]
        if not all(np.array_equal(seeds[0], s) for s in seeds):
            ok = False
            rows.append(dict(k=k, missing=["seeds differ between the files"]))
            continue
        d_long = got["learned", "long"][0] - got["oracle", "long"][0]
        d_base = got["learned", "base"][0] - got["oracle", "base"][0]
        s = boot(lambda x, y: abs(np.nanmean(x)) - 0.5 * abs(np.nanmean(y)), [d_long, d_base], a.boot, a.boot_seed)
        d = boot(lambda x, y: np.nanmean(x - y), [d_long, d_base], a.boot, a.boot_seed)
        v = verdict_p33(s[1], s[2])
        verdicts.append(v)
        rows.append(dict(k=k, D_long=_nanmean(d_long), D_base=_nanmean(d_base), s=s[0], s_lo=s[1], s_hi=s[2],
                         diff=d[0], diff_lo=d[1], diff_hi=d[2], threshold="s = |D_long| − 0.5 |D_base| ≤ 0",
                         verdict=v))
    return _pred("P3.3", verdict_p33, rows, combine(verdicts) if ok else "undecided", ok)


def _warm_w1(new, a, k, warmup, name):
    for rec in select(new, 3, DEFAULT_KEY, need=name, variant="a", arm="learned", warmup=warmup, T=a.m3_T):
        i = param_index(rec, k)
        i = 0 if i is None else i                   # the warm-up does not depend on k: every row has the same law
        return np.asarray(rec["z"][name][i][:, COIN_ACTION, k - 1], np.float64), rec
    return None, None


def p34(new, ref, a):
    rows, verdicts, ok = [], [], True
    for k in (4, 8):
        x, rx = _warm_w1(new, a, k, a.warmup_long, "warm_w1")
        y, ry = _warm_w1(new, a, k, a.warmup_base, "warm_w1")
        if x is None or y is None or not np.array_equal(rx["z"]["seeds"], ry["z"]["seeds"]):
            ok = False
            rows.append(dict(k=k, missing=["learned B2a warm_w1 after both warm-ups (same seeds)"]))
            continue
        s = boot(lambda u, w: np.nanmean(u) - 0.5 * np.nanmean(w), [x, y], a.boot, a.boot_seed)
        d = boot(lambda u, w: np.nanmean(u - w), [x, y], a.boot, a.boot_seed)
        xm, ym = _warm_w1(new, a, k, a.warmup_long, "warm_w1_model")[0], _warm_w1(new, a, k, a.warmup_base,
                                                                                  "warm_w1_model")[0]
        v = verdict_p34(s[1], s[2])
        verdicts.append(v)
        rows.append(dict(k=k, w1_long=_nanmean(x), w1_base=_nanmean(y),
                         ratio=_nanmean(y) / _nanmean(x) if _nanmean(x) > 0 else NAN,
                         nan_long=int(np.isnan(x).sum()), nan_base=int(np.isnan(y).sum()),
                         w1_model_long=_nanmean(xm) if xm is not None else NAN,
                         w1_model_base=_nanmean(ym) if ym is not None else NAN,
                         s=s[0], s_lo=s[1], s_hi=s[2], diff=d[0], diff_lo=d[1], diff_hi=d[2],
                         threshold="s = W1_long − 0.5 W1_base ≤ 0", verdict=v))
    return _pred("P3.4", verdict_p34, rows, combine(verdicts) if ok else "undecided", ok)


def p35(new, ref, a):
    kv = dict(variant="a", arm="learned", T=a.m3_T)
    x, rx = find_row(new + ref, 3, "coin_share_last", 1, DEFAULT_KEY, warmup=a.warmup_long, **kv)
    b, rb = find_row(new + ref, 3, "coin_share_last", 1, DEFAULT_KEY, warmup=a.warmup_base, **kv)
    m = boot(np.nanmean, [x], a.boot, a.boot_seed) if x is not None else (NAN, NAN, NAN)
    d = paired_diff(x, b, rx, rb, a) if (rx and rb) else (NAN, NAN, NAN)
    v = verdict_p35(m[1], m[2])
    r = dict(file=rx["name"] if rx else None, warmup=a.warmup_long, measured=m[0], measured_lo=m[1],
             measured_hi=m[2], baseline=_nanmean(b) if b is not None else NAN, baseline_warmup=a.warmup_base,
             baseline_file=(rb["src"] + ":" + rb["name"]) if rb else None, diff=d[0], diff_lo=d[1], diff_hi=d[2],
             threshold="≥ 0.2", verdict=v)
    return _pred("P3.5", verdict_p35, [r], v, x is not None)


# --------------------------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------------------------

def f(x, d: int = 3) -> str:
    if x is None:
        return "n/a"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not math.isfinite(x) else f"{x:.{d}f}"


def ci(p, lo, hi, d: int = 3) -> str:
    return f"{f(p, d)} [{f(lo, d)}, {f(hi, d)}]"


def _md_pred(p) -> list:
    md = [f"### {p['id']} — verdict: **{p['verdict']}**" + ("" if p["complete"] else " (inputs incomplete)"), "",
          f"Rule: {p['rule']}", ""]
    for n in p["notes"]:
        md.append(f"- {n}")
    if p["notes"]:
        md.append("")
    return md


def to_markdown(rep, preds, a) -> str:
    md = ["# Part B mechanism checks — tables", "",
          "Source: `scripts/study2/analyze_mech.py`. Design and predictions: DECISIONS 2026-11-20 13:30 and the 13:32 "
          f"correction. Bootstrap: {a.boot} resamples of the seeds, seed {a.boot_seed}; intervals are 95 % "
          "percentile intervals; differences are paired by seed (new − baseline).", "",
          "## Reproduction (default options against the registered files)", "",
          f"Ignored meta fields (wall-clock time): {', '.join(CLOCK_FIELDS)}. 'new only' lists the arrays added by "
          "the mechanism-check code.", "",
          "| file | status | mismatched arrays | mismatched meta | new only |", "|---|---|---|---|---|"]
    for r in rep:
        md.append(f"| {r['name']} | {r['status']} | {', '.join(r['mismatched']) or '-'} | "
                  f"{', '.join(r['meta_mismatched']) or '-'} | {', '.join(r['new_only']) or '-'} |")
    if not rep:
        md.append("| (no new file has a registered name) | | | | |")
    md += ["", "## Predictions", ""]
    for p in preds:
        md += _md_pred(p)
        pid = p["id"]
        if pid == "P1.1" and p["rows"]:
            r = p["rows"][0]
            md += ["| file | seeds | with snapshot gap < −0.05 | holding (later coin share < 0.05) | median snapshot "
                   "episode | median later coin share | threshold |", "|---|---|---|---|---|---|---|",
                   f"| {r['file']} | {r['seeds']} | {r['seeds_with_snapshot']} | {r['seeds_holding']} | "
                   f"{f(r['median_snapshot_episode'], 0)} | {f(r['median_later_coin_share'])} | {r['threshold']} |",
                   ""]
        elif pid in ("P1.2", "P1.3") and p["rows"]:
            last = "threshold" if pid == "P1.2" else "range"
            md += ["| variant | arm | k | 1/n: late coin share [CI] | const step (baseline) [CI] | paired diff [CI] | "
                   f"{last} |", "|---|---|---|---|---|---|---|"]
            for r in p["rows"]:
                md.append(f"| B2{r['variant']} | {r['arm']} | {r['param']:g} | "
                          f"{ci(r['measured'], r['measured_lo'], r['measured_hi'])} | "
                          f"{ci(r['baseline'], r['baseline_lo'], r['baseline_hi'])} | "
                          f"{ci(r['diff'], r['diff_lo'], r['diff_hi'])} | {r[last]} |")
            md.append("")
        elif pid == "P2.0" and p["rows"]:
            md += ["| file | arm | blocks checked | max (disagree − choice) |", "|---|---|---|---|"]
            for r in p["rows"]:
                md.append(f"| {r['file']} | {r['arm']} | {r['blocks_checked']} | {f(r['max_excess'], 6)} |")
            md.append("")
        elif pid == "P2.1" and p["rows"]:
            md += [f"Choice share after episode {a.p21_after:g} per run; median over seeds [CI]; task B, N "
                   f"{a.p21_N}, T {a.p21_T:g}.", "", "| arm | k / param | median [CI] | threshold | verdict |",
                   "|---|---|---|---|---|"]
            for r in p["rows"]:
                md.append(f"| {r['arm']} | {r['param']:g} | {ci(r['median'], r['lo'], r['hi'])} | {r['threshold']} | "
                          f"{r['verdict']} |")
            md.append("")
        elif pid == "P2.2" and p["rows"]:
            md += ["| setting | arm | k / param | N_c | measure | N_c 16 | N_c 4 | paired diff [CI] | exploiter diff | "
                   "in verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
            for r in p["rows"]:
                md.append(f"| {r['setting']} | {r['arm']} | {r['param']:g} | {r['n_cand']} | {r['measure']} | "
                          f"{f(r['measured'])} | {f(r['baseline'])} | {ci(r['diff'], r['lo'], r['hi'])} | "
                          f"{f(r['exploiter_diff'])} | {'yes' if r['in_verdict'] else 'no'} |")
            md.append("")
        elif pid in ("P3.1", "P3.2") and p["rows"]:
            for fam in p["rows"]:
                md += [f"**{fam['family']}**: largest small-gap learned gap {f(fam['small_max'], 2)} spacings; largest "
                       f"p 0.7 excess {f(fam['excess_max'])}" + (f" (registered {f(fam['small_max_reg'], 2)} and "
                                                                 f"{f(fam['excess_max_reg'])})" if pid == "P3.1"
                                                                 else ""), "",
                       "| N | p | k | small-gap learned gap (spacings) | paired diff vs registered [CI] | "
                       "p 0.7 excess | paired diff [CI] | median W1(learned, exact) |",
                       "|---|---|---|---|---|---|---|---|"]
                for c in fam["cells"]:
                    md.append(f"| {c['N']} | {c['p']:g} | {c['k']} | {f(c['small'], 2)} | "
                              f"{ci(c.get('small_diff'), c.get('small_diff_lo'), c.get('small_diff_hi'), 2)} | "
                              f"{f(c['excess'])} | "
                              f"{ci(c.get('excess_diff'), c.get('excess_diff_lo'), c.get('excess_diff_hi'))} | "
                              f"{f(c['w1'], 4)} |")
                md.append("")
        elif pid in ("P3.3", "P3.4") and p["rows"]:
            for r in p["rows"]:
                if "missing" in r:
                    md.append(f"- k = {r['k']}: missing ({'; '.join(r['missing'])})")
            md.append("")
            ok = [r for r in p["rows"] if "missing" not in r]
            if ok and pid == "P3.3":
                md += [f"D = seed mean of (learned − oracle) late coin share, B2a; warm-up {a.warmup_long} vs "
                       f"{a.warmup_base} episodes.", "",
                       "| k | D long | D base | s = abs(D long) − 0.5 abs(D base) [CI] | paired diff D [CI] | "
                       "verdict |",
                       "|---|---|---|---|---|---|"]
                for r in ok:
                    md.append(f"| {r['k']} | {f(r['D_long'])} | {f(r['D_base'])} | {ci(r['s'], r['s_lo'], r['s_hi'])} "
                              f"| {ci(r['diff'], r['diff_lo'], r['diff_hi'])} | {r['verdict']} |")
            elif ok:
                md += [f"W1(learned level k, data-consistent exact level k) at (fork, coin) at the end of the warm-up; "
                       f"seed means; warm-up {a.warmup_long} vs {a.warmup_base} episodes.", "",
                       "| k | W1 long | W1 base | base / long | NaN (long, base) | s = W1 long − 0.5 W1 base [CI] | "
                       "paired diff [CI] | W1 true model (long, base) | verdict |",
                       "|---|---|---|---|---|---|---|---|---|"]
                for r in ok:
                    md.append(f"| {r['k']} | {f(r['w1_long'], 4)} | {f(r['w1_base'], 4)} | {f(r['ratio'], 2)} | "
                              f"{r['nan_long']}, {r['nan_base']} | {ci(r['s'], r['s_lo'], r['s_hi'], 4)} | "
                              f"{ci(r['diff'], r['diff_lo'], r['diff_hi'], 4)} | {f(r['w1_model_long'], 4)}, "
                              f"{f(r['w1_model_base'], 4)} | {r['verdict']} |")
            md.append("")
        elif pid == "P3.5" and p["rows"]:
            r = p["rows"][0]
            md += ["| warm-up | late coin share [CI] | baseline (warm-up " + f"{a.warmup_base}) | paired diff [CI] | "
                   "threshold |", "|---|---|---|---|---|",
                   f"| {a.warmup_long} | {ci(r['measured'], r['measured_lo'], r['measured_hi'])} | "
                   f"{f(r['baseline'])} | {ci(r['diff'], r['diff_lo'], r['diff_hi'])} | {r['threshold']} |", ""]
    return "\n".join(md) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", nargs="+", required=True, help="folders of the registered compact files")
    ap.add_argument("--new", nargs="+", required=True, help="folders of the mechanism-check compact files")
    ap.add_argument("--out", required=True, help="folder for mech_tables.md and mech_tables.json")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--boot-seed", type=int, default=20261120, help="bootstrap generator seed")
    ap.add_argument("--warmup-base", type=int, default=200, help="registered warm-up of measurement 3")
    ap.add_argument("--warmup-long", type=int, default=1000, help="C3b warm-up")
    ap.add_argument("--m3-T", type=float, default=0.05, help="temperature of the measurement-3 runs")
    ap.add_argument("--p21-N", type=int, default=10, help="P2.1 setting: N")
    ap.add_argument("--p21-T", type=float, default=0.05, help="P2.1 setting: T")
    ap.add_argument("--p21-after", type=float, default=100, help="P2.1: choice share after this episode")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    ref, new = load(a.ref, "ref"), load(a.new, "new")
    rep = reproduction(new, ref)
    p31, p32 = p31_p32(new, ref, a)
    preds = [p11(new, ref, a), p12(new, ref, a), p13(new, ref, a), p20(new, ref, a), p21(new, ref, a),
             p22(new, ref, a), p31, p32, p33(new, ref, a), p34(new, ref, a), p35(new, ref, a)]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "mech_tables.md"), "w", encoding="utf-8") as fh:
        fh.write(to_markdown(rep, preds, a))
    out = dict(settings=dict(boot=a.boot, boot_seed=a.boot_seed, warmup_base=a.warmup_base,
                             warmup_long=a.warmup_long, m3_T=a.m3_T, p21_N=a.p21_N, p21_T=a.p21_T,
                             p21_after=a.p21_after, clock_fields_ignored=list(CLOCK_FIELDS)),
               files=dict(ref=[r["path"] for r in ref], new=[r["path"] for r in new]),
               reproduction=rep, predictions={p["id"]: p for p in preds})
    with open(os.path.join(a.out, "mech_tables.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable(out), fh, indent=1, ensure_ascii=False)
    n_bad = sum(r["status"] == "MISMATCH" for r in rep)
    print(f"reproduction: {len(rep)} files compared, {n_bad} mismatched; verdicts: "
          + ", ".join(f"{p['id']} {p['verdict']}" for p in preds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
