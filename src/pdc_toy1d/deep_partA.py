"""Part A deep check (owner amendment H3; DECISIONS 2026-11-20 19:19; brief p1d-deepA). Run on Babel only.

One or more of these flags per call (each writes compact JSON and Markdown to ``--out`` and large arrays to ``--raw``):

``--decompose`` (item D)
    Per variant x learner (kappa 1: the 9 learners; kappa 0.01: QR, PDC MSE+QR L4, L8): read the stored final tables,
    compute the fixed point (FP, :mod:`pdc_toy1d.fixedpoint`), and per head x state: e_rep = W1(best law the
    representation can hold, GT) (nearest-atom and Cramer projection for categorical heads, the W1-optimal M-quantile
    law for quantile heads, the point mass at V for value heads); e_fp = W1(FP, GT); e_sgd = W1(learned, FP) per seed;
    e_tot = W1(learned, GT) per seed (recomputed). PDC levels also against their own level-k target: for the learned
    heads the registered definitions (``run_partA.measure``: true V, and learned base value), for the FP the level-k
    law built from the FP base value (e_fp_own, e_rep_own). Seed statistics: mean and 95 % percentile bootstrap
    interval over the seeds (``run_partA.bootstrap_mean_ci``: 2,000 resamples, seed 12345), per state and for the
    state mean. All distances use the registered code (``run_partA.LawRef``, ``measure``).
``--verify-w1`` (item V1)
    An independent W1 (:func:`w1_indep`: merge the two supports, integrate |F - G|; with its own head-to-law rules,
    :func:`head_points`) recomputes every stored final-checkpoint W1 to the full GT (variant x learner x head x state x
    seed, ``per_seed`` metric "w1") from the stored tables. This code path imports neither ``pdc_wdist`` nor the
    ``run_partA`` measurement functions.
``--per-state`` (item V4)
    Exact per-state tables (seed mean and interval, from the stored ``per_seed`` arrays) of A1 (each level's W1 to its
    own target, true V and learned base value), A2 (each level's W1 to the full GT, with the registered C formula
    gamma^(10 - s) for s <= 10 - k and 0 beyond) and A4 (MSE W1 minus the GT's mean absolute deviation around V).
``--sensitivity`` (item S)
    FPs only, variants C, S, G, T: C51 and PDC HL+C51 L8 with m in {51, 101, 201}; QR with M in {32, 200} x kappa in
    {1, 0.1, 0.01}; HL-Gauss sigma/bin in {0.5, 0.75, 1.0}. e_rep and e_fp (state means; per state for C).
``--compare A.npz B.npz`` (item V3)
    Bit-for-bit comparison of two report arrays (every key; the verdict uses the ``table_*`` keys).
``--seed-profile REPORT.npz`` (item M)
    Per seed of a stored report (the learner from ``--runs``): the selection metric (``run_partA.selection_metric``)
    and, per head, its state-mean component and worst state.

Stored inputs (``--tables`` and ``--meta`` are format patterns with {V} variant, {L} learner, {K} kappa suffix: "" for
kappa 1, "_k001" for 0.01): the report phase of ``run_partA`` writes the per-seed arrays (``table_<head>`` float32
(n_ck, R, N, dim), ``per_seed``, ``metrics``, ``seeds``, ``checkpoints``) to ``<raw>/report_tabular_<V>_<L>.npz`` and the
seed aggregates with the same file name to ``<out>``; ``--tables`` must point at the per-seed files. Example (registered
runs, p1d-a-tab200)::

    python -m pdc_toy1d.deep_partA --decompose --verify-w1 --per-state --gt-dir $S2/p1d/gt200 \\
        --tables "$S2/p1d/raw/tab200_{V}{K}/report_tabular_{V}_{L}.npz" \\
        --meta "$TAB/{V}/partA{K}/report_tabular_{V}_{L}.json" --out OUT --raw RAW --tag main --workers 8
    python -m pdc_toy1d.deep_partA --sensitivity --gt-dir $S2/p1d/gt200 --out OUT --raw RAW --workers 4
    python -m pdc_toy1d.deep_partA --decompose --variants C --runs c51,pdc_hlc51_L8,qr@0.01 --gt-dir $S2/p1d/gt200 \\
        --tables "$S2/p1d/raw/deepA_N/{V}{K}/report_tabular_{V}_{L}.npz" --out OUT --raw RAW --tag N
    python -m pdc_toy1d.deep_partA --compare STORED.npz RERUN.npz --out OUT --tag v3_C_c51
    python -m pdc_toy1d.deep_partA --seed-profile RAW/report_mlp_C_pdc_mseqr_L4.npz --runs pdc_mseqr_L4@0.01 \\
        --out OUT --tag m_r5
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from .chain import make_variant
from .heads import KAPPA, LEARNERS, N_QUANT, SUPPORTS, LearnerSpec

VARIANTS_ALL = ("D", "C", "S", "G", "T")
RUNS_DEFAULT = ("mse,hlgauss,c51,pc51,qr,pdc_hlc51_L4,pdc_hlc51_L8,pdc_mseqr_L4,pdc_mseqr_L8,"
                "qr@0.01,pdc_mseqr_L4@0.01,pdc_mseqr_L8@0.01")
PRIMARY_FLOOR = {"value": "point", "cat": "nearest", "hl": "nearest", "quant": "quantile"}
V1_TOL = 1e-3
V1_LIST_MAX = 500
OUT_BUDGET_BYTES = 1_500_000
SENS_M = (51, 101, 201)
SENS_QUANT = (32, 200)
SENS_KAPPA = (1.0, 0.1, 0.01)
SENS_SIGMA = (0.5, 0.75, 1.0)
SENS_VARIANTS = ("C", "S", "G", "T")


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def ksuffix(kappa: float) -> str:
    """'' for kappa 1, otherwise '_k' + the digits of kappa without the point (0.01 -> '_k001', 0.1 -> '_k01')."""
    return "" if float(kappa) == 1.0 else "_k" + f"{float(kappa):g}".replace(".", "")


def run_key(variant: str, learner: str, kappa: float) -> str:
    return f"{variant}/{learner}/k{float(kappa):g}"


def parse_runs(text: str) -> List[Tuple[str, float]]:
    """'qr,qr@0.01' -> [('qr', 1.0), ('qr', 0.01)]."""
    out = []
    for item in (x.strip() for x in text.split(",")):
        if not item:
            continue
        name, _, k = item.partition("@")
        if name not in LEARNERS:
            raise ValueError(f"unknown learner {name!r}")
        out.append((name, float(k) if k else KAPPA))
    return out


def _fmt_path(pattern: Optional[str], variant: str, learner: str, kappa: float) -> Optional[str]:
    if not pattern:
        return None
    return os.path.expandvars(pattern.format(V=variant, L=learner, K=ksuffix(kappa)))


def _r(x):
    """Nested lists rounded to 6 significant digits; NaN and inf become None."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 0:
        v = float(a)
        return float(f"{v:.6g}") if np.isfinite(v) else None
    return [_r(y) for y in a]


def _f(x, nd: int = 4) -> str:
    if x is None:
        return "—"
    x = float(x)
    if not np.isfinite(x):
        return "—"
    if x != 0.0 and abs(x) < 10 ** (-nd):
        return f"{x:.1e}"
    return f"{x:.{nd}f}"


def _ci(stats, nd: int = 4) -> str:
    """'mean [lo, hi]' from a (3,) list."""
    if stats is None:
        return "—"
    return f"{_f(stats[0], nd)} [{_f(stats[1], nd)}, {_f(stats[2], nd)}]"


def _need_per_seed(d, path: str) -> None:
    """Fail clearly when ``--tables`` points at a seed-aggregate report (run_partA ``--out``) instead of the per-seed
    report (run_partA ``--raw``; same file name)."""
    if "per_seed" not in d.files or not any(k.startswith("table_") for k in d.files):
        raise ValueError(f"{path}: no per-seed arrays (keys {sorted(d.files)}); --tables must point at the report npz "
                         "that run_partA writes to --raw (table_<head>, per_seed, metrics, seeds, checkpoints)")


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"))


def _map(fn, tasks, workers: int):
    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, tasks))
    return [fn(t) for t in tasks]


def _out_size_note(out_dir: str) -> str:
    total = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir)
                if os.path.isfile(os.path.join(out_dir, f)))
    flag = "" if total <= OUT_BUDGET_BYTES else f" (OVER the {OUT_BUDGET_BYTES / 1e6:.1f} MB budget)"
    return f"deep_partA: --out holds {total / 1e6:.3f} MB{flag}"


# ---------------------------------------------------------------------------------------------------------------------
# Distances with the registered code
# ---------------------------------------------------------------------------------------------------------------------

def _w1_law(ref, atoms, weights) -> float:
    """W1 from a ``run_partA.LawRef`` to the law (atoms, weights), cumulative weights as in ``pred_law``."""
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    o = np.argsort(atoms, kind="stable")
    a = atoms[o]
    c = np.minimum(np.cumsum(weights[o]), 1.0)
    c[-1] = 1.0
    return float(ref.compare(a[None], c[None], want_w2=False)["w1"][0])


def fp_errors(spec: LearnerSpec, sup, fp, gtc) -> Dict[str, np.ndarray]:
    """e_fp, e_rep (and Cramer) per head and state; for PDC levels also e_fp_own, e_rep_own (and Cramer) against the
    level-k law built from the FP base value, and e_fp_own_true (true-V target, ``measure``). Arrays (H, N)."""
    from . import run_partA as RP
    from .fixedpoint import representation_floors
    from .gt import level_k_laws
    from .heads import head_law
    H, N = len(spec.heads), gtc.N
    m_f = RP.measure(spec, sup, fp.measure_tables(), gtc, mode="full")
    nan = lambda: np.full((H, N), np.nan)                                       # noqa: E731
    out = dict(e_fp=m_f["w1"][0, 0].copy(), e_fp_own_true=m_f["w1_own_true"][0, 0].copy(), e_rep=nan(),
               e_rep_cramer=nan(), e_fp_own=nan(), e_rep_own=nan(), e_rep_own_cramer=nan())
    for h, (_, kind) in enumerate(spec.heads):
        for s in range(N):
            fl = representation_floors(kind, sup, gtc.z, gtc.gt[s], fp.M, value=gtc.V[s])
            out["e_rep"][h, s] = _w1_law(gtc.gt_refs[s], *fl[PRIMARY_FLOOR[kind]])
            if "cramer" in fl:
                out["e_rep_cramer"][h, s] = _w1_law(gtc.gt_refs[s], *fl["cramer"])
    if spec.is_pdc:
        V_fp = fp.base_value()
        lk = level_k_laws(gtc.params, V_fp, kmax=spec.L, grid=gtc.grid).probs        # (L, N, grid)
        for h in range(1, H):
            kind = spec.heads[h][1]
            atoms, w = head_law(kind, sup, fp.tables[h][0])
            for s in range(N):
                ref = RP.LawRef(gtc.z, lk[h - 1, s])
                out["e_fp_own"][h, s] = _w1_law(ref, atoms[s], w[s])
                fl = representation_floors(kind, sup, gtc.z, lk[h - 1, s], fp.M)
                out["e_rep_own"][h, s] = _w1_law(ref, *fl[PRIMARY_FLOOR[kind]])
                if "cramer" in fl:
                    out["e_rep_own_cramer"][h, s] = _w1_law(ref, *fl["cramer"])
        del lk
    return out


# ---------------------------------------------------------------------------------------------------------------------
# --decompose
# ---------------------------------------------------------------------------------------------------------------------

def _decompose_job(task: dict) -> dict:
    np.seterr(over="ignore", invalid="ignore")
    from . import run_partA as RP
    from .fixedpoint import fixed_point
    from .heads import head_law, make_support
    V, learner, kappa = task["V"], task["learner"], float(task["kappa"])
    key = run_key(V, learner, kappa)
    if not os.path.exists(task["tables"]):
        return dict(key=key, missing=task["tables"])
    t0 = time.perf_counter()
    spec = LEARNERS[learner]
    sup = make_support(V)
    gtc = RP.GTContext(V, task["gt"], sup)
    meta = None
    if task.get("meta"):
        with open(task["meta"]) as fh:
            meta = json.load(fh)
        if abs(float(meta["kappa"]) - kappa) > 1e-12:
            raise ValueError(f"{task['meta']}: kappa {meta['kappa']} != {kappa}")
    with np.load(task["tables"]) as d:
        _need_per_seed(d, task["tables"])
        learned = [np.asarray(d[f"table_{n}"][-1:], dtype=np.float64) for n, _ in spec.heads]     # (1, R, N, dim)
        seeds = [int(x) for x in d["seeds"]]
        ckpt = int(d["checkpoints"][-1])
        metrics = [str(x) for x in d["metrics"]]
        stored_w1 = np.asarray(d["per_seed"][:, metrics.index("w1"), :, -1, :], dtype=np.float64)  # (R, H, N)
    H, N, R = len(spec.heads), gtc.N, len(seeds)
    fp = fixed_point(spec, sup, gtc.params, kappa=kappa, grid=gtc.grid)
    fp_info = fp.summary()
    if spec.base == "pc51":
        fp_c51 = fixed_point(LEARNERS["c51"], sup, gtc.params, kappa=kappa, grid=gtc.grid, check=False)
        fp_info["pc51_vs_c51_max_abs_dp"] = float(np.max(np.abs(fp.laws[0] - fp_c51.laws[0])))
    t_fp = time.perf_counter() - t0
    errs = fp_errors(spec, sup, fp, gtc)
    m_l = RP.measure(spec, sup, learned, gtc, mode="full")
    e_tot = m_l["w1"][0]                                                      # (R, H, N)
    e_sgd = np.full((R, H, N), np.nan)
    for h, (_, kind) in enumerate(spec.heads):
        fa, fw = head_law(kind, sup, fp.tables[h][0])                        # (N, k)
        la, lc = RP.pred_law(kind, sup, learned[h][0])                       # (R, N, k)
        for s in range(N):
            e_sgd[:, h, s] = RP.LawRef(fa[s], fw[s]).compare(la[:, s], lc[:, s], want_w2=False)["w1"]

    def ci(x):                                                                # (R, ...) -> (3, ...)
        return RP.bootstrap_mean_ci(np.asarray(x, dtype=np.float64))

    per_state = dict(e_rep=errs["e_rep"], e_rep_cramer=errs["e_rep_cramer"], e_fp=errs["e_fp"],
                     e_sgd=ci(e_sgd), e_tot=ci(e_tot))
    state_mean = dict(e_rep=np.mean(errs["e_rep"], -1), e_rep_cramer=np.mean(errs["e_rep_cramer"], -1),
                      e_fp=np.mean(errs["e_fp"], -1), e_sgd=ci(np.mean(e_sgd, -1)), e_tot=ci(np.mean(e_tot, -1)))
    raw = dict(e_sgd=e_sgd, e_tot=e_tot, e_rep=errs["e_rep"], e_rep_cramer=errs["e_rep_cramer"], e_fp=errs["e_fp"],
               stored_w1=stored_w1, seeds=np.asarray(seeds))
    levels = None
    if spec.is_pdc:
        own_t = m_l["w1_own_true"][0][:, 1:]                                  # (R, L, N)
        own_l = m_l["w1_own_learned"][0][:, 1:]
        sl = slice(1, H)
        levels = dict(
            per_state=dict(e_rep_own=errs["e_rep_own"][sl], e_rep_own_cramer=errs["e_rep_own_cramer"][sl],
                           e_fp_own=errs["e_fp_own"][sl], e_fp_own_true=errs["e_fp_own_true"][sl],
                           e_tot_own_true=np.mean(own_t, 0), e_tot_own_learned=np.mean(own_l, 0)),
            state_mean=dict(e_rep_own=np.mean(errs["e_rep_own"][sl], -1),
                            e_rep_own_cramer=np.mean(errs["e_rep_own_cramer"][sl], -1),
                            e_fp_own=np.mean(errs["e_fp_own"][sl], -1),
                            e_fp_own_true=np.mean(errs["e_fp_own_true"][sl], -1),
                            e_tot_own_true=ci(np.mean(own_t, -1)), e_tot_own_learned=ci(np.mean(own_l, -1))))
        raw.update(e_tot_own_true=own_t, e_tot_own_learned=own_l, e_fp_own=errs["e_fp_own"],
                   e_rep_own=errs["e_rep_own"], e_rep_own_cramer=errs["e_rep_own_cramer"],
                   e_fp_own_true=errs["e_fp_own_true"])
    os.makedirs(task["raw"], exist_ok=True)
    np.savez_compressed(os.path.join(task["raw"], f"deepA_decompose_{task['tag']}_{V}_{learner}{ksuffix(kappa)}.npz"),
                        **raw, **{f"fp_table_{n}": fp.tables[h] for h, (n, _) in enumerate(spec.heads)})
    res = dict(
        key=key, variant=V, learner=learner, kappa=kappa, heads=[n for n, _ in spec.heads],
        kinds=[k for _, k in spec.heads], seeds=seeds, checkpoint=ckpt, tables=os.path.basename(task["tables"]),
        lr=None if meta is None else meta.get("lr"), updates=None if meta is None else meta.get("updates"),
        stored_w1_max_abs_diff=float(np.nanmax(np.abs(e_tot - stored_w1))) if np.any(np.isfinite(stored_w1)) else None,
        fp=fp_info, per_state={k: _r(v) for k, v in per_state.items()},
        state_mean={k: _r(v) for k, v in state_mean.items()},
        seconds=dict(fp=t_fp, total=time.perf_counter() - t0))
    if levels is not None:
        res["levels"] = {part: {k: _r(v) for k, v in d.items()} for part, d in levels.items()}
    return res


def _decompose_md(results: List[dict]) -> str:
    lines = ["# H3 Part A deep check — error decomposition (state means, final checkpoint)", "",
             "e_rep: W1(best representable law, GT) (categorical: nearest atom; Cramér projection in its own column). "
             "e_fp: W1(fixed point, GT). e_sgd: W1(learned, fixed point). e_tot: W1(learned, GT). Brackets: 95 % "
             "percentile bootstrap interval over seeds. Own: PDC level against its own level-k target (FP: target "
             "from the FP base value; learned: true V, the registered definition).", ""]
    by_v: Dict[str, list] = {}
    for r in results:
        by_v.setdefault(r.get("variant", r["key"].split("/")[0]), []).append(r)
    for V in [v for v in VARIANTS_ALL if v in by_v]:
        lines += [f"## Variant {V}", "",
                  "| learner | κ | head | e_rep | e_rep Cramér | e_fp | e_sgd | e_tot | e_fp/e_tot | own e_rep | own e_fp "
                  "| own e_tot (true V) | FP residual |", "|" + "---|" * 13]
        for r in by_v[V]:
            if "missing" in r:
                lines.append(f"| {r['key']} | | | missing: {r['missing']} |" + " |" * 9)
                continue
            sm = r["state_mean"]
            lv = r.get("levels", {}).get("state_mean", {})
            for h, name in enumerate(r["heads"]):
                ef, et = sm["e_fp"][h], sm["e_tot"][0][h]
                ratio = ef / et if (ef is not None and et) else None
                own = (lambda k: lv[k][h - 1] if (h > 0 and k in lv) else None)
                own_tot = lv["e_tot_own_true"][0][h - 1] if (h > 0 and "e_tot_own_true" in lv) else None
                lines.append(
                    f"| {r['learner']} | {r['kappa']:g} | {name} | {_f(sm['e_rep'][h])} | {_f(sm['e_rep_cramer'][h])} | "
                    f"{_f(ef)} | {_ci([x[h] for x in sm['e_sgd']])} | {_ci([x[h] for x in sm['e_tot']])} | "
                    f"{_f(ratio, 2)} | {_f(own('e_rep_own'))} | {_f(own('e_fp_own'))} | {_f(own_tot)} | "
                    f"{r['fp']['residual'][h]:.1e} |")
        lines.append("")
    bad = [(r["key"], r["fp"]) for r in results if "fp" in r and not r["fp"]["ok"]]
    lines += ["## Fixed-point residuals", "",
              f"FPs above their tolerance: {len(bad)} of {sum(1 for r in results if 'fp' in r)}."]
    for key, f in bad:
        lines.append(f"- {key}: residual {f['residual']}, solved {f['residual_solved']}, tolerance {f['tolerance']}")
    return "\n".join(lines) + "\n"


def run_decompose(args) -> None:
    tasks = _tasks(args)
    results = _map(_decompose_job, tasks, args.workers)
    order = {run_key(t["V"], t["learner"], t["kappa"]): i for i, t in enumerate(_tasks(args, sort=False))}
    results.sort(key=lambda r: order.get(r["key"], 0))
    out = dict(item="D", tag=args.tag, tables=args.tables, meta=args.meta, gt_dir=args.gt_dir,
               rounding="6 significant digits", runs={r["key"]: r for r in results})
    _write_json(os.path.join(args.out, f"deepA_decompose_{args.tag}.json"), out)
    with open(os.path.join(args.out, f"deepA_decompose_{args.tag}.md"), "w") as fh:
        fh.write(_decompose_md(results))
    n_bad = sum(1 for r in results if "fp" in r and not r["fp"]["ok"])
    print(f"deep_partA decompose [{args.tag}]: {len(results)} runs, "
          f"{sum(1 for r in results if 'missing' in r)} missing, {n_bad} FPs above tolerance")


def _tasks(args, sort: bool = True) -> List[dict]:
    out = []
    for V in args.variants:
        for learner, kappa in args.runs:
            out.append(dict(V=V, learner=learner, kappa=kappa, tables=_fmt_path(args.tables, V, learner, kappa),
                            meta=_fmt_path(args.meta, V, learner, kappa), gt=os.path.join(args.gt_dir, f"gt_{V}.npz"),
                            raw=args.raw, tag=args.tag))
    if sort:
        out.sort(key=lambda d: (d["V"] != "T", d["V"] != "G"))          # the big grids first (load balance)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# --verify-w1 (independent code: numpy only; no pdc_wdist, no run_partA)
# ---------------------------------------------------------------------------------------------------------------------

def w1_indep(xa, wa, xb, wb) -> float:
    """W1 between two discrete laws on the line: merge the two supports and integrate |F_a - F_b| exactly.

    Both CDFs are constant between consecutive merged points, so W1 = sum_j |F_a(t_j) - F_b(t_j)| (t_(j+1) - t_j).
    Weights are normalised to sum 1."""
    xa = np.asarray(xa, dtype=np.float64).ravel()
    xb = np.asarray(xb, dtype=np.float64).ravel()
    wa = np.asarray(wa, dtype=np.float64).ravel()
    wb = np.asarray(wb, dtype=np.float64).ravel()
    x = np.concatenate([xa, xb])
    signed = np.concatenate([wa / np.sum(wa), -wb / np.sum(wb)])
    order = np.argsort(x, kind="stable")
    x = x[order]
    F = np.cumsum(signed[order])
    return float(np.sum(np.abs(F[:-1]) * np.diff(x)))


def _softmax_indep(o: np.ndarray) -> np.ndarray:
    e = np.exp(o - np.max(o))
    return e / np.sum(e)


def head_points(kind: str, variant: str, out: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The law a head output represents, re-implemented from ``run_partA.pred_law`` / ``heads.head_law``:
    value: a point mass at v; hl: softmax mass at the bin centres of linspace(vmin, vmax, m + 1); cat: softmax mass
    at the atoms linspace(vmin, vmax, m); quant: the sorted quantile values, weight 1/M each. (vmin, vmax) are the
    registered supports (``heads.SUPPORTS``)."""
    out = np.asarray(out, dtype=np.float64).ravel()
    vmin, vmax = (float(v) for v in SUPPORTS[variant])
    if kind == "value":
        return out[:1].copy(), np.ones(1)
    if kind == "hl":
        m = out.size
        e = np.linspace(vmin, vmax, m + 1)
        return 0.5 * (e[:-1] + e[1:]), _softmax_indep(out)
    if kind == "cat":
        return np.linspace(vmin, vmax, out.size), _softmax_indep(out)
    if kind == "quant":
        return np.sort(out), np.full(out.size, 1.0 / out.size)
    raise ValueError(kind)


def _verify_job(task: dict) -> dict:
    V, learner, kappa = task["V"], task["learner"], float(task["kappa"])
    key = run_key(V, learner, kappa)
    if not os.path.exists(task["tables"]):
        return dict(key=key, missing=task["tables"])
    t0 = time.perf_counter()
    spec = LEARNERS[learner]
    with np.load(task["gt"]) as g:
        z = np.asarray(g["z"], dtype=np.float64)
        gt = np.asarray(g["gt"], dtype=np.float64)
    with np.load(task["tables"]) as d:
        _need_per_seed(d, task["tables"])
        tabs = [np.asarray(d[f"table_{n}"][-1], dtype=np.float64) for n, _ in spec.heads]          # (R, N, dim)
        metrics = [str(x) for x in d["metrics"]]
        stored = np.asarray(d["per_seed"][:, metrics.index("w1"), :, -1, :], dtype=np.float64)    # (R, H, N)
        seeds = [int(x) for x in d["seeds"]]
    R, H, N = stored.shape
    rec = np.full((R, H, N), np.nan)
    for s in range(N):
        keep = gt[s] > 0
        gx, gw = z[keep], gt[s][keep]
        for h, (_, kind) in enumerate(spec.heads):
            for r in range(R):
                if not np.all(np.isfinite(tabs[h][r, s])):
                    continue
                x, w = head_points(kind, V, tabs[h][r, s])
                rec[r, h, s] = w1_indep(x, w, gx, gw)
    delta = rec - stored
    both = np.isfinite(rec) & np.isfinite(stored)
    over = np.argwhere(both & (np.abs(np.where(both, delta, 0.0)) > task["tol"]))
    entries = [dict(head=spec.heads[h][0], state=int(s), seed=seeds[r], stored=float(stored[r, h, s]),
                    recomputed=float(rec[r, h, s]), delta=float(delta[r, h, s])) for r, h, s in over[:V1_LIST_MAX]]
    nan_mismatch = int(np.count_nonzero(np.isfinite(rec) != np.isfinite(stored)))
    return dict(key=key, variant=V, learner=learner, kappa=kappa, n_checked=int(np.count_nonzero(both)),
                max_abs_delta=float(np.max(np.abs(delta[both]))) if both.any() else None,
                max_abs_delta_per_head=[float(np.max(np.abs(delta[:, h][both[:, h]]))) if both[:, h].any() else None
                                        for h in range(H)],
                n_over_tol=int(len(over)), over_tol=entries, nan_mismatch=nan_mismatch,
                seconds=time.perf_counter() - t0)


def run_verify_w1(args) -> None:
    tasks = _tasks(args)
    for t in tasks:
        t["tol"] = args.v1_tol
    results = _map(_verify_job, tasks, args.workers)
    done = [r for r in results if "missing" not in r]
    mx = max((r["max_abs_delta"] for r in done if r["max_abs_delta"] is not None), default=None)
    n_over = sum(r["n_over_tol"] for r in done)
    out = dict(item="V1", tag=args.tag, tol=args.v1_tol, max_abs_delta=mx, n_checked=sum(r["n_checked"] for r in done),
               n_over_tol=n_over, n_missing=len(results) - len(done),
               nan_mismatch=sum(r["nan_mismatch"] for r in done), passed=bool(mx is not None and mx <= args.v1_tol),
               runs={r["key"]: r for r in results})
    _write_json(os.path.join(args.out, f"deepA_v1_{args.tag}.json"), out)
    lines = ["# V1 — independent recomputation of the stored final-checkpoint W1 to the full GT", "",
             f"Entries checked: {out['n_checked']}; max |Δ| = {_f(mx, 6)}; entries with |Δ| > {args.v1_tol:g}: "
             f"{n_over}; NaN mismatches: {out['nan_mismatch']}; missing runs: {out['n_missing']}.", "",
             "| run | entries | max \\|Δ\\| | over tolerance |", "|---|---|---|---|"]
    for r in results:
        if "missing" in r:
            lines.append(f"| {r['key']} | missing | | |")
        else:
            lines.append(f"| {r['key']} | {r['n_checked']} | {_f(r['max_abs_delta'], 6)} | {r['n_over_tol']} |")
    with open(os.path.join(args.out, f"deepA_v1_{args.tag}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"deep_partA verify-w1 [{args.tag}]: max |delta| {mx}, {n_over} entries over {args.v1_tol:g}")


# ---------------------------------------------------------------------------------------------------------------------
# --per-state (V4)
# ---------------------------------------------------------------------------------------------------------------------

def _per_state_job(task: dict) -> dict:
    from . import run_partA as RP
    V, learner, kappa = task["V"], task["learner"], float(task["kappa"])
    key = run_key(V, learner, kappa)
    spec = LEARNERS[learner]
    if not (spec.is_pdc or learner == "mse"):
        return dict(key=key, skipped=True)
    if not os.path.exists(task["tables"]):
        return dict(key=key, missing=task["tables"])
    with np.load(task["tables"]) as d:
        _need_per_seed(d, task["tables"])
        metrics = [str(x) for x in d["metrics"]]
        final = np.asarray(d["per_seed"][:, :, :, -1, :], dtype=np.float64)              # (R, n_metrics, H, N)
    p = make_variant(V)
    N = final.shape[-1]
    res = dict(key=key, variant=V, learner=learner, kappa=kappa, heads=[n for n, _ in spec.heads])
    if spec.is_pdc:
        a1t = RP.bootstrap_mean_ci(final[:, metrics.index("w1_own_true"), 1:, :])
        a1l = RP.bootstrap_mean_ci(final[:, metrics.index("w1_own_learned"), 1:, :])
        a2 = RP.bootstrap_mean_ci(final[:, metrics.index("w1"), 1:, :])
        c = p.coin_state
        pred = [[p.gamma ** (c - s) if s <= c - k else 0.0 for s in range(N)] for k in range(1, spec.L + 1)]
        res.update(A1_own_true=_r(a1t), A1_own_learned=_r(a1l), A2_w1=_r(a2), A2_pred_C_formula=_r(pred))
    if learner == "mse":
        with np.load(task["gt"]) as g:
            z = np.asarray(g["z"], dtype=np.float64)
            P = np.asarray(g["gt"], dtype=np.float64)
            Vt = np.asarray(g["true_values"], dtype=np.float64)
        mad = np.array([np.sum(P[s] * np.abs(z - Vt[s])) for s in range(N)])
        w1 = final[:, metrics.index("w1"), 0, :]
        res.update(A4_w1=_r(RP.bootstrap_mean_ci(w1)), A4_mad=_r(mad), A4_diff=_r(RP.bootstrap_mean_ci(w1 - mad)))
    return res


def run_per_state(args) -> None:
    results = [r for r in _map(_per_state_job, _tasks(args, sort=False), args.workers) if not r.get("skipped")]
    out = dict(item="V4", tag=args.tag, axes="stat(mean,lo,hi) x level x state (A1, A2); stat x state (A4)",
               runs={r["key"]: r for r in results})
    _write_json(os.path.join(args.out, f"deepA_v4_per_state_{args.tag}.json"), out)
    lines = ["# V4 — exact per-state tables (seed mean [95 % interval], final checkpoint)", "",
             "A1 and A2 per state are written here for variant C; every variant is in the JSON file.", ""]
    for r in results:
        if "missing" in r:
            lines.append(f"- {r['key']}: missing {r['missing']}")
            continue
        if "A4_diff" in r:
            lines += [f"## A4 — {r['key']}: MSE W1 − mean absolute deviation, per state", "",
                      "| state | W1 | MAD | W1 − MAD |", "|---|---|---|---|"]
            for s in range(len(r["A4_mad"])):
                lines.append(f"| {s} | {_ci([x[s] for x in r['A4_w1']])} | {_f(r['A4_mad'][s])} | "
                             f"{_ci([x[s] for x in r['A4_diff']])} |")
            lines.append("")
        if "A2_w1" in r and r["variant"] == "C":                    # per-state tables in Markdown for C only (size)
            N = len(r["A2_pred_C_formula"][0])
            lines += [f"## A1 and A2 — {r['key']} (seed means; A1 own target with true V | learned base value; A2 W1 "
                      "to the full GT, prediction in brackets, registered for C)", "",
                      "| level | " + " | ".join(str(s) for s in range(N)) + " |", "|---|" + "---|" * N]
            for k in range(len(r["A2_w1"][0])):
                a1 = " | ".join(f"{_f(r['A1_own_true'][0][k][s], 3)} \\| {_f(r['A1_own_learned'][0][k][s], 3)}"
                                for s in range(N))
                a2 = " | ".join(f"{_f(r['A2_w1'][0][k][s], 3)} ({_f(r['A2_pred_C_formula'][k][s], 3)})"
                                for s in range(N))
                lines.append(f"| A1 L{k + 1} | {a1} |")
                lines.append(f"| A2 L{k + 1} | {a2} |")
            lines.append("")
    with open(os.path.join(args.out, f"deepA_v4_per_state_{args.tag}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"deep_partA per-state [{args.tag}]: {len(results)} runs")


# ---------------------------------------------------------------------------------------------------------------------
# --sensitivity (item S)
# ---------------------------------------------------------------------------------------------------------------------

def _sensitivity_job(task: dict) -> dict:
    np.seterr(over="ignore", invalid="ignore")
    from . import run_partA as RP
    from .fixedpoint import fixed_point, support_with_sigma
    from .heads import HL_SIGMA_BINS, N_ATOMS, make_support
    V = task["V"]
    sup0 = make_support(V)
    gtc = RP.GTContext(V, task["gt"], sup0)
    configs = []
    for m in SENS_M:
        for learner in ("c51", "pdc_hlc51_L8"):
            configs.append(dict(learner=learner, m=m, M=N_QUANT, kappa=KAPPA, sigma_bins=HL_SIGMA_BINS))
    for M in SENS_QUANT:
        for k in SENS_KAPPA:
            configs.append(dict(learner="qr", m=N_ATOMS, M=M, kappa=k, sigma_bins=HL_SIGMA_BINS))
    for sb in SENS_SIGMA:
        configs.append(dict(learner="hlgauss", m=N_ATOMS, M=N_QUANT, kappa=KAPPA, sigma_bins=sb))
    rows = []
    for cfg in configs:
        t0 = time.perf_counter()
        spec = LEARNERS[cfg["learner"]]
        sup = make_support(V, cfg["m"])
        if cfg["sigma_bins"] != HL_SIGMA_BINS:
            sup = support_with_sigma(sup, cfg["sigma_bins"])
        fp = fixed_point(spec, sup, gtc.params, M=cfg["M"], kappa=cfg["kappa"], grid=gtc.grid)
        e = fp_errors(spec, sup, fp, gtc)
        row = dict(cfg, heads=[n for n, _ in spec.heads], fp=fp.summary(),
                   state_mean={k: _r(np.mean(v, -1)) for k, v in e.items()}, seconds=time.perf_counter() - t0)
        if V == "C":
            row["per_state"] = {k: _r(v) for k, v in e.items()}
        rows.append(row)
    return dict(variant=V, rows=rows)


def run_sensitivity(args) -> None:
    variants = [v for v in args.variants if v in SENS_VARIANTS]
    tasks = [dict(V=V, gt=os.path.join(args.gt_dir, f"gt_{V}.npz")) for V in variants]
    results = _map(_sensitivity_job, tasks, args.workers)
    out = dict(item="S", tag=args.tag, variants={r["variant"]: r["rows"] for r in results})
    _write_json(os.path.join(args.out, f"deepA_sensitivity_{args.tag}.json"), out)
    lines = ["# Item S — representation sensitivity (fixed points only; state means)", "",
             "| variant | learner | m | M | κ | σ/bin | head | e_rep | e_rep Cramér | e_fp | own e_rep | own e_fp | ok |",
             "|" + "---|" * 13]
    for r in results:
        for row in r["rows"]:
            sm = row["state_mean"]
            for h, name in enumerate(row["heads"]):
                lines.append(f"| {r['variant']} | {row['learner']} | {row['m']} | {row['M']} | {row['kappa']:g} | "
                             f"{row['sigma_bins']:g} | {name} | {_f(sm['e_rep'][h])} | {_f(sm['e_rep_cramer'][h])} | "
                             f"{_f(sm['e_fp'][h])} | {_f(sm['e_rep_own'][h])} | {_f(sm['e_fp_own'][h])} | "
                             f"{row['fp']['ok']} |")
    with open(os.path.join(args.out, f"deepA_sensitivity_{args.tag}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"deep_partA sensitivity [{args.tag}]: {sum(len(r['rows']) for r in results)} fixed points")


# ---------------------------------------------------------------------------------------------------------------------
# --compare (V3) and --seed-profile (M)
# ---------------------------------------------------------------------------------------------------------------------

def compare_npz(path_a: str, path_b: str) -> dict:
    """Key by key: present in both, same shape and dtype, bit-identical (NaN equal to NaN), max |a - b|."""
    keys = {}
    with np.load(path_a) as A, np.load(path_b) as B:
        for k in sorted(set(A.files) | set(B.files)):
            if k not in A.files or k not in B.files:
                keys[k] = dict(in_a=k in A.files, in_b=k in B.files, identical=False)
                continue
            a, b = A[k], B[k]
            same_shape = a.shape == b.shape
            if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
                ident = bool(same_shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True))
                mad = (float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                       if same_shape and a.size else None)
            else:
                ident = bool(same_shape and np.array_equal(a, b))
                mad = None
            keys[k] = dict(identical=ident, shape_a=list(a.shape), shape_b=list(b.shape), dtype_a=str(a.dtype),
                           dtype_b=str(b.dtype), max_abs_diff=mad)
    tables = [k for k in keys if k.startswith("table_")]
    return dict(a=path_a, b=path_b, keys=keys, n_tables=len(tables),
                tables_identical=bool(tables) and all(keys[k]["identical"] for k in tables),
                all_identical=all(v["identical"] for v in keys.values()))


def seed_profile(path: str, spec: LearnerSpec) -> dict:
    """Per seed of a stored report: the selection metric at the last checkpoint and, per head, its component."""
    from . import run_partA as RP
    with np.load(path) as d:
        metrics = [str(x) for x in d["metrics"]]
        per_seed = np.asarray(d["per_seed"], dtype=np.float64)                         # (R, n_m, H, n_ck, N)
        seeds = [int(x) for x in d["seeds"]]
    meas = {m: np.transpose(per_seed[:, i], (2, 0, 1, 3)) for i, m in enumerate(metrics)}   # (n_ck, R, H, N)
    sel = RP.selection_metric(spec, meas)[-1]
    rows = []
    for r, sd in enumerate(seeds):
        heads = []
        for h, (name, _) in enumerate(spec.heads):
            if h == 0 and (spec.is_pdc or spec.base in ("mse", "hlgauss")):
                comp, x = "abs_mean_err", np.abs(meas["mean_err"][-1, r, h])
            elif h == 0:
                comp, x = "w1", meas["w1"][-1, r, h]
            else:
                comp, x = "w1_own_true", meas["w1_own_true"][-1, r, h]
            worst = int(np.nanargmax(x)) if np.any(np.isfinite(x)) else None
            heads.append(dict(head=name, component=comp, state_mean=_r(np.mean(x)), worst_state=worst,
                              worst_value=_r(x[worst]) if worst is not None else None))
        rows.append(dict(seed=sd, selection_metric=_r(sel[r]), heads=heads))
    return dict(path=path, learner=spec.name, seeds=seeds, per_seed=rows)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--decompose", action="store_true", help="item D")
    ap.add_argument("--verify-w1", action="store_true", help="item V1")
    ap.add_argument("--per-state", action="store_true", help="item V4")
    ap.add_argument("--sensitivity", action="store_true", help="item S")
    ap.add_argument("--compare", nargs=2, metavar=("A_NPZ", "B_NPZ"), help="item V3: bit-for-bit comparison")
    ap.add_argument("--seed-profile", metavar="REPORT_NPZ", help="item M: per-seed profile of a stored report")
    ap.add_argument("--gt-dir", help="directory with gt_<V>.npz (pdc_toy1d.gt_run)")
    ap.add_argument("--tables", help="pattern of the per-seed report npz ({V}, {L}, {K})")
    ap.add_argument("--meta", default=None, help="optional pattern of the report json ({V}, {L}, {K}): kappa check, lr")
    ap.add_argument("--out", required=True, help="compact outputs (JSON, Markdown)")
    ap.add_argument("--raw", default=None, help="large arrays")
    ap.add_argument("--variants", default=",".join(VARIANTS_ALL))
    ap.add_argument("--runs", default=RUNS_DEFAULT, help="learner[@kappa],... (kappa default 1)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--v1-tol", type=float, default=V1_TOL)
    a = ap.parse_args(argv)
    a.variants = [v.strip().upper() for v in a.variants.split(",") if v.strip()]
    for v in a.variants:
        if v not in VARIANTS_ALL:
            ap.error(f"unknown variant {v!r}")
    try:
        a.runs = parse_runs(a.runs)
    except ValueError as e:
        ap.error(str(e))
    needs_tables = a.decompose or a.verify_w1 or a.per_state
    if needs_tables and not (a.tables and a.gt_dir):
        ap.error("--decompose, --verify-w1 and --per-state need --tables and --gt-dir")
    if a.sensitivity and not a.gt_dir:
        ap.error("--sensitivity needs --gt-dir")
    if (a.decompose or a.sensitivity) and not a.raw:
        ap.error("--decompose and --sensitivity need --raw")
    if not (needs_tables or a.sensitivity or a.compare or a.seed_profile):
        ap.error("nothing to do: give at least one of --decompose, --verify-w1, --per-state, --sensitivity, "
                 "--compare, --seed-profile")
    return a


def main(argv=None):
    np.seterr(over="ignore", invalid="ignore")
    args = parse_args(argv)
    t0 = time.perf_counter()
    os.makedirs(args.out, exist_ok=True)
    if args.raw:
        os.makedirs(args.raw, exist_ok=True)
    if args.verify_w1:
        run_verify_w1(args)
    if args.per_state:
        run_per_state(args)
    if args.decompose:
        run_decompose(args)
    if args.sensitivity:
        run_sensitivity(args)
    if args.compare:
        res = compare_npz(*args.compare)
        _write_json(os.path.join(args.out, f"deepA_v3_{args.tag}.json"), dict(item="V3", tag=args.tag, **res))
        print(f"deep_partA compare [{args.tag}]: tables identical {res['tables_identical']}, all keys identical "
              f"{res['all_identical']}")
    if args.seed_profile:
        if len(args.runs) != 1:
            raise SystemExit("--seed-profile needs exactly one learner in --runs")
        res = seed_profile(args.seed_profile, LEARNERS[args.runs[0][0]])
        _write_json(os.path.join(args.out, f"deepA_m_{args.tag}.json"), dict(item="M", tag=args.tag, **res))
        print(f"deep_partA seed-profile [{args.tag}]: {len(res['seeds'])} seeds")
    print(_out_size_note(args.out))
    print(f"deep_partA done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
