"""Run driver of Part A: step-size sweep and reporting runs (project.md §5.2 "Training protocol", "Measurements";
R5-R8; brief p1d-learn "Protocol and outputs").

Usage::

    python -m pdc_toy1d.run_partA --variant C --stage tabular --phase sweep  --gt <gt_C.npz> --out <dir> --raw <dir>
    python -m pdc_toy1d.run_partA --variant C --stage tabular --phase report --gt <gt_C.npz> --out <dir> --raw <dir>

Sweep (per learner): 8 log-spaced step sizes x selection seeds 0-2, 20,000 updates. The selection metric (R5) is
computed at every checkpoint; the step size with the lowest mean (over seeds) final metric is chosen. Edge rule: if
it is the smallest or the largest, one more value one grid step beyond that edge is run and the choice is redone.
Extension rule (R7): if the chosen step size's mean metric falls by more than 5 % between 0.9 T and T, that
configuration is rerun at 2 T updates on the selection seeds, flagged, and the report phase uses 2 T.
Writes ``<out>/sweep_<stage>_<V>_<learner>.json`` and raw per-run arrays to ``<raw>``.

Report (per learner): the chosen step size on seeds 100-109; per state, head and checkpoint the summary against the
full GT (W1, W2 - not for T -, mean and sd errors, 10/50/90 % quantiles) and, for PDC levels, W1 and W2 to the own
level-k target computed with the true V and with the learned base value. Writes the seed aggregates (mean and 95 %
percentile-bootstrap interval over the seeds) to ``<out>/report_<stage>_<V>_<learner>.{npz,json}`` and the per-seed
arrays to ``<raw>``.

Distances: :class:`LawRef` computes exactly what ``pdc_wdist.summary`` computes (same quantile-function conventions;
the tests check the agreement) but in O(k log n) per prediction against a reference with n atoms, which matters for
the 400,001-atom GT of T.

Learned-V level targets: for the acyclic variants (D, C, G, T) S_k = s + k, so the level-k law with a value vector V
is the true-V law shifted by gamma^k (V(s + k) - V_true(s + k)) (no shift when the episode ends within k steps);
W1(pred, target + delta) = W1(pred - delta, target), so the prediction is shifted instead. For S the laws are
recomputed with :func:`pdc_toy1d.gt.level_k_laws`.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Dict, List

import numpy as np

from .chain import make_variant
from .gt import Grid, level_k_laws
from .heads import (
    KAPPA,
    LEARNERS,
    N_QUANT,
    SUPPORTS,
    LearnerSpec,
    Support,
    c_m_scale,
    head_law,
    head_mean,
    make_support,
)
from .tabular import checkpoints, train_tabular

DEFAULT_UPDATES = 20_000
SEL_SEEDS = (0, 1, 2)                       # R6
REP_SEEDS = tuple(range(100, 110))          # R6
N_LRS = 8
EXTENSION_DROP = 0.05                       # R7
QS = (0.1, 0.5, 0.9)
BOOT_N = 2000
BOOT_SEED = 12345

# Step-size ranges (geomspace endpoints, N_LRS values). Tabular: from an exploratory sweep on variant C (2026-11-20;
# 12 values, seed 0, 20,000 updates, both initialisations), so that the optimum lies inside the range. Optima found:
# MSE 0.018 (random init; with the zero init the smallest step wins, see SPEC-QUESTION in the brief report), HL-Gauss
# 0.66 (random init; zero init: smallest wins), C51 0.66, preconditioned C51 3.5, PDC HL-Gauss/C51 0.28 (L4) and
# 0.66 (L8), PDC MSE/QR 0.018-0.079. QR with kappa = 1 kept improving up to 3 (no interior optimum; the edge rule
# applies). MLP (Adam): an exploratory sweep on C (2026-11-20; 8 values from 3e-5 to 3e-2, seed 0, 20,000 updates)
# put every optimum inside that grid: MSE 5.8e-4, HL-Gauss 1.1e-2, C51 and preconditioned C51 2.2e-4, QR 1.1e-2 (flat
# near the kappa = 1 floor), PDC HL-Gauss/C51 2.2e-4, PDC MSE/QR 1.6e-3.
LR_RANGES = {
    "tabular": {
        "mse": (2e-3, 0.3), "qr": (0.01, 3.0), "pdc_mseqr_L4": (2e-3, 0.5), "pdc_mseqr_L8": (2e-3, 0.5),
        "hlgauss": (0.03, 10.0), "c51": (0.03, 10.0), "pc51": (0.3, 100.0),
        "pdc_hlc51_L4": (0.03, 10.0), "pdc_hlc51_L8": (0.03, 10.0),
    },
    "mlp": {name: (3e-5, 3e-2) for name in LEARNERS},
}

FULL_METRICS = ("w1", "w2", "mean_err", "sd_err", "q10", "q50", "q90")
OWN_METRICS = ("w1_own_true", "w2_own_true", "w1_own_learned", "w2_own_learned")
METRICS = FULL_METRICS + OWN_METRICS
STATE_MEAN_METRICS = ("w1", "w2", "abs_mean_err", "abs_sd_err", "w1_own_true", "w2_own_true", "w1_own_learned",
                      "w2_own_learned")


def lr_grid(stage: str, learner: str, n: int = N_LRS, lr_range=None) -> np.ndarray:
    lo, hi = lr_range if lr_range is not None else LR_RANGES[stage][learner]
    return np.geomspace(lo, hi, n) if n > 1 else np.array([float(np.sqrt(lo * hi))])


# ---------------------------------------------------------------------------------------------------------------------
# Exact distances to a reference law (same conventions as pdc_wdist.summary)
# ---------------------------------------------------------------------------------------------------------------------

class LawRef:
    """A reference law prepared for exact W1, W2 and summaries against many step-function laws.

    With cumulative weights C_i, the partial moments PM(u) = int_0^u F^-1 and PQ(u) = int_0^u (F^-1)^2 are piecewise
    linear in u. A prediction with atoms y_j and cumulative weights c_j has F^-1 = y_j on (c_(j-1), c_j], so
    W2^2 = sum_j [y_j^2 dc_j - 2 y_j dPM_j + dPQ_j] and W1 = sum_j int |y_j - F_ref^-1|, split at u* = F_ref(y_j).
    """

    def __init__(self, x, w):
        x = np.asarray(x, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64)
        keep = w > 0
        x, w = x[keep], w[keep]
        order = np.argsort(x, kind="stable")
        x, w = x[order], w[order]
        w = w / np.sum(w)
        C = np.minimum(np.cumsum(w), 1.0)
        C[-1] = 1.0
        self.x, self.C = x, C
        self.Cprev = np.concatenate([[0.0], C[:-1]])
        self.Mprev = np.concatenate([[0.0], np.cumsum(w * x)[:-1]])
        self.Qprev = np.concatenate([[0.0], np.cumsum(w * x * x)[:-1]])
        self.mean = float(np.sum(w * x))
        self.sd = float(np.sqrt(np.sum(w * (x - self.mean) ** 2)))
        self.q = {f"q{int(round(100 * u))}": float(x[min(np.searchsorted(C, u, side="left"), x.size - 1)])
                  for u in QS}

    def cdf(self, y):
        i = np.searchsorted(self.x, y, side="right")
        return np.where(i > 0, self.C[np.maximum(i - 1, 0)], 0.0)

    def partial(self, u):
        i = np.minimum(np.searchsorted(self.C, u, side="left"), self.x.size - 1)
        du = u - self.Cprev[i]
        xi = self.x[i]
        return self.Mprev[i] + du * xi, self.Qprev[i] + du * xi * xi

    def compare(self, atoms, cum, want_w2: bool = True) -> Dict[str, np.ndarray]:
        """Summaries of P predictions: ``atoms`` (P, k) sorted ascending, ``cum`` (P, k) cumulative weights (last 1).

        Returns arrays (P,): w1, w2 (NaN if not wanted), mean_a, sd_a, q10_a, q50_a, q90_a. Rows with a non-finite
        atom or weight give NaN.
        """
        y = np.asarray(atoms, dtype=np.float64)
        c = np.asarray(cum, dtype=np.float64)
        P, k = y.shape
        bad = ~(np.all(np.isfinite(y), axis=1) & np.all(np.isfinite(c), axis=1))
        if np.any(bad):
            y = np.where(bad[:, None], 0.0, y)
            c = np.where(bad[:, None], np.linspace(1.0 / k, 1.0, k)[None, :], c)
        zero = np.zeros((P, 1))
        cp = np.concatenate([zero, c[:, :-1]], axis=1)
        PMc, PQc = self.partial(c)
        PMcp = np.concatenate([zero, PMc[:, :-1]], axis=1)
        PQcp = np.concatenate([zero, PQc[:, :-1]], axis=1)
        us = np.clip(self.cdf(y), cp, c)
        PMus, _ = self.partial(us)
        w1 = np.sum(y * (us - cp) - (PMus - PMcp) + (PMc - PMus) - y * (c - us), axis=1)
        out = {"w1": np.maximum(w1, 0.0)}
        if want_w2:
            w2sq = np.sum(y * y * (c - cp) - 2.0 * y * (PMc - PMcp) + (PQc - PQcp), axis=1)
            out["w2"] = np.sqrt(np.maximum(w2sq, 0.0))
        else:
            out["w2"] = np.full(P, np.nan)
        dc = c - cp
        mean_a = np.sum(dc * y, axis=1)
        out["mean_a"] = mean_a
        out["sd_a"] = np.sqrt(np.sum(dc * (y - mean_a[:, None]) ** 2, axis=1))
        rows = np.arange(P)
        for u in QS:
            idx = np.minimum(np.sum(c < u, axis=1), k - 1)
            out[f"q{int(round(100 * u))}_a"] = y[rows, idx]
        if np.any(bad):
            for key in out:
                out[key] = np.where(bad, np.nan, out[key])
        return out


def pred_law(kind: str, sup: Support, out):
    """Atoms (sorted) and cumulative weights (last exactly 1) of head outputs ``out`` (..., dim)."""
    atoms, w = head_law(kind, sup, out)
    cum = np.minimum(np.cumsum(w, axis=-1), 1.0)
    cum[..., -1] = 1.0
    return np.ascontiguousarray(atoms), cum


# ---------------------------------------------------------------------------------------------------------------------
# Ground truth context
# ---------------------------------------------------------------------------------------------------------------------

class GTContext:
    """The GT of one variant (from the npz of ``pdc_toy1d.gt_run``) prepared for the measurements."""

    def __init__(self, variant: str, gt_path: str, sup: Support):
        self.params = make_variant(variant)
        self.variant = self.params.name
        self.N = self.params.n_states
        self.gamma = float(self.params.gamma)
        with np.load(gt_path) as d:
            self.z = np.asarray(d["z"], dtype=np.float64)
            self.delta = float(d["delta"])
            self.gt = np.asarray(d["gt"], dtype=np.float64)
            self.V = np.asarray(d["true_values"], dtype=np.float64)
            gamma_file = float(d["gamma"])
            self._lk = np.asarray(d["level_k"]) if ("level_k" in d.files and bool(d["level_k_stored"])) else None
        if abs(gamma_file - self.gamma) > 1e-12 or self.gt.shape[0] != self.N:
            raise ValueError(f"{gt_path} does not match variant {self.variant}")
        self.grid = Grid(delta=self.delta, n_half=(self.z.size - 1) // 2)
        self.acyclic = self.params.slip == 0.0
        self.want_w2 = self.variant != "T"                  # T reports W1 only (R3)
        self.gt_refs = [LawRef(self.z, self.gt[s]) for s in range(self.N)]
        outside = (self.z < sup.vmin) | (self.z > sup.vmax)
        self.gt_mass_outside_support = self.gt[:, outside].sum(axis=1)
        self._level_cache: Dict[int, List[LawRef]] = {}
        self._cache_all = self.z.size <= 50_001

    def _level_probs(self):
        if self._lk is None:
            self._lk = level_k_laws(self.params, self.V, kmax=8, grid=self.grid).probs
        return self._lk

    def level_refs(self, k: int) -> List[LawRef]:
        """The level-k laws with the true V, one LawRef per state (cached; one level at a time for big grids)."""
        if k not in self._level_cache:
            if not self._cache_all:
                self._level_cache.clear()
            lk = self._level_probs()
            self._level_cache[k] = [LawRef(self.z, lk[k - 1, s]) for s in range(self.N)]
        return self._level_cache[k]

    def shift_learned(self, k: int, V_learned: np.ndarray) -> np.ndarray:
        """gamma^k (V(s + k) - V_true(s + k)) per state (0 where the episode ends within k steps); acyclic only.

        ``V_learned`` (..., N) -> (..., N)."""
        out = np.zeros(V_learned.shape, dtype=np.float64)
        for s in range(self.N):
            if s + k <= self.N - 1:
                out[..., s] = self.gamma ** k * (V_learned[..., s + k] - self.V[s + k])
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------------------------------------

def measure(spec: LearnerSpec, sup: Support, tables, gtc: GTContext, mode: str = "full") -> Dict[str, np.ndarray]:
    """Per checkpoint, run, head and state: the metrics of :data:`METRICS`, arrays (n_ck, R, H, N), NaN where a
    metric does not apply.

    ``mode`` 'full': everything (report phase). 'selection': only what the selection metric needs (base head vs the
    full GT; levels vs the own target with the true V).
    """
    n_ck, R, N = tables[0].shape[:3]
    H = len(spec.heads)
    res = {m: np.full((n_ck, R, H, N), np.nan) for m in METRICS}
    V_learned = None
    if spec.is_pdc and mode == "full":
        V_learned = head_mean(spec.heads[0][1], sup, tables[0])        # (n_ck, R, N)
    for h, (name, kind) in enumerate(spec.heads):
        atoms, cum = pred_law(kind, sup, tables[h])                  # (n_ck, R, N, k)
        k_at = atoms.shape[-1]
        is_level = name != "base"
        lev = int(name[1:]) if is_level else 0
        if mode == "full" or not is_level:
            for s in range(N):
                a = atoms[:, :, s].reshape(-1, k_at)
                c = cum[:, :, s].reshape(-1, k_at)
                ref = gtc.gt_refs[s]
                o = ref.compare(a, c, want_w2=gtc.want_w2)
                res["w1"][:, :, h, s] = o["w1"].reshape(n_ck, R)
                res["w2"][:, :, h, s] = o["w2"].reshape(n_ck, R)
                res["mean_err"][:, :, h, s] = (o["mean_a"] - ref.mean).reshape(n_ck, R)
                res["sd_err"][:, :, h, s] = (o["sd_a"] - ref.sd).reshape(n_ck, R)
                for qn in ("q10", "q50", "q90"):
                    res[qn][:, :, h, s] = o[qn + "_a"].reshape(n_ck, R)
        if not is_level:
            continue
        refs = gtc.level_refs(lev)
        for s in range(N):
            a = atoms[:, :, s].reshape(-1, k_at)
            c = cum[:, :, s].reshape(-1, k_at)
            o = refs[s].compare(a, c, want_w2=gtc.want_w2)
            res["w1_own_true"][:, :, h, s] = o["w1"].reshape(n_ck, R)
            res["w2_own_true"][:, :, h, s] = o["w2"].reshape(n_ck, R)
        if mode != "full":
            continue
        if gtc.acyclic:
            shift = gtc.shift_learned(lev, V_learned)                    # (n_ck, R, N)
            for s in range(N):
                a = atoms[:, :, s] - shift[:, :, s][..., None]
                o = refs[s].compare(a.reshape(-1, k_at), cum[:, :, s].reshape(-1, k_at), want_w2=gtc.want_w2)
                res["w1_own_learned"][:, :, h, s] = o["w1"].reshape(n_ck, R)
                res["w2_own_learned"][:, :, h, s] = o["w2"].reshape(n_ck, R)
    if spec.is_pdc and mode == "full" and not gtc.acyclic:
        _measure_learned_cyclic(spec, sup, tables, gtc, V_learned, res)
    return res


def _measure_learned_cyclic(spec, sup, tables, gtc, V_learned, res):
    """Level-k targets with the learned base value for a cyclic variant (S): recomputed per checkpoint and run."""
    n_ck, R, N = tables[0].shape[:3]
    laws = [pred_law(kind, sup, tables[h]) for h, (_, kind) in enumerate(spec.heads)]
    for i in range(n_ck):
        for j in range(R):
            V = V_learned[i, j]
            if not np.all(np.isfinite(V)):
                continue
            lk = level_k_laws(gtc.params, V, kmax=spec.L, grid=gtc.grid).probs
            for h in range(1, len(spec.heads)):
                atoms, cum = laws[h]
                for s in range(N):
                    o = LawRef(gtc.z, lk[h - 1, s]).compare(atoms[i, j, s][None], cum[i, j, s][None],
                                                            want_w2=gtc.want_w2)
                    res["w1_own_learned"][i, j, h, s] = o["w1"][0]
                    res["w2_own_learned"][i, j, h, s] = o["w2"][0]


def selection_metric(spec: LearnerSpec, meas: Dict[str, np.ndarray]) -> np.ndarray:
    """R5 selection metric per checkpoint and run, (n_ck, R).

    MSE, HL-Gauss: mean over states of |mean error| (base head). C51, preconditioned C51, QR: mean over states of W1 to
    the full GT. PDC: mean over its heads of (base: mean over states of |mean error|; level k: mean over states of W1
    to its own level-k target computed with the true V).
    """
    if spec.is_pdc:
        parts = [np.mean(np.abs(meas["mean_err"][:, :, 0, :]), axis=-1)]
        for h in range(1, len(spec.heads)):
            parts.append(np.mean(meas["w1_own_true"][:, :, h, :], axis=-1))
        return np.mean(np.stack(parts), axis=0)
    if spec.base in ("mse", "hlgauss"):
        return np.mean(np.abs(meas["mean_err"][:, :, 0, :]), axis=-1)
    return np.mean(meas["w1"][:, :, 0, :], axis=-1)


# ---------------------------------------------------------------------------------------------------------------------
# Training dispatch
# ---------------------------------------------------------------------------------------------------------------------

def train(stage: str, variant, spec, sup, lrs, seeds, n_updates, ckpts, init, streams, kappa=KAPPA):
    if stage == "tabular":
        return train_tabular(variant, spec, sup, lrs, seeds, n_updates, ckpts, init=init, streams=streams,
                             kappa=kappa)
    from .mlp import train_mlp                       # JAX is imported only for the MLP stage
    return train_mlp(variant, spec, sup, lrs, seeds, n_updates, ckpts, streams=streams, kappa=kappa)


def _nan_inf(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(x), x, np.inf)


def _json_float(x):
    x = float(x)
    return x if np.isfinite(x) else None


# ---------------------------------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------------------------------

def sweep_learner(args, spec: LearnerSpec, sup: Support, gtc: GTContext, streams: dict) -> dict:
    stage, T = args.stage, int(args.updates)
    ck = checkpoints(T)
    i09, iT = ck.index(int(0.9 * T) // 10 * 10), ck.index(T)
    sel_seeds = list(args.sel_seeds)
    lrs = list(lr_grid(stage, spec.name, args.n_lrs, args.lr_range))
    t0 = time.perf_counter()
    raw_tables: Dict[str, list] = {}

    def run(lr_list):
        lr_runs = [lr for lr in lr_list for _ in sel_seeds]
        seed_runs = [sd for _ in lr_list for sd in sel_seeds]
        out = train(stage, gtc.variant, spec, sup, lr_runs, seed_runs, T, ck, args.init, streams, args.kappa)
        meas = measure(spec, sup, out["tables"], gtc, mode="selection")
        metric = selection_metric(spec, meas).reshape(len(ck), len(lr_list), len(sel_seeds))
        for h, (name, _) in enumerate(spec.heads):
            raw_tables.setdefault(name, []).append(
                out["tables"][h].reshape((len(ck), len(lr_list), len(sel_seeds)) + out["tables"][h].shape[2:]))
        return metric, out

    metric, out = run(lrs)
    train_seconds = [out["seconds"]]
    edge = None
    final = _nan_inf(np.mean(metric[iT], axis=-1))
    best = int(np.argmin(final))
    if args.edge_rule and len(lrs) > 1 and best in (0, len(lrs) - 1):
        ratio = lrs[1] / lrs[0]
        extra = lrs[0] / ratio if best == 0 else lrs[-1] * ratio
        edge = "low" if best == 0 else "high"
        m2, out2 = run([extra])
        train_seconds.append(out2["seconds"])
        if best == 0:
            lrs = [extra] + lrs
            metric = np.concatenate([m2, metric], axis=1)
            for name in raw_tables:
                raw_tables[name] = [np.concatenate(raw_tables[name][::-1], axis=1)]
        else:
            lrs = lrs + [extra]
            metric = np.concatenate([metric, m2], axis=1)
            for name in raw_tables:
                raw_tables[name] = [np.concatenate(raw_tables[name], axis=1)]
        final = _nan_inf(np.mean(metric[iT], axis=-1))
        best = int(np.argmin(final))
    still_at_edge = bool(len(lrs) > 1 and best in (0, len(lrs) - 1))
    chosen = float(lrs[best])

    mean_curve = np.mean(metric[:, best, :], axis=-1)             # (n_ck,)
    m09, mT = float(mean_curve[i09]), float(mean_curve[iT])
    drop = (m09 - mT) / m09 if (np.isfinite(m09) and m09 > 0) else float("nan")
    extension = dict(rule=f"mean selection metric falls by > {EXTENSION_DROP:.0%} between {ck[i09]} and {T}",
                     metric_at_0p9T=_json_float(m09), metric_at_T=_json_float(mT), drop=_json_float(drop),
                     triggered=bool(args.extension_rule and np.isfinite(drop) and drop > EXTENSION_DROP))
    report_updates = T
    # SPEC-QUESTION: "rerun that configuration at 40,000" is read as: the chosen step size only, on the selection seeds,
    # at 2 T updates; the step size is not re-selected; the report phase then trains that learner for 2 T updates.
    if extension["triggered"]:
        T2 = 2 * T
        ck2 = checkpoints(T2)
        out3 = train(stage, gtc.variant, spec, sup, [chosen] * len(sel_seeds), sel_seeds, T2, ck2, args.init, streams,
                     args.kappa)
        train_seconds.append(out3["seconds"])
        m3 = selection_metric(spec, measure(spec, sup, out3["tables"], gtc, mode="selection"))   # (n_ck2, S)
        c3 = np.mean(m3, axis=-1)
        j09 = ck2.index(int(0.9 * T2) // 10 * 10)
        extension.update(updates=T2, checkpoints=ck2, metric_curve=[_json_float(x) for x in c3],
                         per_seed_final=[_json_float(x) for x in m3[-1]],
                         drop_after=_json_float((c3[j09] - c3[-1]) / c3[j09]) if c3[j09] > 0 else None)
        report_updates = T2

    info = dict(
        learner=spec.name, heads=[n for n, _ in spec.heads], variant=gtc.variant, stage=stage, init=args.init,
        kappa=args.kappa, updates=T, checkpoints=ck, sel_seeds=sel_seeds, lrs=[float(x) for x in lrs],
        metric={f"{lr:.6g}": {str(sd): [_json_float(x) for x in metric[:, i, j]] for j, sd in enumerate(sel_seeds)}
                for i, lr in enumerate(lrs)},
        mean_final=[_json_float(x) for x in np.mean(metric[iT], axis=-1)],
        chosen_lr=chosen, chosen_index=best, edge_extended=edge, still_at_edge=still_at_edge,
        extension=extension, report_updates=report_updates, devices=out.get("devices", 1),
        seconds=dict(train=train_seconds, total=time.perf_counter() - t0),
    )
    os.makedirs(args.raw, exist_ok=True)
    np.savez_compressed(os.path.join(args.raw, f"sweep_{stage}_{gtc.variant}_{spec.name}.npz"),
                        lrs=np.asarray(lrs), sel_seeds=np.asarray(sel_seeds), checkpoints=np.asarray(ck),
                        metric=metric, **{f"table_{n}": np.concatenate(v, axis=1).astype(np.float32)
                                          for n, v in raw_tables.items()})
    return info


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------

def bootstrap_mean_ci(x: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED, alpha: float = 0.05) -> np.ndarray:
    """Mean over axis 0 and the 95 % percentile-bootstrap interval of that mean: array (3,) + x.shape[1:]."""
    R = x.shape[0]
    idx = np.random.default_rng(seed).integers(0, R, size=(n, R))
    flat = x.reshape(R, -1)
    boots = np.empty((n, flat.shape[1]))
    for i in range(n):
        boots[i] = np.mean(flat[idx[i]], axis=0)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return np.stack([np.mean(flat, axis=0), lo, hi]).reshape((3,) + x.shape[1:])


def _state_mean(meas: Dict[str, np.ndarray], name: str) -> np.ndarray:
    """Mean over states of a metric, (n_ck, R, H); 'abs_*' metrics average the absolute error per seed."""
    if name.startswith("abs_"):
        return np.mean(np.abs(meas[name[4:]]), axis=-1)
    return np.mean(meas[name], axis=-1)


def chosen_from_sweep(out_dir: str, stage: str, variant: str, learner: str) -> dict:
    path = os.path.join(out_dir, f"sweep_{stage}_{variant}_{learner}.json")
    with open(path) as fh:
        info = json.load(fh)
    return dict(lr=float(info["chosen_lr"]), updates=int(info["report_updates"]),
                flags=dict(edge_extended=info["edge_extended"], still_at_edge=info["still_at_edge"],
                           extended=info["extension"]["triggered"]))


def report_learner(args, spec: LearnerSpec, sup: Support, gtc: GTContext, streams: dict) -> dict:
    stage = args.stage
    ch = chosen_from_sweep(args.out, stage, gtc.variant, spec.name)
    if args.lr is not None:
        ch["lr"] = float(args.lr)
    T = ch["updates"]
    report_updates = getattr(args, "report_updates", None)
    if report_updates is not None:                   # H3 item N: override the report phase's update count
        T = int(report_updates)
    ck = checkpoints(T)
    seeds = list(args.rep_seeds)
    t0 = time.perf_counter()
    out = train(stage, gtc.variant, spec, sup, [ch["lr"]] * len(seeds), seeds, T, ck, args.init, streams, args.kappa)
    t1 = time.perf_counter()
    meas = measure(spec, sup, out["tables"], gtc, mode="full")
    t2 = time.perf_counter()
    # per-seed arrays: (R, n_metrics, H, n_ck, N)
    per_seed = np.stack([np.moveaxis(meas[m], 1, 0) for m in METRICS], axis=1)     # (R, n_ck, H, N) per metric
    per_seed = np.moveaxis(per_seed, 2, 3)                                          # (R, n_metrics, H, n_ck, N)
    agg = bootstrap_mean_ci(per_seed)                                               # (3, n_metrics, H, n_ck, N)
    agg = np.moveaxis(agg, 0, 1).astype(np.float32)                                 # (n_metrics, 3, H, n_ck, N)
    sm = np.stack([np.moveaxis(_state_mean(meas, m), 1, 0) for m in STATE_MEAN_METRICS], axis=1)  # (R, n_sm, n_ck, H)
    agg_sm = np.moveaxis(bootstrap_mean_ci(np.moveaxis(sm, 2, 3)), 0, 1).astype(np.float32)       # (n_sm, 3, H, n_ck)
    os.makedirs(args.raw, exist_ok=True)
    np.savez_compressed(os.path.join(args.raw, f"report_{stage}_{gtc.variant}_{spec.name}.npz"),
                        metrics=np.asarray(METRICS), per_seed=per_seed, seeds=np.asarray(seeds),
                        checkpoints=np.asarray(ck), clipped=out["clipped"],
                        **{f"table_{n}": out["tables"][h].astype(np.float32) for h, (n, _) in enumerate(spec.heads)})
    np.savez_compressed(os.path.join(args.out, f"report_{stage}_{gtc.variant}_{spec.name}.npz"),
                        agg=agg, agg_state_mean=agg_sm, checkpoints=np.asarray(ck, dtype=np.int32))
    sel = selection_metric(spec, meas)[-1]
    meta = dict(
        learner=spec.name, heads=[n for n, _ in spec.heads], head_kinds=[k for _, k in spec.heads],
        variant=gtc.variant, stage=stage, init=args.init, kappa=args.kappa, lr=ch["lr"], updates=T, flags=ch["flags"],
        seeds=seeds, checkpoints=ck, metrics=list(METRICS), agg_axes=["metric", "stat(mean,lo,hi)", "head",
                                                                       "checkpoint", "state"],
        state_mean_metrics=list(STATE_MEAN_METRICS), agg_state_mean_axes=["metric", "stat(mean,lo,hi)", "head",
                                                                           "checkpoint"],
        bootstrap=dict(n=BOOT_N, seed=BOOT_SEED, level=0.95, kind="percentile, mean over seeds"),
        selection_metric_final=dict(mean=_json_float(np.mean(sel)), per_seed=[_json_float(x) for x in sel]),
        clipped_target_mass=dict(zip([n for n, _ in spec.heads], np.mean(out["clipped"], axis=0).tolist())),
        devices=out.get("devices", 1), seconds=dict(train=t1 - t0, measure=t2 - t1),
    )
    if report_updates is not None:                   # recorded only when the option is given (default output unchanged)
        meta["report_updates_override"] = dict(updates=int(report_updates), sweep_updates=int(ch["updates"]))
    with open(os.path.join(args.out, f"report_{stage}_{gtc.variant}_{spec.name}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def run_config(args, sup: Support, gtc: GTContext) -> dict:
    """Everything a reader needs to interpret the outputs (written next to them and printed)."""
    cfg = dict(
        variant=gtc.variant, stage=args.stage, phase=args.phase, supports_all=SUPPORTS, support=sup.describe(),
        n_quantiles=N_QUANT, kappa=args.kappa, c_m=c_m_scale(sup.m), init=args.init, updates=int(args.updates),
        checkpoints=checkpoints(int(args.updates)), sel_seeds=list(args.sel_seeds), rep_seeds=list(args.rep_seeds),
        lr_ranges={n: LR_RANGES[args.stage][n] for n in args.learners} if args.lr_range is None
        else {n: list(args.lr_range) for n in args.learners}, n_lrs=args.n_lrs,
        edge_rule=args.edge_rule, extension_rule=args.extension_rule,
        gt=dict(path_basename=os.path.basename(args.gt), grid_size=int(gtc.z.size), delta=gtc.delta,
                mean=[r.mean for r in gtc.gt_refs], sd=[r.sd for r in gtc.gt_refs],
                q=[r.q for r in gtc.gt_refs], mass_outside_support=gtc.gt_mass_outside_support.tolist(),
                max_mass_outside_support=float(gtc.gt_mass_outside_support.max())),
        host=dict(python=platform.python_version(), numpy=np.__version__),
    )
    return cfg


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=list(SUPPORTS))
    ap.add_argument("--stage", required=True, choices=["tabular", "mlp"])
    ap.add_argument("--phase", required=True, choices=["sweep", "report"])
    ap.add_argument("--gt", required=True, help="gt_<V>.npz written by pdc_toy1d.gt_run")
    ap.add_argument("--out", required=True, help="small output directory (seed aggregates, JSON)")
    ap.add_argument("--raw", required=True, help="large output directory (per-seed arrays)")
    ap.add_argument("--learners", default=",".join(LEARNERS), help="comma-separated subset of " + ",".join(LEARNERS))
    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    ap.add_argument("--n-lrs", type=int, default=N_LRS)
    ap.add_argument("--lr-range", type=float, nargs=2, default=None, help="override the step-size range (all learners)")
    ap.add_argument("--lr", type=float, default=None, help="report phase: override the chosen step size")
    ap.add_argument("--report-updates", type=int, default=None,
                    help="report phase: override the update count (default: the sweep's report_updates)")
    ap.add_argument("--sel-seeds", default=",".join(map(str, SEL_SEEDS)))
    ap.add_argument("--rep-seeds", default=",".join(map(str, REP_SEEDS)))
    ap.add_argument("--init", default="zero", choices=["zero", "random"], help="tabular initialisation")
    ap.add_argument("--kappa", type=float, default=KAPPA, help="quantile Huber threshold (spec: 1)")
    ap.add_argument("--devices", type=int, default=None,
                    help="MLP stage: host CPU devices for JAX (default: the CPUs this process may use)")
    ap.add_argument("--no-edge-rule", dest="edge_rule", action="store_false")
    ap.add_argument("--no-extension-rule", dest="extension_rule", action="store_false")
    a = ap.parse_args(argv)
    a.learners = [x for x in a.learners.split(",") if x]
    for x in a.learners:
        if x not in LEARNERS:
            ap.error(f"unknown learner {x!r}")
    if not a.kappa > 0:
        ap.error("--kappa must be > 0")
    if a.report_updates is not None and (a.report_updates <= 0 or a.report_updates % 10):
        ap.error("--report-updates must be a positive multiple of 10 (checkpoint rule)")
    a.sel_seeds = [int(x) for x in a.sel_seeds.split(",") if x]
    a.rep_seeds = [int(x) for x in a.rep_seeds.split(",") if x]
    if a.stage == "mlp" and a.variant != "C":
        print("run_partA: note: H1 C7 runs the MLP stage on variant C only")
    return a


def _n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def set_host_devices(n: int) -> int:
    """Split the host CPU into ``n`` JAX devices (XLA runs the MLP kernels on one thread per device). Must run before
    JAX is imported; an existing device-count flag in XLA_FLAGS wins."""
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in flags:
        os.environ["XLA_FLAGS"] = (flags + f" --xla_force_host_platform_device_count={int(n)}").strip()
    return int(n)


def main(argv=None):
    np.seterr(over="ignore", invalid="ignore")    # diverged runs (too large a step) give inf / NaN metrics by design
    args = parse_args(argv)
    t0 = time.perf_counter()
    if args.stage == "mlp":
        set_host_devices(args.devices or _n_cpus())
    sup = make_support(args.variant)
    gtc = GTContext(args.variant, args.gt, sup)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)
    cfg = run_config(args, sup, gtc)
    print("run_partA supports (vmin, vmax) per variant:", json.dumps(SUPPORTS))
    print("run_partA support used:", json.dumps(sup.describe()))
    print(f"run_partA GT mass outside the support: max over states {cfg['gt']['max_mass_outside_support']:.3e}; "
          f"c_m = {cfg['c_m']:.6g}; init = {args.init}")
    if args.variant == "G" and cfg["gt"]["max_mass_outside_support"] > 1e-3:
        print("run_partA WARNING: G support leaves more than 1e-3 GT mass outside (R3)")
    with open(os.path.join(args.out, f"config_{args.phase}_{args.stage}_{gtc.variant}.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    streams: dict = {}
    for name in args.learners:
        spec = LEARNERS[name]
        if args.phase == "sweep":
            info = sweep_learner(args, spec, sup, gtc, streams)
            with open(os.path.join(args.out, f"sweep_{args.stage}_{gtc.variant}_{name}.json"), "w") as fh:
                json.dump(info, fh, indent=1)
            print(f"sweep {args.stage} {gtc.variant} {name}: chosen lr {info['chosen_lr']:.4g} "
                  f"(edge {info['edge_extended']}, still at edge {info['still_at_edge']}, extended "
                  f"{info['extension']['triggered']}); final metric per lr "
                  f"{[None if x is None else round(x, 4) for x in info['mean_final']]}; "
                  f"{info['seconds']['total']:.1f} s")
        else:
            meta = report_learner(args, spec, sup, gtc, streams)
            print(f"report {args.stage} {gtc.variant} {name}: lr {meta['lr']:.4g}, {meta['updates']} updates; "
                  f"selection metric {meta['selection_metric_final']['mean']:.4g}; train {meta['seconds']['train']:.1f}"
                  f" s, measure {meta['seconds']['measure']:.1f} s")
    print(f"run_partA done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
