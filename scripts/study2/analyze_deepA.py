"""Verdicts of the H3 Part A deep check (DECISIONS 2026-11-20 19:19; brief p1d-deepA). Laptop; numpy and json only.

Reads the compact outputs of ``python -m pdc_toy1d.deep_partA`` (and two ``run_partA`` report JSONs for item M) and
writes ``deepA_tables.md`` (one table per prediction) and ``deepA_verdicts.json`` (one verdict word per prediction:
supported / refuted / undecided). Each rule is one function below; its docstring quotes the DECISIONS text. All
quantities are state means at the final checkpoint unless the rule names a state.

Usage::

    python scripts/study2/analyze_deepA.py --in DIR --out DIR [--main-tag main] [--n-tag N] [--sens-tag main]
        [--v4-tag main] [--v1-tag main] [--v2 FILE] [--m-r5 FILE] [--m-lower FILE]

Expected in ``--in`` (defaults): deepA_decompose_<main>.json, deepA_decompose_<N>.json, deepA_sensitivity_<sens>.json,
deepA_v1_<v1>.json, deepA_v3_*.json, deepA_v4_per_state_<v4>.json, v2_pytest.txt (pytest output of the Phase 1
suites), m_r5/report_mlp_C_pdc_mseqr_L4.json and m_lower/report_mlp_C_pdc_mseqr_L4.json (item M), and optionally
deepA_m_r5.json / deepA_m_lower.json (per-seed profiles). A missing input makes its verdict "undecided".
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

VSET = ("C", "S", "G", "T")
SUP, REF, UND = "supported", "refuted", "undecided"


# ---------------------------------------------------------------------------------------------------------------------
# Reading helpers
# ---------------------------------------------------------------------------------------------------------------------

def _load(path):
    if path and os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return None


def _key(V, learner, kappa=1.0):
    return f"{V}/{learner}/k{float(kappa):g}"


def _run(dec, V, learner, kappa=1.0):
    if dec is None:
        return None
    r = dec["runs"].get(_key(V, learner, kappa))
    return None if (r is None or "missing" in r) else r


def _num(x):
    return float("nan") if x is None else float(x)


def _sm(r, name, h=0):
    """State mean of a head: e_fp, e_rep, e_rep_cramer -> float; e_sgd, e_tot -> (mean, lo, hi)."""
    v = r["state_mean"][name]
    if name in ("e_sgd", "e_tot"):
        return tuple(_num(v[i][h]) for i in range(3))
    return _num(v[h])


def _lv_sm(r, name, k):
    """State mean of PDC level k (1-based): e_fp_own, e_rep_own, ... -> float; e_tot_own_* -> (mean, lo, hi)."""
    v = r["levels"]["state_mean"][name]
    if name.startswith("e_tot_own"):
        return tuple(_num(v[i][k - 1]) for i in range(3))
    return _num(v[k - 1])


def _f(x, nd=4):
    if x is None or not np.isfinite(x):
        return "—"
    if x != 0.0 and abs(x) < 10 ** (-nd):
        return f"{x:.1e}"
    return f"{x:.{nd}f}"


def _ci(t, nd=4):
    return f"{_f(t[0], nd)} [{_f(t[1], nd)}, {_f(t[2], nd)}]"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _clean(o):
    """JSON-safe copy: non-finite floats become None, tuples and numpy values become lists and Python numbers."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    return o


def _combine(parts):
    """Refuted if any part is refuted; supported if all are supported; otherwise undecided."""
    if any(p == REF for p in parts):
        return REF
    if parts and all(p == SUP for p in parts):
        return SUP
    return UND


def _missing(what):
    return dict(verdict=UND, reason=f"missing input: {what}"), [f"Missing input: {what}.", ""]


# ---------------------------------------------------------------------------------------------------------------------
# Item D
# ---------------------------------------------------------------------------------------------------------------------

def rule_pd1(dec):
    """P-D1 QR at κ = 1: e_fp ≥ 0.8 × e_tot in each of C, S, G, T (the floor is a property of the loss's FP, not of
    SGD or budget). Refuted if e_fp < 0.5 × e_tot in any; else undecided. QR at κ = 0.01: e_fp ≤ 0.02 in C and S
    (refuted if > 0.05)."""
    rows, ratios, small = [], {}, {}
    for V in VSET:
        r1, r0 = _run(dec, V, "qr", 1.0), _run(dec, V, "qr", 0.01)
        if r1 is None:
            return _missing(f"decompose {V}/qr/k1")
        ef, et = _sm(r1, "e_fp"), _sm(r1, "e_tot")[0]
        ratios[V] = ef / et if et > 0 else float("nan")
        ef0 = _sm(r0, "e_fp") if r0 is not None else float("nan")
        if V in ("C", "S"):
            if r0 is None:
                return _missing(f"decompose {V}/qr/k0.01")
            small[V] = ef0
        rows.append([V, _f(ef), _f(et), _f(ratios[V], 3), _f(ef0)])
    a = REF if any(x < 0.5 for x in ratios.values()) else (SUP if all(x >= 0.8 for x in ratios.values()) else UND)
    b = REF if any(x > 0.05 for x in small.values()) else (SUP if all(x <= 0.02 for x in small.values()) else UND)
    verdict = _combine([a, b])
    lines = _table(["variant", "QR κ = 1: e_fp", "e_tot", "e_fp / e_tot", "QR κ = 0.01: e_fp"], rows)
    lines += ["", f"κ = 1 part: {a}; κ = 0.01 part: {b}.", ""]
    return dict(verdict=verdict, kappa1=a, kappa001=b, ratio=ratios, e_fp_k001=small), lines


def rule_pd2(dec):
    """P-D2 C51: e_fp ≤ 0.5 × e_tot in C and S (its error is mostly optimisation noise, not projection bias).
    Refuted if e_fp ≥ 0.8 × e_tot in either; else undecided."""
    rows, ratios = [], {}
    for V in ("C", "S"):
        r = _run(dec, V, "c51")
        if r is None:
            return _missing(f"decompose {V}/c51/k1")
        ef, et = _sm(r, "e_fp"), _sm(r, "e_tot")[0]
        ratios[V] = ef / et if et > 0 else float("nan")
        rows.append([V, _f(ef), _f(et), _f(ratios[V], 3), _f(_sm(r, "e_rep"))])
    v = REF if any(x >= 0.8 for x in ratios.values()) else (SUP if all(x <= 0.5 for x in ratios.values()) else UND)
    lines = _table(["variant", "C51 e_fp", "e_tot", "e_fp / e_tot", "e_rep (nearest atom)"], rows) + [""]
    return dict(verdict=v, ratio=ratios), lines


def rule_pd3(dec):
    """P-D3 preconditioned C51: same FP as C51 (code check: max |Δp| ≤ 1e-9); its larger error is optimisation
    noise: e_sgd(pc51) > e_sgd(c51) with disjoint 95 % intervals in ≥ 3 of C, S, G, T. Refuted if pc51's point
    estimate is higher in ≤ 1 of 4; else undecided."""
    rows, n_disjoint, n_higher, code_ok = [], 0, 0, True
    for V in VSET:
        rc, rp = _run(dec, V, "c51"), _run(dec, V, "pc51")
        if rc is None or rp is None:
            return _missing(f"decompose {V}/c51 or {V}/pc51")
        sc, sp = _sm(rc, "e_sgd"), _sm(rp, "e_sgd")
        higher = sp[0] > sc[0]
        disjoint = sp[1] > sc[2]
        n_higher += int(higher)
        n_disjoint += int(higher and disjoint)
        dp = _num(rp["fp"].get("pc51_vs_c51_max_abs_dp"))
        res = _num(rp["fp"]["residual_solved"][0])
        ok = (dp <= 1e-9) and (res <= 1e-9)
        code_ok &= ok
        rows.append([V, _ci(sc), _ci(sp), "yes" if (higher and disjoint) else "no", _f(dp, 12), f"{res:.1e}",
                     "pass" if ok else "FAIL"])
    if not code_ok or n_higher <= 1:
        v = REF
    elif n_disjoint >= 3:
        v = SUP
    else:
        v = UND
    lines = _table(["variant", "C51 e_sgd", "pc51 e_sgd", "pc51 higher, disjoint", "max |Δp| FP",
                    "pc51 residual (solved)", "code check"], rows)
    lines += ["", f"Disjoint and higher in {n_disjoint} of 4; point estimate higher in {n_higher} of 4.", ""]
    return dict(verdict=v, n_disjoint_higher=n_disjoint, n_point_higher=n_higher, code_check=bool(code_ok)), lines


def rule_pd4(dec):
    """P-D4 HL-Gauss: e_fp within [0.8, 1.2] × e_tot in each of C, S, G, T (its shape error is structural: one-step
    targets). Refuted if e_fp < 0.6 × e_tot in any; else undecided."""
    rows, ratios = [], {}
    for V in VSET:
        r = _run(dec, V, "hlgauss")
        if r is None:
            return _missing(f"decompose {V}/hlgauss/k1")
        ef, et = _sm(r, "e_fp"), _sm(r, "e_tot")[0]
        ratios[V] = ef / et if et > 0 else float("nan")
        rows.append([V, _f(ef), _f(et), _f(ratios[V], 3), _f(_sm(r, "e_rep"))])
    if any(x < 0.6 for x in ratios.values()):
        v = REF
    elif all(0.8 <= x <= 1.2 for x in ratios.values()):
        v = SUP
    else:
        v = UND
    lines = _table(["variant", "HL-Gauss e_fp", "e_tot", "e_fp / e_tot", "e_rep (nearest bin centre)"], rows) + [""]
    return dict(verdict=v, ratio=ratios), lines


def rule_pd5(dec):
    """P-D5 C51 levels at the coin state (C, s = 10, PDC HL+C51 L8, every level): own-target e_fp ≤ 0.03 (one atom
    spacing) and e_sgd ≥ 0.06 (the certified ≈ 0.1 floor is optimisation noise). Refuted if e_fp ≥ 0.06 for any
    level."""
    r = _run(dec, "C", "pdc_hlc51_L8")
    if r is None:
        return _missing("decompose C/pdc_hlc51_L8/k1")
    s = 10
    rows, efs, ess = [], [], []
    for k in range(1, 9):
        ef = _num(r["levels"]["per_state"]["e_fp_own"][k - 1][s])
        es = _num(r["per_state"]["e_sgd"][0][k][s])
        lo, hi = _num(r["per_state"]["e_sgd"][1][k][s]), _num(r["per_state"]["e_sgd"][2][k][s])
        et = _num(r["levels"]["per_state"]["e_tot_own_true"][k - 1][s])
        efs.append(ef)
        ess.append(es)
        rows.append([f"L{k}", _f(ef), _ci((es, lo, hi)), _f(et), _f(_num(r["levels"]["per_state"]["e_rep_own"][k - 1][s]))])
    if any(x >= 0.06 for x in efs):
        v = REF
    elif all(x <= 0.03 for x in efs) and all(x >= 0.06 for x in ess):
        v = SUP
    else:
        v = UND
    lines = _table(["level", "own-target e_fp (s = 10)", "e_sgd (s = 10)", "own-target e_tot, true V (s = 10)",
                    "own-target e_rep"], rows) + [""]
    return dict(verdict=v, e_fp_own=efs, e_sgd=ess), lines


def rule_pd6(dec):
    """P-D6 κ = 1 QR levels (PDC MSE+QR L8): own-target e_fp increases L1 < L4 < L8 in each of C, S, G, T (the growth
    with k is a FP property). Refuted if not increasing in ≥ 2 variants; else undecided."""
    rows, inc = [], {}
    for V in VSET:
        r = _run(dec, V, "pdc_mseqr_L8")
        if r is None:
            return _missing(f"decompose {V}/pdc_mseqr_L8/k1")
        e1, e4, e8 = (_lv_sm(r, "e_fp_own", k) for k in (1, 4, 8))
        inc[V] = bool(e1 < e4 < e8)
        rows.append([V, _f(e1), _f(e4), _f(e8), "yes" if inc[V] else "no"])
    n_not = sum(1 for x in inc.values() if not x)
    v = REF if n_not >= 2 else (SUP if n_not == 0 else UND)
    lines = _table(["variant", "own e_fp L1", "own e_fp L4", "own e_fp L8", "increasing"], rows) + [""]
    return dict(verdict=v, increasing=inc), lines


# ---------------------------------------------------------------------------------------------------------------------
# Items N, S, M
# ---------------------------------------------------------------------------------------------------------------------

def _mean_sgd(r):
    """State-mean e_sgd of a learner: the base head, or for a PDC learner the mean over its heads."""
    m = r["state_mean"]["e_sgd"][0]
    return float(np.mean([_num(x) for x in m]))


def rule_pn1(dec, dec_n):
    """P-N1: state-mean e_sgd falls by a factor in [1.5, 2.7] (constant-step noise scales with √α; √4 = 2) for each
    learner, and the C51 levels' own-target W1 at s = 10 falls by ≥ 1.5. Refuted if the factor is < 1.2 for any
    learner; else undecided. (Variant C, tabular, seeds 100–109: C51, PDC HL+C51 L8 and QR κ = 0.01 at step size α/4
    for 4 × the reported updates.) Coded reading: a PDC learner's e_sgd is the mean over its heads; the s = 10
    condition must hold for each of the 8 levels (own target with the true V, the registered definition)."""
    if dec_n is None:
        return _missing("decompose tag N")
    rows, factors, lvl = [], {}, []
    for learner, kappa in (("c51", 1.0), ("pdc_hlc51_L8", 1.0), ("qr", 0.01)):
        a, b = _run(dec, "C", learner, kappa), _run(dec_n, "C", learner, kappa)
        if a is None or b is None:
            return _missing(f"C/{learner}/k{kappa:g} (main or N)")
        ea, eb = _mean_sgd(a), _mean_sgd(b)
        factors[learner] = ea / eb if eb > 0 else float("nan")
        rows.append([f"{learner} (κ {kappa:g})", _f(ea), _f(eb), _f(factors[learner], 3)])
    a, b = _run(dec, "C", "pdc_hlc51_L8"), _run(dec_n, "C", "pdc_hlc51_L8")
    for k in range(1, 9):
        wa = _num(a["levels"]["per_state"]["e_tot_own_true"][k - 1][10])
        wb = _num(b["levels"]["per_state"]["e_tot_own_true"][k - 1][10])
        lvl.append(wa / wb if wb > 0 else float("nan"))
        rows.append([f"PDC HL+C51 L8, level {k}: own-target W1 at s = 10", _f(wa), _f(wb), _f(lvl[-1], 3)])
    if any(f < 1.2 for f in factors.values()):
        v = REF
    elif all(1.5 <= f <= 2.7 for f in factors.values()) and all(x >= 1.5 for x in lvl):
        v = SUP
    else:
        v = UND
    lines = _table(["quantity", "registered step size (main)", "α/4, 4 × updates (N)", "factor"], rows) + [""]
    return dict(verdict=v, factors=factors, level_factors_s10=lvl), lines


def rule_ps1(sens):
    """P-S1: QR's e_fp at κ = 1 exceeds its e_fp at κ = 0.01 for every variant and M, and the κ effect is larger than
    the M effect (32 against 200) in C, S and G. Refuted if either fails in ≥ 2 variants. Coded reading: κ effect =
    min over M of [e_fp(κ = 1, M) − e_fp(κ = 0.01, M)]; M effect = max over κ ∈ {1, 0.1, 0.01} of
    |e_fp(κ, 32) − e_fp(κ, 200)| (state means)."""
    if sens is None:
        return _missing("sensitivity")
    rows, c1_fail, c2_fail = [], [], []
    for V in VSET:
        if V not in sens["variants"]:
            return _missing(f"sensitivity {V}")
        e = {}
        for row in sens["variants"][V]:
            if row["learner"] == "qr":
                e[(row["M"], float(row["kappa"]))] = _num(row["state_mean"]["e_fp"][0])
        try:
            c1 = all(e[(M, 1.0)] > e[(M, 0.01)] for M in (32, 200))
            keff = min(e[(M, 1.0)] - e[(M, 0.01)] for M in (32, 200))
            meff = max(abs(e[(32, k)] - e[(200, k)]) for k in (1.0, 0.1, 0.01))
        except KeyError as exc:
            return _missing(f"sensitivity {V} QR config {exc}")
        c2 = keff > meff
        if not c1:
            c1_fail.append(V)
        if V in ("C", "S", "G") and not c2:
            c2_fail.append(V)
        for M in (32, 200):
            rows.append([V, M, _f(e[(M, 1.0)]), _f(e[(M, 0.1)]), _f(e[(M, 0.01)]), _f(keff), _f(meff),
                         "yes" if c1 else "no", ("yes" if c2 else "no") if V != "T" else "n/a"])
    if len(c1_fail) >= 2 or len(c2_fail) >= 2:
        v = REF
    elif not c1_fail and not c2_fail:
        v = SUP
    else:
        v = UND
    lines = _table(["variant", "M", "e_fp κ = 1", "κ = 0.1", "κ = 0.01", "κ effect", "M effect", "κ = 1 > κ = 0.01",
                    "κ effect > M effect"], rows) + [""]
    return dict(verdict=v, kappa_order_fails=c1_fail, kappa_vs_M_fails=c2_fail), lines


def wilson(k, n, z=1.959964):
    """95 % Wilson score interval of k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rule_pm1(m_r5, m_lower, prof_r5=None, prof_lower=None):
    """P-M1: at R5 the share of seeds with selection metric > 0.05 is ≥ 0.2 with a 95 % Wilson interval above 0; at
    the lower neighbour ≤ 0.05. (PDC MSE+QR L4, κ = 0.01, variant C, MLP: seeds 100–139 at the R5 step size (1.55e-3)
    and at its lower neighbour. Failing seeds are described by head and state.) DECISIONS states no separate
    refutation rule; coded reading: supported if both parts hold, refuted if either fails."""
    if m_r5 is None or m_lower is None:
        return _missing("item M report JSONs")
    rows, res = [], {}
    for name, meta in (("R5", m_r5), ("lower neighbour", m_lower)):
        # a seed whose metric is not finite (stored as null: a diverged run) counts as a seed above 0.05
        x = np.array([np.inf if v is None else float(v) for v in meta["selection_metric_final"]["per_seed"]])
        n, k = int(x.size), int(np.sum(~(x <= 0.05)))
        lo, hi = wilson(k, n)
        res[name] = dict(n=n, k=k, share=k / n if n else float("nan"), wilson=(lo, hi), lr=meta.get("lr"))
        rows.append([name, f"{meta.get('lr')}", n, k, _f(k / n if n else float("nan"), 3), f"[{_f(lo, 3)}, {_f(hi, 3)}]"])
    a = res["R5"]["share"] >= 0.2 and res["R5"]["wilson"][0] > 0.0
    b = res["lower neighbour"]["share"] <= 0.05
    v = SUP if (a and b) else REF
    lines = _table(["step size", "lr", "seeds", "seeds with metric > 0.05", "share", "95 % Wilson interval"], rows)
    lines.append("")
    for name, prof in (("R5", prof_r5), ("lower neighbour", prof_lower)):
        if prof is None:
            continue
        bad = [p for p in prof["per_seed"] if p["selection_metric"] is not None and p["selection_metric"] > 0.05]
        lines.append(f"Failing seeds at {name} (selection metric > 0.05): {len(bad)}.")
        for p in bad:
            worst = max(p["heads"], key=lambda h: -1.0 if h["state_mean"] is None else h["state_mean"])
            lines.append(f"- seed {p['seed']}: metric {_f(p['selection_metric'])}; worst head {worst['head']} "
                         f"({worst['component']} state mean {_f(worst['state_mean'])}, worst state "
                         f"{worst['worst_state']} at {_f(worst['worst_value'])})")
        lines.append("")
    return dict(verdict=v, r5_part=bool(a), lower_part=bool(b), detail=res), lines


# ---------------------------------------------------------------------------------------------------------------------
# Item V
# ---------------------------------------------------------------------------------------------------------------------

def rule_v1(v1):
    """V1: independent recomputation (new numpy code, not pdc_wdist or the run_partA measurement) of every stored
    final-checkpoint W1 (variant × learner × head × state × seed) from the stored tables; pass if max |Δ| ≤ 1e-3."""
    if v1 is None:
        return _missing("deepA_v1")
    mx = v1.get("max_abs_delta")
    v = UND if (mx is None or v1.get("n_missing", 0) > 0) else (SUP if mx <= 1e-3 else REF)
    lines = [f"Entries checked: {v1['n_checked']}; max |Δ| = {_f(_num(mx), 6)}; entries with |Δ| > 1e-3: "
             f"{v1['n_over_tol']}; NaN mismatches: {v1.get('nan_mismatch')}; missing runs: {v1.get('n_missing')}.", ""]
    return dict(verdict=v, max_abs_delta=mx, n_over_tol=v1["n_over_tol"]), lines


def rule_v2(text):
    """V2: Phase 1 test suites (tests/p1d/test_chain_gt.py, test_heads_learn.py, test_wdist.py) pass on Babel (the
    audit did not re-run them). Coded reading: the last line of the pytest output (its summary) has "passed" and
    no "failed" or "error"."""
    if text is None:
        return _missing("v2_pytest.txt")
    tail = [ln for ln in text.strip().splitlines() if ln.strip()][-1:]
    low = " ".join(tail).lower()
    if "failed" in low or "error" in low:
        v = REF
    elif "passed" in low:
        v = SUP
    else:
        v = UND
    return dict(verdict=v, summary=tail), ["pytest summary: `" + " / ".join(tail) + "`", ""]


def rule_v3(v3s):
    """V3: rerun the report phase of (C, c51) and (G, pdc_mseqr_L8) at the registered settings; tables
    bit-identical to the stored ones."""
    if not v3s:
        return _missing("deepA_v3_*.json")
    rows = [[d["tag"], d["n_tables"], "yes" if d["tables_identical"] else "NO", "yes" if d["all_identical"] else "no"]
            for d in v3s]
    v = SUP if (len(v3s) >= 2 and all(d["tables_identical"] for d in v3s)) else (
        REF if any(not d["tables_identical"] for d in v3s) else UND)
    lines = _table(["comparison", "table arrays", "tables bit-identical", "every array bit-identical"], rows) + [""]
    return dict(verdict=v, compared=[d["tag"] for d in v3s]), lines


def _v4_get(v4, V, learner, kappa=1.0):
    r = v4["runs"].get(_key(V, learner, kappa)) if v4 else None
    return None if (r is None or "missing" in r) else r


def _range_check(name, values, lo, hi, prec):
    vmin, vmax = float(np.min(values)), float(np.max(values))
    ok = abs(vmin - lo) <= prec + 1e-12 and abs(vmax - hi) <= prec + 1e-12
    return dict(claim=name, computed=f"{_f(vmin)}–{_f(vmax)}", stated=f"{lo:g}–{hi:g}", precision=prec, ok=bool(ok))


def v4_claims(v4):
    """The per-state statements of report 00 §6.3 (A4) and §6.4 (A2 table; A1 per state, read from the colour scale),
    each with its stated precision (half a unit of the last stated digit; 0.02 absolute for "about")."""
    out = []
    for V, stated in (("C", 0.0000), ("S", 0.0008), ("G", 0.0003), ("T", 0.0015)):
        r = _v4_get(v4, V, "mse")
        if r is None:
            out.append(dict(claim=f"A4 {V}: max over states |W1 − MAD|", ok=None, computed="missing"))
            continue
        val = float(np.max(np.abs(np.array(r["A4_diff"][0], dtype=float))))
        out.append(dict(claim=f"A4 {V}: max over states |W1 − MAD| (§6.3)", computed=_f(val), stated=f"{stated:.4f}",
                        precision=0.00005, ok=bool(abs(val - stated) <= 0.00005 + 1e-12)))
    gamma, coin = 0.9, 10
    groups = [("A2 C: HL-Gauss + C51 levels, L4 and L8", [("pdc_hlc51_L4", 1.0), ("pdc_hlc51_L8", 1.0)],
               (0.345, 0.346, 0.0005), (0.098, 0.099, 0.0005), {10}),
              ("A2 C: MSE + QR levels, κ = 0.01, L4", [("pdc_mseqr_L4", 0.01)], (0.348, 0.348, 0.0005),
               (0.017, 0.028, 0.0005), None),
              ("A2 C: MSE + QR levels, κ = 0.01, L8", [("pdc_mseqr_L8", 0.01)], (0.346, 0.349, 0.0005),
               (0.029, 0.044, 0.0005), None),
              ("A2 C: MSE + QR levels, κ = 1, L4 and L8", [("pdc_mseqr_L4", 1.0), ("pdc_mseqr_L8", 1.0)],
               (0.329, 0.341, 0.0005), (0.39, 0.62, 0.005), {8, 9, 10})]
    for name, runs, s0, dev, states in groups:
        s0v, devv, argm = [], [], []
        for learner, kappa in runs:
            r = _v4_get(v4, "C", learner, kappa)
            if r is None:
                break
            w = np.array(r["A2_w1"][0], dtype=float)                       # (L, N) seed means
            pred = np.array([[gamma ** (coin - s) if s <= coin - k else 0.0 for s in range(w.shape[1])]
                             for k in range(1, w.shape[0] + 1)])
            dv = np.abs(w - pred)
            s0v += list(w[:, 0])
            devv += list(dv.max(axis=1))
            argm += [int(i) for i in dv.argmax(axis=1)]
        else:
            out.append(_range_check(f"{name}: W1 at s = 0 (§6.4)", s0v, *s0))
            out.append(_range_check(f"{name}: largest deviation from γ^(10 − s) (§6.4)", devv, *dev))
            if states is not None:
                out.append(dict(claim=f"{name}: state of the largest deviation (§6.4)", computed=str(sorted(set(argm))),
                                stated=str(sorted(states)), precision=0, ok=bool(set(argm) <= states)))
            continue
        out.append(dict(claim=name, ok=None, computed="missing"))
    r = _v4_get(v4, "C", "pdc_hlc51_L8")
    if r is None:
        out.append(dict(claim="A1 C per state (HL+C51 L8)", ok=None, computed="missing"))
    else:
        a1 = np.array(r["A1_own_true"][0], dtype=float)                    # (8, N)
        parts = {"below about 0.02 left of s = 10 − k": [], "about 0.06 on s = 10 − k": [],
                 "about 0.04 between s = 10 − k and the coin": [], "about 0.1 at the coin state s = 10": []}
        for k in range(1, 9):
            d = coin - k
            for s in range(0, coin + 1):
                v = a1[k - 1, s]
                if s < d:
                    parts["below about 0.02 left of s = 10 − k"].append((k, s, v, v <= 0.04))
                elif s == d:
                    parts["about 0.06 on s = 10 − k"].append((k, s, v, abs(v - 0.06) <= 0.02))
                elif s < coin:
                    parts["about 0.04 between s = 10 − k and the coin"].append((k, s, v, abs(v - 0.04) <= 0.02))
                else:
                    parts["about 0.1 at the coin state s = 10"].append((k, s, v, abs(v - 0.1) <= 0.02))
        for name, ent in parts.items():
            vals = [e[2] for e in ent]
            bad = [f"L{k} s{s} {_f(v, 3)}" for k, s, v, ok in ent if not ok]
            out.append(dict(claim=f"A1 C, HL+C51 L8 own target (true V): {name} (§6.4)",
                            computed=f"{_f(min(vals), 3)}–{_f(max(vals), 3)}" + (f"; off: {', '.join(bad)}" if bad else ""),
                            stated=name, precision=0.02, ok=not bad))
    return out


def v4_state_mean_claims(v4):
    """Informational: the A1 state-mean statements of §6.4 (not part of the V4 verdict, which covers per-state
    statements)."""
    out = []
    sets = [("C51 and κ = 0.01 QR levels in C and S", ("C", "S"), 0.011, 0.03, 0.0005, 0.005),
            ("the same in G", ("G",), 0.02, 0.09, 0.005, 0.005), ("the same in T", ("T",), 0.19, 0.29, 0.005, 0.005)]
    runs = [("pdc_hlc51_L4", 1.0), ("pdc_hlc51_L8", 1.0), ("pdc_mseqr_L4", 0.01), ("pdc_mseqr_L8", 0.01)]
    for name, vs, lo, hi, plo, phi in sets:
        vals = []
        for V in vs:
            for learner, kappa in runs:
                r = _v4_get(v4, V, learner, kappa)
                if r is not None:
                    vals += list(np.mean(np.array(r["A1_own_true"][0], dtype=float), axis=1))
        if not vals:
            continue
        vmin, vmax = min(vals), max(vals)
        out.append(dict(claim=f"A1 state means, {name}", computed=f"{_f(vmin)}–{_f(vmax)}", stated=f"{lo:g}–{hi:g}",
                        ok=bool(abs(vmin - lo) <= plo + 1e-12 and abs(vmax - hi) <= phi + 1e-12)))
    for learner in ("pdc_mseqr_L4", "pdc_mseqr_L8"):
        r = _v4_get(v4, "C", learner, 1.0)
        if r is not None:
            m = np.mean(np.array(r["A1_own_true"][0], dtype=float), axis=1)
            out.append(dict(claim=f"A1 state means, κ = 1 QR levels, C ({learner}): 0.037 at L1, 0.126 at L4",
                            computed=f"{_f(m[0], 3)} at L1, {_f(m[3], 3)} at L4", stated="0.037, 0.126",
                            ok=bool(abs(m[0] - 0.037) <= 0.0005 + 1e-12 and abs(m[3] - 0.126) <= 0.0005 + 1e-12)))
    return out


def rule_v4(v4):
    """V4: exact per-state tables for A1, A2, A4 (the audit read these from figures and state means); every certified
    per-state statement is checked against them, and any statement off by more than its own stated precision (or
    0.02 absolute where none is stated) is listed and corrected in report 00. Coded reading: supported if every
    per-state statement holds, refuted if any is off, undecided if a table is missing."""
    if v4 is None:
        return _missing("deepA_v4_per_state")
    claims = v4_claims(v4)
    info = v4_state_mean_claims(v4)
    if any(c["ok"] is False for c in claims):
        v = REF
    elif all(c["ok"] is True for c in claims):
        v = SUP
    else:
        v = UND
    rows = [[c["claim"], c.get("stated", ""), c["computed"], c.get("precision", ""),
             {True: "ok", False: "OFF", None: "missing"}[c["ok"]]] for c in claims]
    lines = _table(["statement", "stated", "computed", "precision", "check"], rows)
    lines += ["", "Informational (state means, not part of the V4 verdict):", ""]
    lines += _table(["statement", "stated", "computed", "check"],
                    [[c["claim"], c["stated"], c["computed"], "ok" if c["ok"] else "OFF"] for c in info])
    lines.append("")
    return dict(verdict=v, off=[c["claim"] for c in claims if c["ok"] is False],
                state_mean_off=[c["claim"] for c in info if not c["ok"]]), lines


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def residual_lines(dec):
    """FP residuals above tolerance (a correctness gate for every item-D verdict)."""
    if dec is None:
        return [], 0
    bad = [(k, r["fp"]) for k, r in dec["runs"].items() if "fp" in r and not r["fp"]["ok"]]
    lines = [f"Fixed points above their residual tolerance: {len(bad)}."]
    for k, f in bad:
        lines.append(f"- {k}: residual {f['residual']}, solved {f['residual_solved']}, tolerance {f['tolerance']}")
    return lines + [""], len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--main-tag", default="main")
    ap.add_argument("--n-tag", default="N")
    ap.add_argument("--sens-tag", default="main")
    ap.add_argument("--v1-tag", default="main")
    ap.add_argument("--v4-tag", default="main")
    ap.add_argument("--v2", default=None)
    ap.add_argument("--m-r5", default=None)
    ap.add_argument("--m-lower", default=None)
    a = ap.parse_args(argv)
    p = lambda *x: os.path.join(a.inp, *x)                                    # noqa: E731
    dec = _load(p(f"deepA_decompose_{a.main_tag}.json"))
    dec_n = _load(p(f"deepA_decompose_{a.n_tag}.json"))
    sens = _load(p(f"deepA_sensitivity_{a.sens_tag}.json"))
    v1 = _load(p(f"deepA_v1_{a.v1_tag}.json"))
    v4 = _load(p(f"deepA_v4_per_state_{a.v4_tag}.json"))
    v3s = [_load(p(f)) for f in sorted(os.listdir(a.inp)) if f.startswith("deepA_v3_") and f.endswith(".json")]
    v2path = a.v2 or p("v2_pytest.txt")
    v2 = open(v2path).read() if os.path.exists(v2path) else None
    m_r5 = _load(a.m_r5 or p("m_r5", "report_mlp_C_pdc_mseqr_L4.json"))
    m_lo = _load(a.m_lower or p("m_lower", "report_mlp_C_pdc_mseqr_L4.json"))
    prof_r5, prof_lo = _load(p("deepA_m_r5.json")), _load(p("deepA_m_lower.json"))

    res_lines, n_bad = residual_lines(dec)
    rules = [
        ("P-D1", "QR fixed point versus total error", lambda: rule_pd1(dec)),
        ("P-D2", "C51 fixed point versus total error", lambda: rule_pd2(dec)),
        ("P-D3", "preconditioned C51: same fixed point, larger optimisation noise", lambda: rule_pd3(dec)),
        ("P-D4", "HL-Gauss fixed point versus total error", lambda: rule_pd4(dec)),
        ("P-D5", "C51 levels at the coin state", lambda: rule_pd5(dec)),
        ("P-D6", "κ = 1 QR levels: own-target e_fp grows with k", lambda: rule_pd6(dec)),
        ("P-N1", "step-size test of the noise floor", lambda: rule_pn1(dec, dec_n)),
        ("P-S1", "QR: κ against M", lambda: rule_ps1(sens)),
        ("P-M1", "MLP bimodality", lambda: rule_pm1(m_r5, m_lo, prof_r5, prof_lo)),
        ("V1", "independent W1 recomputation", lambda: rule_v1(v1)),
        ("V2", "Phase 1 test suites", lambda: rule_v2(v2)),
        ("V3", "report-phase rerun is bit-identical", lambda: rule_v3(v3s)),
        ("V4", "per-state statements of report 00", lambda: rule_v4(v4)),
    ]
    verdicts, md = {}, ["# H3 Part A deep check — tables and verdicts", "",
                        "Rules: DECISIONS 2026-11-20 19:19 (quoted in scripts/study2/analyze_deepA.py). State means at "
                        "the final checkpoint unless a state is named. Brackets: 95 % percentile bootstrap interval "
                        "over seeds.", ""] + res_lines
    for pid, title, fn in rules:
        try:
            det, lines = fn()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            det, lines = dict(verdict=UND, reason=f"error reading inputs: {exc!r}"), [f"Error: {exc!r}", ""]
        if pid.startswith("P-D") and n_bad:
            det["note"] = f"{n_bad} fixed points above tolerance (see the top of deepA_tables.md)"
        verdicts[pid] = det
        md += [f"## {pid} — {title}: **{det['verdict']}**", ""] + lines
    md += ["## Summary", ""] + _table(["prediction", "verdict"], [[k, v["verdict"]] for k, v in verdicts.items()])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "deepA_tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "deepA_verdicts.json"), "w") as fh:
        json.dump(_clean(verdicts), fh, indent=1)
    for k, v in verdicts.items():
        print(f"{k}: {v['verdict']}")


if __name__ == "__main__":
    main()
