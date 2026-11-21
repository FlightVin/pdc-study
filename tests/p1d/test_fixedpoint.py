"""Tests for pdc_toy1d.fixedpoint, pdc_toy1d.deep_partA and the run_partA --report-updates option (brief p1d-deepA;
DECISIONS 2026-11-20 19:19).

Run on the cluster only:
``env CUDA_VISIBLE_DEVICES= PYTHONPATH=src <venv2 python> -m pytest -q tests/p1d/test_fixedpoint.py``.
"""
import functools
import json
import os

import numpy as np
import pytest

from pdc_wdist import w1 as wdist_w1
from pdc_toy1d import gt as G
from pdc_toy1d.chain import make_variant, outcomes, true_values
from pdc_toy1d.deep_partA import head_points, ksuffix, w1_indep
from pdc_toy1d.fixedpoint import (
    ITER_TOL,
    RewardNoise,
    expected_directions,
    expected_projection_weights,
    fixed_point,
    noise_call_check,
    quantile_law,
)
from pdc_toy1d.heads import (
    KAPPA,
    LEARNERS,
    N_ATOMS,
    N_QUANT,
    c51_index_weights,
    hl_encode,
    make_support,
    project_np,
    qr_grad_np,
    quantile_taus,
)
from pdc_toy1d.run_partA import METRICS, GTContext, LawRef, measure, pred_law

N = 20


@functools.lru_cache(maxsize=None)
def fp_of(name: str, variant: str, kappa: float = KAPPA, M: int = N_QUANT):
    return fixed_point(LEARNERS[name], make_support(variant), variant, M=M, kappa=kappa)


@pytest.fixture(scope="module")
def gt_C(tmp_path_factory):
    """The GT of variant C written by gt_run (small Monte Carlo check; the laws do not depend on it)."""
    from pdc_toy1d import gt_run
    d = str(tmp_path_factory.mktemp("gt"))
    gt_run.run("C", d, n_episodes=200, seed=0)
    return d


# ---------------------------------------------------------------------------------------------------------------------
# Variant D: the fixed point is the GT up to the representation
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(LEARNERS))
def test_D_every_head_fp_is_the_gt_up_to_its_representation(name):
    """Every return is 0; 0 is a C51 atom and a reachable quantile value, so value, C51 and quantile heads hold the GT
    exactly at the FP (W1 <= 1e-9). An HL-Gauss head holds the encoding of 0 (its sigma floor)."""
    sup = make_support("D")
    spec = LEARNERS[name]
    fp = fp_of(name, "D")
    assert fp.ok, fp.summary()
    delta0 = LawRef(np.array([0.0]), np.array([1.0]))
    enc0 = hl_encode(sup, np.array([0.0]))[0][0]
    for h, (head, kind) in enumerate(spec.heads):
        atoms, cum = pred_law(kind, sup, fp.tables[h][0])
        w = delta0.compare(atoms, cum)["w1"]
        if kind == "hl":
            np.testing.assert_allclose(fp.laws[h], np.broadcast_to(enc0, fp.laws[h].shape), rtol=0, atol=1e-12)
            np.testing.assert_allclose(w, np.sum(enc0 * np.abs(sup.centres)), rtol=0, atol=1e-12)
        else:
            assert np.max(w) <= 1e-9, (name, head, float(np.max(w)))


# ---------------------------------------------------------------------------------------------------------------------
# Variant C: exact checks
# ---------------------------------------------------------------------------------------------------------------------

def test_C_value_fp_is_the_true_value_and_the_mse_direction_vanishes():
    sup = make_support("C")
    fp = fp_of("mse", "C")
    np.testing.assert_array_equal(fp.laws[0], true_values("C"))
    d = expected_directions(LEARNERS["mse"], sup, fp.tables, "C")[0]
    assert np.max(np.abs(d)) <= 1e-12


def test_C_c51_fp_is_the_expected_projected_target():
    """p(s) = sum_o prob_o Pi(r_o + disc_o Z(s')), recomputed here from chain.outcomes and project_np, to 1e-12; and
    the averaged update direction of the learner's own code vanishes to 1e-12."""
    p = make_variant("C")
    sup = make_support("C")
    fp = fp_of("c51", "C")
    P = fp.laws[0]
    worst = 0.0
    for s in range(N):
        q = np.zeros(sup.m)
        for prob, rew, nxt, done in outcomes(p, s):
            disc = 0.0 if done else p.gamma
            q += prob * project_np(sup, rew + disc * sup.z, P[min(nxt, N - 1)])[0]
        worst = max(worst, float(np.max(np.abs(P[s] - q))))
    assert worst <= 1e-12
    d = expected_directions(LEARNERS["c51"], sup, fp.tables, "C")[0]
    assert np.max(np.abs(d)) <= 1e-12


def test_C_pc51_fp_equals_the_c51_fp_and_its_averaged_direction_vanishes():
    sup = make_support("C")
    a, b = fp_of("c51", "C"), fp_of("pc51", "C")
    assert np.max(np.abs(a.laws[0] - b.laws[0])) <= 1e-9
    d = expected_directions(LEARNERS["pc51"], sup, b.tables, "C")[0]
    assert np.max(np.abs(d)) <= 1e-9
    assert b.ok, b.summary()


@pytest.mark.parametrize("kappa", [1.0, 0.01])
@pytest.mark.parametrize("name", ["qr", "pdc_mseqr_L4"])
def test_C_quantile_fp_residual(name, kappa):
    sup = make_support("C")
    spec = LEARNERS[name]
    fp = fp_of(name, "C", kappa)
    d = expected_directions(spec, sup, fp.tables, "C", kappa)
    for h, (head, kind) in enumerate(spec.heads):
        tol = 1e-12 if kind == "value" else 1e-8
        assert np.max(np.abs(d[h])) <= tol, (name, kappa, head, float(np.max(np.abs(d[h]))))
    assert fp.ok, fp.summary()
    for h, (_, kind) in enumerate(spec.heads):
        if kind == "quant":                                                 # theta_i is non-decreasing in tau_i
            assert np.all(np.diff(fp.laws[h], axis=-1) >= -1e-12)


def test_C_hl_c51_levels_fp_residual():
    fp = fp_of("pdc_hlc51_L4", "C")
    assert fp.ok, fp.summary()


def test_C_qr_fp_approaches_the_w1_optimal_quantile_law_as_kappa_goes_to_0():
    """kappa = 0.001, M = 200: the QR FP's W1 to the W1-optimal 200-quantile law of the GT is <= 0.01 at every state."""
    g = G.ground_truth("C")
    sup = make_support("C")
    fp = fp_of("qr", "C", 0.001)
    assert fp.ok, fp.summary()
    atoms, cum = pred_law("quant", sup, fp.tables[0][0])
    worst = 0.0
    for s in range(N):
        qx, qw = quantile_law(g.z, g.probs[s], N_QUANT)
        worst = max(worst, float(LawRef(qx, qw).compare(atoms[s][None], cum[s][None])["w1"][0]))
    assert worst <= 0.01, worst


# ---------------------------------------------------------------------------------------------------------------------
# Variant S: the self-loop iteration converges
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["c51", "hlgauss", "qr", "pdc_hlc51_L4", "pdc_mseqr_L4"])
def test_S_self_loop_fixed_points_converge(name):
    fp = fp_of(name, "S")
    assert fp.ok, fp.summary()
    kind = LEARNERS[name].heads[0][1]
    assert fp.info[0]["last_change"] <= ITER_TOL.get(kind, 0.0), fp.info[0]


# ---------------------------------------------------------------------------------------------------------------------
# Noise integration (G, T)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["G", "T"])
def test_noise_closed_form_matches_adaptive_quadrature(variant):
    assert noise_call_check(RewardNoise(make_variant(variant))) <= 1e-8


def test_closed_form_projection_weights_equal_project_np_without_noise():
    sup = make_support("C")
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.uniform(-2.0, 2.0, 400), sup.z[::7], [sup.vmin, sup.vmax, -3.0, 3.0]])
    W = expected_projection_weights(sup, x, RewardNoise(make_variant("C")))
    q, _ = project_np(sup, x[:, None], np.ones((x.size, 1)))
    np.testing.assert_allclose(W, q, rtol=0, atol=1e-12)


def test_G_c51_fp_expected_direction_by_monte_carlo():
    """The C51 FP's expected direction p - E[q], re-estimated with 10^6 Gaussian noise draws at three states (the
    outcomes averaged exactly per draw), is within 3 standard errors of 0. Checked on two scalar functionals of the
    direction: its mean, sum_i z_i (p_i - q_i), and its mass at or below the FP's median atom."""
    p = make_variant("G")
    sup = make_support("G")
    fp = fp_of("c51", "G")
    assert fp.ok, fp.summary()
    assert fp.integration_error[0] <= 1e-6
    P = fp.laws[0]
    rng = np.random.default_rng(20261120)
    n, chunk = 10 ** 6, 20_000
    for s in (0, 10, 19):
        i_med = int(np.searchsorted(np.cumsum(P[s]), 0.5))
        funcs = {"mean": sup.z, "cdf_at_median": (np.arange(sup.m) <= i_med).astype(np.float64)}
        vals = {k: [] for k in funcs}
        for _ in range(n // chunk):
            eps = rng.normal(0.0, p.noise_scale, size=chunk)
            acc = {k: np.zeros(chunk) for k in funcs}
            for prob, rew, nxt, done in outcomes(p, s):
                if done:
                    x, w = (rew + eps)[:, None], np.ones(1)
                else:
                    x, w = rew + eps[:, None] + p.gamma * sup.z[None, :], P[min(nxt, N - 1)]
                lo, wl, wu, _ = c51_index_weights(sup, x)
                for k, f in funcs.items():
                    acc[k] += prob * np.sum(w[None, :] * (wl * f[lo] + wu * f[lo + 1]), axis=1)
            for k in funcs:
                vals[k].append(acc[k])
        for k, f in funcs.items():
            v = np.concatenate(vals[k])
            se = v.std(ddof=1) / np.sqrt(v.size)
            direction = float(f @ P[s]) - float(v.mean())
            assert abs(direction) <= 3.0 * se, (s, k, direction, se)


def test_G_qr_closed_form_expected_gradient_matches_monte_carlo():
    """At the QR FP of G (closed-form noise expectation), the Monte Carlo mean of qr_grad_np over 20,000 noise draws
    (outcomes averaged exactly per draw) is within 5 standard errors of 0 for every quantile (state 10)."""
    p = make_variant("G")
    fp = fp_of("qr", "G")
    assert fp.ok, fp.summary()
    TH = fp.laws[0]
    tau = quantile_taus(N_QUANT)
    s = 10
    rng = np.random.default_rng(7)
    n, chunk = 20_000, 1_000
    tot, sq = np.zeros(N_QUANT), np.zeros(N_QUANT)
    for _ in range(n // chunk):
        eps = rng.normal(0.0, p.noise_scale, size=chunk)
        g = np.zeros((chunk, N_QUANT))
        for prob, rew, nxt, done in outcomes(p, s):
            disc = 0.0 if done else p.gamma
            T = rew + eps[:, None] + disc * TH[min(nxt, N - 1)][None, :]
            g += prob * qr_grad_np(np.broadcast_to(TH[s], (chunk, N_QUANT)), T, tau, KAPPA)
        tot += g.sum(axis=0)
        sq += (g ** 2).sum(axis=0)
    mean = tot / n
    se = np.sqrt(np.maximum(sq / n - mean ** 2, 0.0) / n)
    assert np.all(np.abs(mean) <= 5.0 * se + 1e-9), float(np.max(np.abs(mean) / np.maximum(se, 1e-300)))


@pytest.mark.parametrize("name", ["mse", "hlgauss", "pdc_hlc51_L4"])
def test_G_noise_integrated_fixed_points_have_small_residuals(name):
    fp = fp_of(name, "G")
    assert fp.ok, fp.summary()
    assert max(fp.integration_error) <= 1e-6, fp.integration_error


# ---------------------------------------------------------------------------------------------------------------------
# Independent W1 (item V1)
# ---------------------------------------------------------------------------------------------------------------------

def test_independent_w1_matches_pdc_wdist_on_random_laws():
    rng = np.random.default_rng(12)
    worst = 0.0
    for i in range(300):
        laws = []
        for _ in range(2):
            n = int(rng.integers(1, 40))
            if i % 3 == 0:
                x = rng.integers(-5, 6, size=n).astype(np.float64)         # ties within and across laws
            else:
                x = rng.normal(rng.normal(), rng.uniform(0.1, 3.0), size=n)
            laws.append((x, rng.dirichlet(np.ones(n))))
        (xa, wa), (xb, wb) = laws
        worst = max(worst, abs(w1_indep(xa, wa, xb, wb) - wdist_w1((xa, wa), (xb, wb))))
    assert worst <= 1e-12, worst


def _hand_built_report(root: str, gt_npz: str, name: str, kappa: float, rng, R: int = 3, n_ck: int = 2):
    """A per-seed report npz in run_partA's layout from random tables (stored float32; the metric is computed on the
    stored values, as V1 recomputes it)."""
    spec = LEARNERS[name]
    sup = make_support("C")
    tables = []
    for _, kind in spec.heads:
        dim = {"value": 1, "hl": N_ATOMS, "cat": N_ATOMS, "quant": N_QUANT}[kind]
        scale = {"value": 0.3, "hl": 2.0, "cat": 2.0, "quant": 0.5}[kind]
        tables.append(rng.normal(0.0, scale, size=(n_ck, R, N, dim)).astype(np.float32).astype(np.float64))
    gtc = GTContext("C", gt_npz, sup)
    meas = measure(spec, sup, tables, gtc, mode="full")
    per_seed = np.stack([np.moveaxis(meas[m], 1, 0) for m in METRICS], axis=1)
    per_seed = np.moveaxis(per_seed, 2, 3)                                   # (R, n_metrics, H, n_ck, N)
    d = os.path.join(root, "tab", f"tab200_C{ksuffix(kappa)}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"report_tabular_C_{name}.npz")
    np.savez_compressed(path, metrics=np.asarray(METRICS), per_seed=per_seed, seeds=np.arange(100, 100 + R),
                        checkpoints=np.array([10, 20]), clipped=np.zeros((R, len(spec.heads))),
                        **{f"table_{n}": tables[h].astype(np.float32) for h, (n, _) in enumerate(spec.heads)})
    return path, tables, meas


def test_independent_w1_matches_the_registered_metric_on_hand_built_tables(tmp_path, gt_C):
    gt_npz = os.path.join(gt_C, "gt_C.npz")
    with np.load(gt_npz) as g:
        z, P = np.asarray(g["z"]), np.asarray(g["gt"])
    rng = np.random.default_rng(21)
    worst = 0.0
    for name in ("pdc_hlc51_L4", "pdc_mseqr_L4"):                          # every head kind
        _, tables, meas = _hand_built_report(str(tmp_path), gt_npz, name, 1.0, rng)
        for h, (_, kind) in enumerate(LEARNERS[name].heads):
            for r in range(3):
                for s in range(N):
                    x, w = head_points(kind, "C", tables[h][-1, r, s])
                    keep = P[s] > 0
                    worst = max(worst, abs(w1_indep(x, w, z[keep], P[s][keep]) - meas["w1"][-1, r, h, s]))
    assert worst <= 1e-9, worst


# ---------------------------------------------------------------------------------------------------------------------
# Driver end to end (tiny)
# ---------------------------------------------------------------------------------------------------------------------

def test_driver_end_to_end_on_hand_built_reports(tmp_path, gt_C):
    from pdc_toy1d import deep_partA
    gt_npz = os.path.join(gt_C, "gt_C.npz")
    rng = np.random.default_rng(31)
    for name, kappa in (("c51", 1.0), ("pdc_mseqr_L4", 0.01)):
        _hand_built_report(str(tmp_path), gt_npz, name, kappa, rng)
    out, raw = str(tmp_path / "out"), str(tmp_path / "raw")
    pattern = os.path.join(str(tmp_path), "tab", "tab200_{V}{K}", "report_tabular_{V}_{L}.npz")
    deep_partA.main(["--decompose", "--verify-w1", "--per-state", "--variants", "C", "--runs",
                     "c51,pdc_mseqr_L4@0.01", "--gt-dir", gt_C, "--tables", pattern, "--out", out, "--raw", raw,
                     "--tag", "t"])
    with open(os.path.join(out, "deepA_v1_t.json")) as fh:
        v1 = json.load(fh)
    assert v1["n_missing"] == 0 and v1["n_over_tol"] == 0 and v1["max_abs_delta"] <= 1e-9, v1["max_abs_delta"]
    with open(os.path.join(out, "deepA_decompose_t.json")) as fh:
        dec = json.load(fh)
    for key in ("C/c51/k1", "C/pdc_mseqr_L4/k0.01"):
        r = dec["runs"][key]
        assert r["fp"]["ok"], r["fp"]
        assert r["stored_w1_max_abs_diff"] <= 1e-9
        ps = r["per_state"]
        e_fp = np.array(ps["e_fp"], dtype=float)
        e_rep = np.array(ps["e_rep"], dtype=float)
        e_sgd = np.array(ps["e_sgd"][0], dtype=float)
        e_tot = np.array(ps["e_tot"][0], dtype=float)
        assert np.all(e_tot <= e_fp + e_sgd + 1e-5)                         # triangle inequality (6-digit rounding)
        assert np.all(e_rep <= e_fp + 1e-5)                                 # the floor is the best representable law
    lv = dec["runs"]["C/pdc_mseqr_L4/k0.01"]["levels"]["per_state"]
    assert np.array(lv["e_fp_own"], dtype=float).shape == (4, N)
    assert np.all(np.array(lv["e_rep_own"], dtype=float) <= np.array(lv["e_fp_own"], dtype=float) + 1e-5)
    with open(os.path.join(out, "deepA_v4_per_state_t.json")) as fh:
        v4 = json.load(fh)
    assert np.array(v4["runs"]["C/pdc_mseqr_L4/k0.01"]["A2_w1"], dtype=float).shape == (3, 4, N)
    p1 = pattern.format(V="C", L="c51", K="")
    deep_partA.main(["--compare", p1, p1, "--out", out, "--tag", "self"])
    with open(os.path.join(out, "deepA_v3_self.json")) as fh:
        assert json.load(fh)["tables_identical"]
    p2 = pattern.format(V="C", L="pdc_mseqr_L4", K="_k001")
    deep_partA.main(["--seed-profile", p2, "--runs", "pdc_mseqr_L4@0.01", "--out", out, "--tag", "prof"])
    with open(os.path.join(out, "deepA_m_prof.json")) as fh:
        assert len(json.load(fh)["per_seed"]) == 3


def test_sensitivity_on_C_runs(tmp_path, gt_C):
    from pdc_toy1d import deep_partA
    out, raw = str(tmp_path / "out"), str(tmp_path / "raw")
    deep_partA.main(["--sensitivity", "--variants", "C", "--gt-dir", gt_C, "--out", out, "--raw", raw, "--tag", "t"])
    with open(os.path.join(out, "deepA_sensitivity_t.json")) as fh:
        rows = json.load(fh)["variants"]["C"]
    assert len(rows) == 3 * 2 + 2 * 3 + 3
    for row in rows:
        assert row["fp"]["ok"], row["fp"]
        assert "per_state" in row


# ---------------------------------------------------------------------------------------------------------------------
# run_partA --report-updates
# ---------------------------------------------------------------------------------------------------------------------

def test_report_updates_absent_leaves_the_report_phase_unchanged(tmp_path, gt_C):
    from pdc_toy1d import run_partA
    gt_npz = os.path.join(gt_C, "gt_C.npz")
    sweep = dict(chosen_lr=0.3, report_updates=100, edge_extended=None, still_at_edge=False,
                 extension=dict(triggered=False))
    base = ["--variant", "C", "--stage", "tabular", "--phase", "report", "--gt", gt_npz, "--learners", "c51",
            "--rep-seeds", "100,101"]
    assert run_partA.parse_args(base + ["--out", "o", "--raw", "r"]).report_updates is None
    res = {}
    for tag, extra in (("default", []), ("same", ["--report-updates", "100"]), ("longer", ["--report-updates", "200"])):
        out, raw = str(tmp_path / f"out_{tag}"), str(tmp_path / f"raw_{tag}")
        os.makedirs(out)
        with open(os.path.join(out, "sweep_tabular_C_c51.json"), "w") as fh:
            json.dump(sweep, fh)
        run_partA.main(base + ["--out", out, "--raw", raw] + extra)
        with open(os.path.join(out, "report_tabular_C_c51.json")) as fh:
            meta = json.load(fh)
        with np.load(os.path.join(raw, "report_tabular_C_c51.npz")) as z:
            arrays = {k: z[k] for k in z.files}
        res[tag] = (meta, arrays)
    (m0, a0), (m1, a1), (m2, a2) = res["default"], res["same"], res["longer"]
    assert m0["updates"] == 100 and "report_updates_override" not in m0
    assert set(m1) - set(m0) == {"report_updates_override"}
    for k in a0:
        np.testing.assert_array_equal(a0[k], a1[k])
    for m in (m0, m1):
        m.pop("seconds")
    m1.pop("report_updates_override")
    assert m0 == m1
    assert m2["updates"] == 200 and int(a2["checkpoints"][-1]) == 200
