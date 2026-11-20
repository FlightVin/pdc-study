"""Tests of the report 01 analysis (src/pdc_mta/report01.py, src/pdc_mta/analysis/) on synthetic run folders.

numpy/scipy/matplotlib only; no JAX. Run: env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q tests/pmt/analysis
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import mannwhitneyu, trim_mean

from pdc_mta import atari_refs
from pdc_mta import report01 as REP
from pdc_mta.analysis import runs as R
from pdc_mta.analysis import stats as S

GAMES = list(atari_refs.GAMES)
G = len(GAMES)
ANCHORS = ("hl", "c51", "qr", "c51_precond", "pdc_hl_c51", "pdc_mse_qr")
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                   "src")


# ============================================================================================ synthetic runs
def raw_from_hns(h):
    return [atari_refs.RANDOM[g] + x * (atari_refs.HUMAN[g] - atari_refs.RANDOM[g]) for g, x in zip(GAMES, h)]


def write_jsonl(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def make_run(root, expid, anchor, seed, lr, *, steps=10_000, step=None, status="done", level=0.3, rng=None,
             heads=True, L=8, n_windows=100, share=None, extra_curve=None, extra_episodes=None, extra_eval=None):
    """One run folder like train.py writes it: results/<expid>/s<seed>-lr<lr>/. Final HNS per game ~ level +
    noise; eval at steps/2 and steps (only those <= step)."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    step = steps if step is None else step
    pdc = anchor.startswith("pdc")
    d = os.path.join(root, expid, f"s{seed}-lr{lr:g}")
    os.makedirs(d, exist_ok=True)
    cfg = dict(anchor=anchor, steps=steps, games=GAMES, m=101, M=200, L=L, sigma_per_bin=0.75, eval_every=steps // 2,
               lr=lr)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(dict(cfg=cfg, seed=seed, lr=lr, expid=expid), fh)
    final_h = level + 0.2 * rng.standard_normal(G)
    evals = []
    for t in (steps // 2, steps):
        if t > step:
            continue
        h = final_h * (t / steps)
        raw = raw_from_hns(h)
        rec = dict(step=t, eval_index=0 if t < steps else 1, kind="eval", score=[[x, x] for x in raw], mean=raw,
                   hns=list(h), hns_iqm=float(trim_mean(h, 0.25)),
                   value_bias=dict(bias=list(0.1 * (t / steps) + 0.05 * rng.standard_normal(G)), q=[1.0] * G,
                                   G=[1.0] * G, n=[100] * G))
        if pdc:
            sh = share if share is not None else [[1.0] + [0.5] * (L - 1) for _ in range(G)]
            rec["horizon"] = dict(ks=[[0.1] * L for _ in range(G)], bias=[[0.01] * L for _ in range(G)], share=sh,
                                  n_windows=[n_windows] * G, drawn_at_count=1000)
            if heads and t == steps:
                rec["heads"] = {}
                for k in range(1, L + 1):
                    hh = final_h - 0.01 * k
                    rec["heads"][f"L{k}"] = dict(mean=raw_from_hns(hh), hns_iqm=float(trim_mean(hh, 0.25)))
        evals.append(rec)
    write_jsonl(os.path.join(d, "eval.jsonl"), (extra_eval or []) + evals)
    head = "base" if pdc else "main"
    curve = []
    for t in range(1000, step + 1, 1000):
        row = dict(step=t, m={"loss": 1.0, f"loss/{head}": 1.0},
                   diag={"task/loss": list(1 + rng.random(G)), f"task/loss/{head}": list(1 + rng.random(G)),
                         "task/grad_norm": list(1 + rng.random(G))},
                   gn={f"gnorm_shared/{head}": [[t - 500, 1.0], [t, 1.1]], f"gnorm_feat/{head}": [[t, 0.1]]})
        if pdc:
            row["gn"].update({f"gnorm_shared/L{k}": [[t, 0.5 / k]] for k in range(1, L + 1)})
        curve.append(row)
    write_jsonl(os.path.join(d, "curve.jsonl"), (extra_curve or []) + curve)
    eps = []
    for t in range(250, step + 1, 250):        # training returns grow linearly to final_h (as HNS)
        ret = raw_from_hns(final_h * t / steps)
        for g in range(G):
            eps.append([t, g, ret[g], 250, "over"])
    write_jsonl(os.path.join(d, "episodes.jsonl"), (extra_episodes or []) + eps)
    th = final_h * 0.8
    tr = raw_from_hns(th)
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump(dict(status=status, step=step, steps_target=steps, train_score=tr, train_n=[3] * G,
                       train_fallback=[False] * G, train_hns=list(th), train_hns_iqm=float(trim_mean(th, 0.25)),
                       games=GAMES), fh)
    return d


def make_study(root, partial_run=None):
    """6 anchors x 3 final seeds (seeds 1-3) and 6 anchors x 3 grid lrs (seed 0)."""
    finals, grids = os.path.join(root, "final"), os.path.join(root, "grid")
    for i, a in enumerate(ANCHORS):
        name = a.replace("_", "-")
        for s in (1, 2, 3):
            kw = {}
            if partial_run == (a, s):
                kw = dict(step=6000, status="running")
            make_run(finals, f"pmt-final-{name}-s{s}", a, s, 1e-4, level=0.2 + 0.05 * i,
                     rng=np.random.default_rng(100 * i + s), **kw)
        for lr in (3e-5, 1e-4, 3e-4):
            make_run(grids, f"pmt-grid-{name}-lr{lr:g}", a, 0, lr, level=0.2 + 0.05 * i,
                     rng=np.random.default_rng(1000 * i + int(lr * 1e6)))
    return os.path.join(finals, "pmt-final-*"), os.path.join(grids, "pmt-grid-*")


# ============================================================================================ IQM
def test_iqm_equals_scipy_trim_mean():
    rng = np.random.default_rng(0)
    for n in list(range(1, 30)) + [52, 78, 130]:
        x = rng.standard_normal(n) * 3 + rng.random()
        assert S.iqm(x) == pytest.approx(trim_mean(x, 0.25), rel=1e-12, abs=1e-12)
    a = rng.standard_normal((50, 78))
    np.testing.assert_allclose(S.iqm_rows(a), [trim_mean(r, 0.25) for r in a], rtol=1e-12, atol=1e-12)
    # NaN entries are ignored
    x = rng.standard_normal(20)
    xn = np.concatenate([x, [np.nan, np.nan]])
    assert S.iqm(xn) == pytest.approx(trim_mean(x, 0.25))


# ============================================================================================ bootstrap
def test_bootstrap_interval_contains_point_and_is_deterministic():
    rng = np.random.default_rng(1)
    X = 0.5 + rng.standard_normal((3, G))
    a = S.bootstrap_iqm(X, 2000, S.rng_for(0, "x"))
    b = S.bootstrap_iqm(X, 2000, S.rng_for(0, "x"))
    c = S.bootstrap_iqm(X, 2000, S.rng_for(1, "x"))
    assert a["point"] == pytest.approx(trim_mean(X.ravel(), 0.25))
    assert a["lo"] <= a["point"] <= a["hi"]
    assert a == b
    assert (a["lo"], a["hi"]) != (c["lo"], c["hi"])


def test_bootstrap_interval_shrinks_with_more_seeds():
    rng = np.random.default_rng(2)
    mu = rng.standard_normal(G)
    X3 = mu + rng.standard_normal((3, G))
    X30 = mu + rng.standard_normal((30, G))
    w3 = S.bootstrap_iqm(X3, 2000, S.rng_for(0, "a"))
    w30 = S.bootstrap_iqm(X30, 2000, S.rng_for(0, "a"))
    assert (w30["hi"] - w30["lo"]) < 0.6 * (w3["hi"] - w3["lo"])


def test_paired_difference():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3, G))
    d = S.bootstrap_iqm_diff(X, X, 1000, S.rng_for(0, "d"))
    assert d["point"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0
    d = S.bootstrap_iqm_diff(X + 1.0, X, 1000, S.rng_for(0, "d"))
    assert d["point"] == pytest.approx(1.0) and d["lo"] == pytest.approx(1.0) and d["hi"] == pytest.approx(1.0)


# ============================================================================================ PoI, win counts
def test_win_counts_and_probability_of_improvement_hand_example():
    # 2 seeds x 2 games. Game 0: A {1, 3} vs B {2, 2}: pairs 0, 0, 1, 1 -> 1/2.
    # Game 1: A {2, 2} vs B {2, 1}: pairs 1/2, 1, 1/2, 1 -> 3/4.  P(A > B) = (1/2 + 3/4) / 2 = 0.625.
    A = np.array([[1.0, 2.0], [3.0, 2.0]])
    B = np.array([[2.0, 2.0], [2.0, 1.0]])
    assert S.per_game_poi(A, B) == [0.5, 0.75]
    assert S.prob_improvement(A, B) == pytest.approx(0.625)
    assert S.prob_improvement(B, A) == pytest.approx(0.375)
    for g in range(2):  # independent check: Mann-Whitney U of A / (n_A n_B)
        u = mannwhitneyu(A[:, g], B[:, g], alternative="greater").statistic
        assert u / 4 == S.per_game_poi(A, B)[g]
    # means over seeds: game 0 A 2.0 = B 2.0 (tie); game 1 A 2.0 > B 1.5 (A wins)
    assert S.win_counts(A, B) == dict(a_wins=1, b_wins=0, ties=1, missing=0, games=2)
    assert S.win_counts(B, A) == dict(a_wins=0, b_wins=1, ties=1, missing=0, games=2)
    ci = S.bootstrap_poi(A, B, 2000, S.rng_for(0, "p"))
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert 0.0 <= ci["lo"] and ci["hi"] <= 1.0


# ============================================================================================ reader
def test_restart_dedupe_keeps_only_the_last_attempt(tmp_path):
    rows, n = R.dedupe_restarts([{"step": s} for s in (1000, 2000, 3000, 1000, 2000)], lambda r: r["step"], True)
    assert [r["step"] for r in rows] == [1000, 2000] and n == 3
    rows, n = R.dedupe_restarts([{"step": s} for s in (5000, 5000, 10000)], lambda r: r["step"], True)
    assert [r["step"] for r in rows] == [5000, 10000] and n == 1
    ep = [[100, 0], [300, 1], [300, 2], [50, 0], [60, 1], [40, 2], [70, 3]]
    rows, n = R.dedupe_restarts(ep, lambda r: r[0], False)
    assert rows == [[40, 2], [70, 3]] and n == 5
    rows, n = R.dedupe_restarts([[1, 0], [1, 1], [2, 0]], lambda r: r[0], False)   # equal steps: one attempt
    assert n == 0 and len(rows) == 3
    # on files: an aborted attempt (curve up to 3000, episodes up to 2750) before the real run
    old_curve = [dict(step=s, m={}) for s in (1000, 2000, 3000)]
    old_eps = [[t, 0, 1.0, 10, "over"] for t in (500, 2750)]
    d = make_run(str(tmp_path), "pmt-grid-hl-lr0.0001", "hl", 0, 1e-4, extra_curve=old_curve,
                 extra_episodes=old_eps)
    run = R.load_run(d)
    assert run.dropped == {"curve.jsonl": 3, "eval.jsonl": 0, "episodes.jsonl": 2}
    assert [r["step"] for r in run.curve] == list(range(1000, 10_001, 1000))
    assert run.episodes[0][0] == 250


def test_partial_labelling(tmp_path):
    d = make_run(str(tmp_path), "pmt-final-hl-s1", "hl", 1, 1e-4, step=6000, status="running")
    run = R.load_run(d)
    assert run.partial and not run.finished
    rec, at = run.final_eval()
    assert rec["step"] == 5000 and not at
    d2 = make_run(str(tmp_path), "pmt-final-hl-s2", "hl", 2, 1e-4, status="preempted")   # step == target
    assert R.load_run(d2).partial
    d3 = make_run(str(tmp_path), "pmt-final-hl-s3", "hl", 3, 1e-4)
    assert R.load_run(d3).finished
    os.remove(os.path.join(d3, "summary.json"))                                          # no summary yet
    assert R.load_run(d3).partial


# ============================================================================================ horizon
def test_horizon_too_few_flag(tmp_path):
    L = 8
    share = [[1.0] * L for _ in range(G)]
    share[0][0] = 0.19      # 19 of 100 windows kept -> too few
    share[0][1] = 0.20      # 20 kept -> a number
    d = make_run(str(tmp_path), "pmt-final-pdc-hl-c51-s1", "pdc_hl_c51", 1, 1e-4, n_windows=100, share=share)
    recs = REP.horizon_records(R.load_run(d), min_windows=20)
    last = recs[-1]
    assert last["kept"][0, 0] == 19 and last["too_few"][0, 0] and np.isnan(last["ks"][0, 0])
    assert last["kept"][0, 1] == 20 and not last["too_few"][0, 1] and last["ks"][0, 1] == pytest.approx(0.1)
    assert last["share"][0, 0] == pytest.approx(0.19)          # the share itself stays a number
    out = tmp_path / "out"
    REP.main(["--final", os.path.join(str(tmp_path), "pmt-final-*"), "--out", str(out), "--boot", "100"])
    md = (out / "report01_tables.md").read_text()
    assert "too few" in md
    row = [ln for ln in md.splitlines() if ln.startswith("| Alien |") and "too few" in ln]
    assert row, "the per-game horizon table marks Alien L1 as too few"


# ============================================================================================ end to end
def test_cli_end_to_end(tmp_path):
    fin, grid = make_study(str(tmp_path / "res"), partial_run=("qr", 2))
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    args = ["--final", fin, "--grid", grid, "--boot", "300", "--seed", "0", "--curve-window", "2000"]
    res = REP.main(args + ["--out", str(out1)])
    REP.main(args + ["--out", str(out2)])
    for name in ("report01_tables.md", "report01.json"):
        assert (out1 / name).stat().st_size > 0
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), f"{name} not deterministic"
    pngs = sorted(p.name for p in out1.glob("*.png"))
    assert "fig_train_return_iqm.png" in pngs and "fig_final_eval_hns_per_game.png" in pngs
    js = json.loads((out1 / "report01.json").read_text())
    assert list(js["main"]) == list(ANCHORS)
    assert len(js["pairwise"]) == 15
    # main point estimate = trim_mean over the game x seed scores (recomputed here from the files)
    X = []
    for s in (1, 2, 3):
        d = os.path.join(str(tmp_path / "res" / "final"), f"pmt-final-hl-s{s}", f"s{s}-lr0.0001")
        rec = [json.loads(ln) for ln in open(os.path.join(d, "eval.jsonl"))][-1]
        X.append(rec["hns"])
    assert js["main"]["hl"]["eval"]["point"] == pytest.approx(trim_mean(np.ravel(X), 0.25), rel=1e-9)
    # the partial run is kept and labelled
    assert js["main"]["qr"]["partial"] == ["pmt-final-qr-s2/s2-lr0.0001"]
    md = (out1 / "report01_tables.md").read_text()
    assert "PARTIAL DATA" in md
    qr_row = [ln for ln in md.splitlines() if ln.startswith("| qr | 0.0001 |")][0]
    assert "PARTIAL" in qr_row
    # grid view: 6 anchors x 3 lrs; PDC per-head rows: base + 8 levels
    assert len(js["grid"]["cells"]) == 18
    assert [r["head"] for r in js["pdc_heads"]["pdc_hl_c51"]["rows"]] == ["base"] + [f"L{k}" for k in range(1, 9)]
    assert res["value_bias"]["hl"]["growth"]["games_slope_pos"] + res["value_bias"]["hl"]["growth"][
        "games_slope_neg"] == G


def test_no_jax_import():
    code = ("import sys; import pdc_mta.report01, pdc_mta.analysis.runs, pdc_mta.analysis.stats; "
            "bad = [m for m in sys.modules if m == 'jax' or m.startswith('jax.')]; assert not bad, bad")
    env = dict(os.environ, PYTHONPATH=SRC)
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=60)
