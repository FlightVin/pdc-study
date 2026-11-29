"""Tests for scripts/ars/wandb_sync.py (incident I-X5). A fake wandb module records calls; no network."""
import importlib.util
import json
import os
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("wandb_sync", os.path.join(HERE, "..", "..", "scripts", "ars",
                                                                         "wandb_sync.py"))
ws = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ws)

SCHEDULE = [0, 250_000, 500_000, 1_000_000, 2_000_000]


def jl(path, rows, partial=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        if partial:
            fh.write(partial)               # a line still being written (no newline)


def ev(d, p, sticky, rets):
    f = os.path.join(d, "eval", f"eval-{p:010d}-sticky{sticky}.jsonl")
    jl(f, [{"return_raw": r, "length": 100, "env_steps": p} for r in rets])
    open(f + ".DONE", "w").close()


def gen(d, step, complete=True):
    g = os.path.join(d, "ckpt", f"gen-{step:010d}")
    os.makedirs(g, exist_ok=True)
    if complete:
        open(os.path.join(g, "COMPLETE"), "w").close()


def make_run(tmp, rid="ars-c51-breakout-s1", kind="fresh"):
    d = os.path.join(tmp, "arx", "runs", rid)
    for p in (0, 250_000, 500_000, 1_000_000):
        for s in ("0.25", "0.00"):
            ev(d, p, s, [1.0, 3.0])
    ev(d, 2_000_000, "0.25", [5.0])          # 2M done in one mode only -> eval cut stays at 1M
    gen(d, 1_000_000); gen(d, 1_250_000); gen(d, 1_500_000, complete=False)
    jl(os.path.join(d, "metrics", "train_diag.jsonl"),
       [{"env_steps": s, "loss": 1.0, "alpha": 0.1, "q": [1, 2], "nonfinite/loss_inputs": 0, "flag": True,
         "pdc": {"level1": {"loss": 0.5}}} for s in (100_000, 600_000, 1_000_000, 1_400_000)],
       partial='{"env_steps": 1500000, "loss"')
    jl(os.path.join(d, "metrics", "episodes.jsonl"),
       [{"env_steps": s, "return_raw": r, "length": 10} for s, r in
        ((1_000, 2.0), (250_000, 4.0), (250_001, 1.0), (990_000, 7.0), (1_300_000, 9.0))])
    jl(os.path.join(d, "metrics", "reward_stats.jsonl"),
       [{"env_steps": s, "agent_step": {"mean": 0.1, "nonzero_abs_quantiles": {"q50": 1.0}}} for s in
        (250_000, 1_250_000)])
    jl(os.path.join(d, "metrics", "coverage.jsonl"),
       [{"env_steps": 750_000, "distinct_cells": 10, "proxy": "label", "greedy_changed_by_bonus": None,
         "first_reward_events": {"0.0": 1, "1.0": 5}}])
    entry = {"run_id": rid, "game": "Breakout", "method": "c51", "arch": "plain", "seed": 1, "behavior": "mean",
             "kind": kind, "phase": 1, "config": {"gamma": 0.99}}
    return d, entry


def snapshot(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            p = os.path.join(dp, f)
            st = os.stat(p)
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


def test_cut_is_min_of_older_complete_gen_and_eval_prefix(tmp_path):
    d, e = make_run(str(tmp_path))
    assert ws.checkpoint_cut(d) == 1_000_000          # newest complete 1.25M, older 1.0M; 1.5M incomplete ignored
    cut, rows = ws.collect(d, None, e, SCHEDULE)
    assert cut == 1_000_000
    assert max(rows) <= cut
    assert 1_400_000 not in rows and 2_000_000 not in rows
    assert rows[1_000_000]["eval/sticky0.25/return_mean"] == 2.0
    assert rows[1_000_000]["eval/sticky0.00/n"] == 2
    assert rows[100_000]["train/loss"] == 1.0 and rows[100_000]["train/flag"] == 1
    assert rows[100_000]["train/pdc/level1/loss"] == 0.5
    assert "train/q" not in rows[100_000]
    # episodes: window (0, 250K] holds steps 1000 and 250000; (250K, 500K] none; (750K, 1M] holds 990000
    assert rows[250_000]["episodes/count"] == 2 and rows[250_000]["episodes/return_raw_max"] == 4.0
    assert rows[1_000_000]["episodes/best_so_far"] == 7.0
    assert rows[250_000]["reward_stats/agent_step/mean"] == 0.1
    assert rows[250_000]["reward_stats/agent_step/nonzero_abs_quantiles/q50"] == 1.0
    assert rows[750_000]["coverage/distinct_cells"] == 10
    assert rows[750_000]["coverage/reward_values_seen"] == 2
    assert "coverage/greedy_changed_by_bonus" not in rows[750_000]    # None is missing, never zero


def test_no_cut_without_complete_generation(tmp_path):
    d, e = make_run(str(tmp_path))
    import shutil
    shutil.rmtree(os.path.join(d, "ckpt"))
    assert ws.collect(d, None, e, SCHEDULE) == (None, {})


def test_continuation_evals_from_milestone_up_to_10m(tmp_path):
    d, e = make_run(str(tmp_path), kind="continuation")
    ms = os.path.join(str(tmp_path), "ars", "runs", e["run_id"])
    ev(ms, 1_000_000, "0.25", [100.0]); ev(ms, 1_000_000, "0.00", [100.0])
    ev(ms, 12_000_000, "0.25", [999.0]); ev(ms, 12_000_000, "0.00", [999.0])   # beyond 10M: never from milestone
    src = ws.eval_sources(d, ms, True)
    assert src[1_000_000]["0.25"].startswith(ms)
    assert 12_000_000 not in src
    assert 0 not in src                               # continuation points <= 10M come only from the milestone


class FakeRun:
    def __init__(self, step=0, fail_after=None):
        self.step, self.logged, self.summary, self.fail_after = step, [], {}, fail_after
        self.url = "https://example/run"

    def define_metric(self, *a, **k):
        pass

    def log(self, d, step):
        if self.fail_after is not None and len(self.logged) >= self.fail_after:
            raise KeyboardInterrupt("simulated kill")
        self.logged.append((step, d))                 # measured W&B semantics: a re-sent step overwrites that row

    def finish(self):
        pass


def fake_wandb(run):
    calls = []
    m = types.SimpleNamespace()
    m.Settings = lambda **k: k
    def init(**kw):
        calls.append(kw)
        return run
    m.init = init
    m.calls = calls
    return m


def args_for(tmp):
    return types.SimpleNamespace(dry_run=False, project="pdc-study", entity="RL-experiments", group="arx",
                                 id_prefix="arx-", wandb_dir=os.path.join(tmp, "wb"))


def test_sync_logs_increasing_steps_and_never_writes_run_dirs(tmp_path):
    tmp = str(tmp_path)
    d, e = make_run(tmp)
    before = snapshot(os.path.join(tmp, "arx", "runs"))
    store = ws.StateStore(os.path.join(tmp, "arx", "wandb_sync"))
    run = FakeRun()
    wb = fake_wandb(run)
    assert ws.sync_run(wb, e, d, None, SCHEDULE, store, args_for(tmp), log=lambda *a: None) == "logged"
    steps = [s for s, _ in run.logged]
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == 1_000_000
    assert all(r["env_steps"] == s for s, r in run.logged)
    assert wb.calls[0]["id"] == "arx-ars-c51-breakout-s1" and wb.calls[0]["project"] == "pdc-study"
    assert wb.calls[0]["entity"] == "RL-experiments" and wb.calls[0]["group"] == "arx"
    assert "mean" in wb.calls[0]["tags"]
    assert snapshot(os.path.join(tmp, "arx", "runs")) == before
    st = store.load(e["run_id"])
    assert st["next_step"] == 1_000_001 and not st["dirty"]
    # second pass: nothing new
    assert ws.sync_run(wb, e, d, None, SCHEDULE, store, args_for(tmp), log=lambda *a: None) == "current"


def test_interrupted_pass_resumes_without_duplicates(tmp_path):
    tmp = str(tmp_path)
    d, e = make_run(tmp)
    store = ws.StateStore(os.path.join(tmp, "arx", "wandb_sync"))
    run1 = FakeRun(fail_after=3)
    with pytest.raises(KeyboardInterrupt):
        ws.sync_run(fake_wandb(run1), e, d, None, SCHEDULE, store, args_for(tmp), log=lambda *a: None)
    assert store.load(e["run_id"])["dirty"]
    # resumed W&B run reports step 0 (measured); the second pass re-sends from the saved state, and every re-sent
    # step carries exactly the value sent before, so W&B's in-place overwrite leaves the history unchanged
    run2 = FakeRun(step=0)
    ws.sync_run(fake_wandb(run2), e, d, None, SCHEDULE, store, args_for(tmp), log=lambda *a: None)
    final = {}
    for s, row in run1.logged + run2.logged:
        if s in final:
            assert final[s] == row                    # overwrite with identical values only
        final[s] = row
    assert sorted(final) == sorted(ws.collect(d, None, e, SCHEDULE)[1])
    assert not store.load(e["run_id"])["dirty"]


def test_dry_run_needs_no_wandb(tmp_path):
    tmp = str(tmp_path)
    d, e = make_run(tmp)
    a = args_for(tmp); a.dry_run = True
    store = ws.StateStore(os.path.join(tmp, "arx", "wandb_sync"))
    assert ws.sync_run(None, e, d, None, SCHEDULE, store, a, log=lambda *x: None) == "dry"


def test_no_forbidden_imports():
    import re
    src = open(os.path.join(HERE, "..", "..", "scripts", "ars", "wandb_sync.py")).read()
    imports = re.findall(r"^\s*(?:import|from)\s+([\w.]+)", src, flags=re.M)
    assert not [m for m in imports if m.split(".")[0] in ("pdc_mta", "atari_rescale")], imports


def test_finished_run_cut_reaches_final_generation(tmp_path):
    d, e = make_run(str(tmp_path))
    ev(d, 2_000_000, "0.00", [6.0])                   # 2M now done in both modes
    gen(d, 2_000_000)
    assert ws.checkpoint_cut(d) == 1_250_000          # running: older of the two newest complete generations
    open(os.path.join(d, "TRAIN_DONE"), "w").close()
    assert ws.checkpoint_cut(d) == 1_250_000          # TRAIN_DONE alone is not final (evaluator still running)
    open(os.path.join(d, "EVAL_DONE"), "w").close()
    assert ws.checkpoint_cut(d) == 2_000_000          # finished: newest complete generation
    cut, rows = ws.collect(d, None, e, SCHEDULE)
    assert cut == 2_000_000 and rows[2_000_000]["eval/sticky0.00/return_mean"] == 6.0
