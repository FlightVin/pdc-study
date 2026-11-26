"""Study-3 trainer extensions (brief dms-core; project.md §4-§13): Group B network, single game, evaluation schedule,
per-episode evaluation records, counters, checkpoint retention, resume, milestones, diagnostics hook.

The module-level `run(trainer, eval_index)` is a test diagnostics module (used with --diag-module).
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from pdc_mta import anchors
from pdc_mta import config as C
from pdc_mta import envs as E
from pdc_mta import logging_utils as LU
from pdc_mta import replay as RP
from pdc_mta import train as TR
from pdc_mta.net import module_groups, param_count

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytestmark = pytest.mark.filterwarnings("ignore:shape requires ndarray:DeprecationWarning")


# ============================================================================== test diagnostics module (hook)
def run(trainer, eval_index):
    """--diag-module tests.pmt.test_dms_core: draw windows with an own key; record their structure."""
    for k in range(trainer.K):
        key = jax.random.fold_in(jax.random.PRNGKey(trainer.seeds[k]), 0xD1A6 + eval_index)
        b = trainer.sample_windows(k, 64, key)
        b2 = trainer.sample_windows(k, 64, key)
        same = all(bool(jnp.all(b[n] == b2[n])) for n in b)
        line = dict(eval_index=eval_index, step=trainer.step, keys=sorted(b),
                    shapes={n: list(v.shape) for n, v in b.items()}, same_for_same_key=same,
                    tasks=sorted(set(np.asarray(b["task"]).tolist())))
        with open(os.path.join(trainer.run_dir(k), "hook.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def cli_cfg(argv):
    return TR.config_from_args(TR.parse_args(argv))[0]


def _cli(args, timeout=1200):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src"), REPO, env.get("PYTHONPATH", "")])
    cmd = [sys.executable, "-m", "pdc_mta.train"] + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)


# ============================================================================== network
NATURE_TRUNK = {"Conv_0": ((8, 8, 4, 32), (32,)), "Conv_1": ((4, 4, 32, 64), (64,)),
                "Conv_2": ((3, 3, 64, 64), (64,)), "Dense_0": ((7744, 512), (512,))}
NATURE_TRUNK_COUNT = 8 * 8 * 4 * 32 + 32 + 4 * 4 * 32 * 64 + 64 + 3 * 3 * 64 * 64 + 64 + 7744 * 512 + 512


def obs_batch(B=3, seed=0):
    r = np.random.default_rng(seed)
    return jnp.asarray(r.integers(0, 256, (B, 84, 84, 4), dtype=np.uint8))


def test_dms_group_b_layers_and_parameter_counts(capsys):
    rows = []
    for name in ("hl", "c51", "pdc_hl_c51"):
        counts = {}
        for net in ("impala", "nature"):
            cfg = cli_cfg(["--games", "Breakout", "--net", net, "--anchor", name])
            a = anchors.make(cfg)
            p = a.init(jax.random.PRNGKey(0))
            n_tr, n_hd = param_count(p["trunk"]), param_count(p["heads"])
            per_head = {h: param_count(v) for h, v in p["heads"].items()}
            counts[net] = (n_tr, n_hd, per_head)
            obs = obs_batch()
            out = a.net.apply(p, obs, jnp.zeros((3,), jnp.int32))
            assert {k: v.shape for k, v in out.items()} == {s.name: (3, 18, 101) for s in a.specs}
            if net == "nature":
                tr = p["trunk"]
                assert set(tr) == set(NATURE_TRUNK)       # no LayerNorm, no embedding, no residual blocks
                for mod, (ks, bs) in NATURE_TRUNK.items():
                    assert tr[mod]["kernel"].shape == ks and tr[mod]["bias"].shape == bs
                    assert float(jnp.max(jnp.abs(tr[mod]["bias"]))) == 0.0
                assert n_tr == NATURE_TRUNK_COUNT == 4_043_424
                for s in a.specs:                         # one plain linear layer per head, not dueling
                    hp = p["heads"][s.name]
                    assert set(hp) == {"kernel", "bias"} and hp["kernel"].shape == (512, 18 * 101)
                    assert float(jnp.max(jnp.abs(hp["bias"]))) == 0.0
                    assert per_head[s.name] == 512 * 18 * 101 + 18 * 101 == 932_634
                # xavier-uniform: std = sqrt(2 / (fan_in + fan_out))
                k = np.asarray(tr["Dense_0"]["kernel"])
                assert abs(k.std() / math.sqrt(2.0 / (7744 + 512)) - 1.0) < 0.02
                assert np.abs(k).max() <= math.sqrt(6.0 / (7744 + 512)) + 1e-6
                # the task id is ignored
                o2 = a.net.apply(p, obs, jnp.array([0, 5, 9]))
                for h in out:
                    np.testing.assert_array_equal(np.asarray(out[h]), np.asarray(o2[h]))
                groups = module_groups(p)
                assert set(groups) == {"encoder", "torso"} | {f"head/{s.name}" for s in a.specs}
            else:
                assert p["trunk"]["task_embed"]["embedding"].shape == (1, 32)
                assert set(p["heads"][a.specs[0].name]) == {"value", "advantage"}   # dueling (study 2)
                groups = module_groups(p)
                assert set(groups) == {"encoder", "embedding", "torso"} | {f"head/{s.name}" for s in a.specs}
        rows.append((name, counts))
    with capsys.disabled():
        for name, counts in rows:
            for net, (n_tr, n_hd, per_head) in counts.items():
                one = sorted(set(per_head.values()))
                print(f"\n[dms] {name:10s} {net:6s}: total {n_tr + n_hd:,} = trunk {n_tr:,} + heads {n_hd:,} "
                      f"({len(per_head)} head(s), {one} each)", end="")
        print()


def test_dms_nature_patch_conv_equals_lax_conv():
    cfg = cli_cfg(["--games", "Breakout", "--net", "nature", "--anchor", "c51"])
    a = anchors.make(cfg)
    b = anchors.make(cli_cfg(["--games", "Breakout", "--net", "nature", "--anchor", "c51", "--conv-impl", "patch"]))
    p = a.init(jax.random.PRNGKey(3))
    assert jax.tree_util.tree_structure(p) == jax.tree_util.tree_structure(b.init(jax.random.PRNGKey(3)))
    obs = obs_batch(4, 1)
    t = jnp.zeros((4,), jnp.int32)
    np.testing.assert_allclose(np.asarray(a.net.apply(p, obs, t)["main"]), np.asarray(b.net.apply(p, obs, t)["main"]),
                               rtol=2e-3, atol=2e-4)


# ============================================================================== configuration
def test_dms_eval_schedule_points():
    """Amendment A4: Group A 250k -> every 25k through 250k (10 points); Group B 10M -> the 35 original points
    through 1.25M, then every 250k through 10M (70 points)."""
    want35 = [25_000 * i for i in range(1, 21)] + [500_000 + 50_000 * i for i in range(1, 16)]
    assert len(want35) == 35 and want35[-1] == 1_250_000
    want70 = want35 + [1_250_000 + 250_000 * i for i in range(1, 36)]
    assert len(want70) == 70 and want70[-1] == 10_000_000
    cfg = cli_cfg(["--games", "Breakout", "--steps", "10000000", "--eval-schedule", "dms"])
    assert cfg.eval_points() == want70 == list(C.DMS_EVAL_POINTS)
    cfg_a = cli_cfg(["--games", "Breakout", "--steps", "250000", "--eval-schedule", "dms"])
    assert cfg_a.eval_points() == [25_000 * i for i in range(1, 11)]
    assert TR.expected_updates(250_000, cfg_a) == 496_800
    assert TR.expected_updates(10_000_000, cfg) == 19_996_800
    assert C.Config().eval_points() == [50_000, 100_000]       # study-2 default unchanged
    assert TR.expected_updates(1_250_000, cfg) == 2_496_800


FAMILIES = [(net, anc) for net in ("impala", "nature") for anc in ("hl", "c51", "pdc_hl_c51")]


@pytest.mark.parametrize("net,anchor", FAMILIES)
def test_dms_real_generated_configuration(net, anchor):
    """The configuration exactly as the CLI builds it for each of the 6 study-3 families, and the anchor that
    Trainer builds from it (A.make(replace(cfg, feat_grad_norms=False)))."""
    import dataclasses

    steps = 250_000 if net == "impala" else 10_000_000       # amendment A4
    argv = ["--games", "Breakout", "--net", net, "--anchor", anchor, "--seed", "1", "--steps", str(steps),
            "--eval-schedule", "dms", "--ckpt-replay"]
    cfg, seeds, lrs = TR.config_from_args(TR.parse_args(argv))
    assert seeds == [1] and lrs == [1e-4]
    assert cfg.games == ("Breakout",) and cfg.n_tasks == 1 and cfg.per_game == 256 and cfg.extra_per_batch == 0
    assert cfg.net == net and cfg.anchor == anchor
    assert (cfg.m, cfg.vmin, cfg.vmax, cfg.sigma_per_bin, cfg.L) == (101, -10.0, 10.0, 0.75, 8)
    assert (cfg.lr, cfg.batch_size, cfg.utd, cfg.learning_starts, cfg.n_step) == (1e-4, 256, 2, 1600, 3)
    assert cfg.replay_capacity == 100_000 and cfg.gamma == 0.99 and cfg.tau == 0.005
    assert (cfg.weight_decay, cfg.adam_eps) == (1e-4, 1.5e-4)
    assert (cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps, cfg.eps_eval) == (1.0, 0.01, 5000, 0.001)
    assert [cfg.epsilon(t) for t in (0, 1599, 1600, 4100, 6600, 10 ** 6)] == pytest.approx(
        [1.0, 1.0, 1.0, 0.505, 0.01, 0.01])
    assert cfg.sticky == 0.25 and cfg.steps == steps and cfg.frame_skip == 4 and cfg.max_episode_steps == 27_000
    assert cfg.eval_games == 10 and cfg.eval_max_steps == 27_000 and cfg.reward_scale == 8.0
    assert cfg.dtype == "float32" and cfg.augment and cfg.pad == 4 and cfg.level_n == 1
    assert len(cfg.eval_points()) == (10 if net == "impala" else 70)
    assert (cfg.ckpt_keep, cfg.ckpt_secs, cfg.ckpt_at_eval, cfg.milestones) == (2, 1800.0, True, True)
    tx = TR.make_tx(cfg, lrs[0])
    st = tx.init({"w": jnp.zeros(2)})
    assert float(st.hyperparams["learning_rate"]) == pytest.approx(1e-4)
    a = anchors.make(dataclasses.replace(cfg, feat_grad_norms=False))
    assert a.cfg.net == net and a.cfg.n_tasks == 1 and a.cfg.m == 101 and a.cfg.L == 8
    assert math.isclose(a.sigma, 0.75 * 20 / 101)
    want = {"hl": [("main", "bins")], "c51": [("main", "atoms")],
            "pdc_hl_c51": [("base", "bins")] + [(f"L{k}", "atoms") for k in range(1, 9)]}[anchor]
    assert [(s.name, s.support) for s in a.specs] == want and all(s.size == 101 for s in a.specs)
    shapes = jax.eval_shape(a.init, jax.random.PRNGKey(0))
    if net == "impala":
        assert shapes["trunk"]["task_embed"]["embedding"].shape == (1, 32)
    else:
        assert set(shapes["trunk"]) == set(NATURE_TRUNK)
    assert C.shape_key(cfg) != C.shape_key(dataclasses.replace(cfg, net="impala" if net == "nature" else "nature"))
    # study-2 defaults untouched
    d = cli_cfg(["--anchor", anchor])
    assert d.games == C.GAMES and d.n_tasks == 26 and d.per_game == 9 and d.net == "impala"
    assert (d.ckpt_keep, d.ckpt_secs, d.ckpt_at_eval, d.milestones, d.eval_schedule) == (1, 0.0, False, False, "every")


def test_dms_single_game_batch():
    cfg = cli_cfg(["--games", "Breakout", "--replay-capacity", "3000"])
    rs = RP.init(1, 3000)
    store = jax.jit(RP.store)
    for t in range(400):
        rs = store(rs, jnp.full((1, 84, 84), t % 251, jnp.uint8), jnp.array([t], jnp.int32), jnp.array([t % 18]),
                   jnp.array([1.0]), jnp.array([False]))
    batch, info = RP.sample(rs, jax.random.PRNGKey(0), jnp.array([2.0]), cfg)
    assert batch["obs0"].shape == (256, 84, 84, 4) and batch["rew"].shape == (256, 3)
    assert set(np.asarray(batch["task"]).tolist()) == {0} and int(info["n_invalid"]) == 0
    np.testing.assert_allclose(np.asarray(batch["rew"]), 4.0)   # r * 8 / max(Gbar = 2, 1)


def test_dms_eval_seed_schedule_and_envpool_env_seeds():
    """eval_seed_dms is a fixed, distinct function of (seed, game, eval index); env i of a pool behaves as a pool
    of one env seeded with pool seed + i (the recorded episode seed)."""
    seeds = {E.eval_seed_dms(s, g, i) + j for s in (1, 2) for g in ("Breakout", "Qbert", "Seaquest", "Asterix")
             for i in range(70) for j in range(10)}
    assert len(seeds) == 2 * 4 * 70 * 10
    cfg = cli_cfg(["--games", "Qbert", "--eval-schedule", "dms"])
    assert E.pool_eval_seed(cfg, 1, 0, 3) == E.eval_seed_dms(1, "Qbert", 3)
    s0 = E.eval_seed_dms(1, "Breakout", 0)
    big = E.make_pool("Breakout", s0, 3, 1000, cfg)
    one = E.make_pool("Breakout", s0 + 2, 1, 1000, cfg)
    ob, _ = big.reset()
    oo, _ = one.reset()
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.integers(0, 18)
        ob, rb, *_ = big.step(np.full(3, a, np.int32))
        oo, ro, *_ = one.step(np.full(1, a, np.int32))
        np.testing.assert_array_equal(ob[2], oo[0])
    big.close(), one.close()


def test_dms_truncate_drops_incomplete_evaluations(tmp_path):
    f = LU.RunFiles(str(tmp_path))
    for st in (200, 400):
        for i in range(2):
            f.append("eval_episodes.jsonl", dict(eval_step=st, episode=i))
        f.append("eval.jsonl", dict(step=st, kind="eval"))
    f.append("eval.jsonl", dict(step=450, kind="horizon"))
    f.close()
    f.truncate_after_step(450, {(200, "")})
    assert [r["eval_step"] for r in read_jsonl(tmp_path / "eval_episodes.jsonl")] == [200, 200]
    assert [r["step"] for r in read_jsonl(tmp_path / "eval.jsonl")] == [200, 450]
    assert [r["eval_step"] for r in read_jsonl(tmp_path / "eval_episodes.jsonl.discarded")] == [400, 400]


# ============================================================================== trainer (real envs, GPU or CPU)
NATURE = ["--games", "Breakout", "--net", "nature", "--anchor", "c51", "--wandb", "disabled", "--max-gpu-used-gb",
          "0", "--eval-games", "2", "--eval-max-steps", "60", "--log-every", "100", "--diag-every", "100",
          "--gradnorm-every", "200", "--replay-capacity", "3000", "--probe-windows", "8"]


def test_dms_counters_around_learning_start(tmp_path):
    """updates == 2 * max(0, t - 1600) at evaluation points 1600, 1601, 1603 and in the curve bins (real anchor,
    the production learning_starts of 1600)."""
    out = tmp_path / "out"
    p = _cli(NATURE + ["--seed", "1", "--steps", "1603", "--eval-points", "1600,1601,1603", "--out", out,
                       "--log-every", "1601"])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    root = out / "s1-lr0.0001"
    ev = read_jsonl(root / "eval.jsonl")
    assert [(e["step"], e["counters"]["updates"], e["counters"]["replay_samples"], e["counters"]["transitions"])
            for e in ev] == [(1600, 0, 0, 1600), (1601, 2, 512, 1601), (1603, 6, 1536, 1603)]
    curve = read_jsonl(root / "curve.jsonl")
    assert [(c["step"], c["counters"]["updates"]) for c in curve] == [(1600, 0), (1601, 2), (1603, 6)]
    eps = read_jsonl(root / "eval_episodes.jsonl")
    assert len(eps) == 3 * 2 and {e["eval_index"] for e in eps} == {0, 1, 2}
    e = eps[-1]
    assert e["game"] == "Breakout" and e["run_seed"] == 1 and e["head"] == "main" and e["counters"]["updates"] == 6
    assert e["termination"] in ("game_over", "truncation") and e["eval_step"] == 1603
    assert e["eval_env_seed"] == E.eval_seed(1, 0, 2) + e["episode"]   # study-2 seed rule without --eval-schedule
    conf = json.load(open(root / "config.json"))
    assert conf["cfg"]["n_tasks"] == 1 and conf["network"]["total"] == NATURE_TRUNK_COUNT + 932_634
    upd = read_jsonl(root / "diag_update.jsonl")
    assert [(u["eval_index"], u["updates_in_step"]) for u in upd] == [(0, 2), (1, 2)]
    assert set(upd[0]["update_l2"]) == {"encoder", "torso", "head/main"}
    assert all(v > 0 for v in upd[0]["update_l2"].values())


def test_dms_eval_and_hook_do_not_change_training(tmp_path):
    """Two deterministic runs that differ only in extra evaluation points (with the diagnostics hook) end with
    bitwise-identical learner state, replay and training episodes."""
    base = NATURE + ["--seed", "2", "--steps", "500", "--learning-starts", "200", "--deterministic", "--ckpt-replay"]
    pa = _cli(base + ["--eval-points", "300,400,500", "--out", tmp_path / "A", "--ckpt", tmp_path / "ckA",
                      "--diag-module", "tests.pmt.test_dms_core"])
    assert pa.returncode == 0, (pa.stdout + pa.stderr)[-4000:]
    pb = _cli(base + ["--eval-points", "500", "--out", tmp_path / "B", "--ckpt", tmp_path / "ckB"])
    assert pb.returncode == 0, (pb.stdout + pb.stderr)[-4000:]
    for fn in ("learner.npz", "replay_meta.npz"):
        with np.load(tmp_path / "ckA" / "ckpt-000000500" / fn) as za, \
                np.load(tmp_path / "ckB" / "ckpt-000000500" / fn) as zb:
            assert sorted(za.files) == sorted(zb.files)
            for f in za.files:
                assert np.array_equal(za[f], zb[f]), (fn, f)
    ra, rb = tmp_path / "A" / "s2-lr0.0001", tmp_path / "B" / "s2-lr0.0001"
    assert read_jsonl(ra / "episodes.jsonl") == read_jsonl(rb / "episodes.jsonl")
    assert len(read_jsonl(ra / "eval.jsonl")) == 3 and len(read_jsonl(rb / "eval.jsonl")) == 1
    hook = read_jsonl(ra / "hook.jsonl")
    assert [h["eval_index"] for h in hook] == [0, 1, 2] and all(h["same_for_same_key"] for h in hook)
    assert hook[0]["keys"] == ["act0", "done", "obs0", "obs1", "obs3", "rew", "task"]
    assert hook[0]["shapes"]["obs0"] == [64, 84, 84, 4] and hook[0]["tasks"] == [0]


def test_dms_two_checkpoints_interrupt_resume_no_duplicate_evals(tmp_path):
    ck, out = tmp_path / "ck", tmp_path / "out"
    base = NATURE + ["--seed", "1", "--learning-starts", "200", "--eval-schedule", "dms", "--eval-points",
                     "200,400,600,700", "--ckpt", ck, "--ckpt-replay", "--ckpt-every", "100", "--out", out]
    p = _cli(base + ["--steps", "700", "--stop-after", "450"])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    names = sorted(f for f in os.listdir(ck) if f.startswith("ckpt-"))
    assert names == ["ckpt-000000400", "ckpt-000000450"], names
    assert open(ck / "LATEST").read().strip() == "ckpt-000000450"
    assert sorted(os.listdir(ck / "milestones")) == ["step-200.npz", "step-400.npz"]
    with np.load(ck / "milestones" / "step-400.npz") as z:
        keys = [k for k in z.files if k not in ("seeds", "step")]
        assert keys and all(k.startswith("online/") for k in keys) and all(z[k].dtype == np.float32 for k in keys)
        assert int(z["step"]) == 400 and z[keys[0]].shape[0] == 1
    man = TR.latest_checkpoint(str(ck))
    host = man["host"]
    assert host["counters"] == dict(transitions=450, updates=500, replay_samples=128_000, updates_base=0,
                                    replay_count=450)
    assert host["completed_eval_indices"] == [0, 1] and host["restarts"] == 0
    assert host["eval_seed_schedule"]["1"]["sticky_off"][1] == [E.eval_seed_dms(1, "Breakout", 1, "sticky_off")]
    assert sorted(map(tuple, host["eval_conds_done"])) == [(200, "sticky_off"), (200, "sticky_on"),
                                                         (400, "sticky_off"), (400, "sticky_on")]
    # both retained checkpoints validate; a damaged newest one falls back to the previous one
    for n in names:
        TR.validate_checkpoint(str(ck), TR._read_manifest(str(ck), n))
    import shutil

    ck2 = tmp_path / "ck2"
    shutil.copytree(ck, ck2)
    with open(ck2 / "ckpt-000000450" / "learner.npz", "r+b") as f:
        f.seek(200)
        f.write(b"\x00" * 64)
    assert TR.latest_checkpoint(str(ck2), validate=True)["step"] == 400
    # resume to the end
    p = _cli(base + ["--steps", "700"])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    assert "resumed from ckpt-000000450" in p.stdout
    root = out / "s1-lr0.0001"
    eps = read_jsonl(root / "eval_episodes.jsonl")
    per = {}
    for e in eps:
        per.setdefault((e["eval_index"], e["condition"]), []).append(e["episode"])
    assert per == {(i, c): [0, 1] for i in range(4) for c in ("sticky_on", "sticky_off")}, per  # no dup., none missing
    assert [e["restarts"] for e in eps if e["eval_index"] >= 2] == [1] * 8
    assert all(e["eval_env_seed"] == E.eval_seed_dms(1, "Breakout", e["eval_index"], e["condition"]) + e["episode"]
               for e in eps)
    ev = read_jsonl(root / "eval.jsonl")
    assert [(e["step"], e["condition"]) for e in ev] == [(s_, c) for s_ in (200, 400, 600, 700)
                                                         for c in ("sticky_on", "sticky_off")]
    assert [e["counters"]["updates"] for e in ev] == [0, 0, 400, 400, 800, 800, 1000, 1000]
    man = TR.latest_checkpoint(str(ck))
    assert man["step"] == 700 and man["host"]["counters"]["updates"] == 1000 and man["host"]["restarts"] == 1
    assert sorted(f for f in os.listdir(ck) if f.startswith("ckpt-")) == ["ckpt-000000600", "ckpt-000000700"]
    assert sorted(os.listdir(ck / "milestones")) == [f"step-{s}.npz" for s in (200, 400, 600, 700)]
    # every frame chunk on disk is referenced by a retained checkpoint
    used = set()
    for n in ("ckpt-000000600", "ckpt-000000700"):
        used |= set(TR._read_manifest(str(ck), n)["chunks"])
    assert {f for f in os.listdir(ck) if f.startswith("frames-")} == used


def test_dms_impala_checkpoint_and_milestone_sizes(tmp_path, capsys):
    """Sizes for the storage plan: one IMPALA single-game milestone and a recovery checkpoint (learner + replay
    frames per transition, extrapolated to a full 100k replay)."""
    ck, out = tmp_path / "ck", tmp_path / "out"
    args = [a if a != "nature" else "impala" for a in NATURE]
    # learning_starts = steps: no optimiser update is needed for the sizes, and none runs (the pytest parent may
    # still hold GPU memory from in-process tests, so this subprocess must stay small)
    p = _cli(args + ["--seed", "1", "--steps", "600", "--learning-starts", "600", "--eval-schedule", "dms",
                     "--eval-points", "600", "--ckpt", ck, "--ckpt-replay", "--out", out])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    ms = os.path.getsize(ck / "milestones" / "step-600.npz") / 1e6
    d = ck / "ckpt-000000600"
    learner = os.path.getsize(d / "learner.npz") / 1e6
    other = sum(os.path.getsize(d / f) for f in os.listdir(d) if f != "learner.npz") / 1e6
    chunks = [f for f in os.listdir(ck) if f.startswith("frames-")]
    fr = sum(os.path.getsize(ck / f) for f in chunks) / 1e6
    with capsys.disabled():
        print(f"\n[dms] IMPALA single-game: milestone {ms:.1f} MB; checkpoint learner {learner:.1f} MB, replay meta "
              f"(600 transitions) {other:.2f} MB, frames {fr:.2f} MB for 600 transitions -> {fr / 600 * 1e5:.0f} MB "
              f"at 100k (compression level 1; real Breakout frames, early-game content)")


# ============================================================================== owner amendment A2: two conditions
def _pool_sticky(env):
    spec = getattr(env, "spec", None)
    c = getattr(spec, "config", None)
    if c is None:
        c = getattr(env, "config", None)
    return float(c["repeat_action_probability"] if isinstance(c, dict) else c.repeat_action_probability)


def test_dms_a2_conditions_reach_pools_and_resume_redoes_only_the_missing_one(tmp_path, monkeypatch):
    """Both conditions run at every point with distinct seeds and records; the evaluation pools really get sticky
    0.25 / 0; a preemption during sticky_off of point 1 makes the resume redo only sticky_off of point 1."""
    from tests.pmt.test_train_smoke import StubAnchor

    flag = tmp_path / "preempt-flag"
    monkeypatch.setenv("AE_PREEMPT_FLAG", str(flag))
    made, trigger = [], [True]
    orig = E.make_pool
    off1 = E.eval_seed_dms(1, "Breakout", 1, "sticky_off")

    def recording(game, seed, num_envs, mes, cfg=None, num_threads=1):
        env = orig(game, seed, num_envs, mes, cfg, num_threads)
        if num_envs > 1:                           # evaluation pools (training pools hold one env)
            made.append((int(seed), _pool_sticky(env)))
            if trigger[0] and seed == off1:
                flag.write_text("1")
        return env

    monkeypatch.setattr(E, "make_pool", recording)
    cfg = C.Config(anchor="pdc_mse_qr", L=2, M=8, games=("Breakout",), n_tasks=1, per_game=256, eval_schedule="dms",
                   eval_points_override=(200, 300), eval_conditions=("sticky_on", "sticky_off"), eval_games=2,
                   eval_max_steps=50, learning_starts=100, steps=400, replay_capacity=3000, ckpt_keep=2,
                   ckpt_at_eval=True, log_every=100, diag_every=0, gradnorm_every=0, probe_windows=8)
    mk = lambda: TR.Trainer(cfg, [1], out=str(tmp_path / "out"), ckpt_dir=str(tmp_path / "ck"), ckpt_replay=True,  # noqa
                            anchor=StubAnchor(cfg), wandb_mode="disabled", max_gpu_used_gb=None)
    r = mk().run()
    assert r["status"] == "preempted" and r["step"] == 300
    S = lambda i, c: E.eval_seed_dms(1, "Breakout", i, c)  # noqa: E731
    assert made == [(S(0, "sticky_on"), 0.25), (S(0, "sticky_off"), 0.0), (S(1, "sticky_on"), 0.25),
                    (S(1, "sticky_off"), 0.0)]
    host = TR.latest_checkpoint(str(tmp_path / "ck"))["host"]
    assert sorted(map(tuple, host["eval_conds_done"])) == [(200, "sticky_off"), (200, "sticky_on"),
                                                         (300, "sticky_on")]
    flag.unlink()
    trigger[0] = False
    made.clear()
    r = mk().run()
    assert r["status"] == "done"
    assert made == [(S(1, "sticky_off"), 0.0)]          # only the missing condition was evaluated again
    root = tmp_path / "out" / "s1-lr0.0001"
    eps = read_jsonl(root / "eval_episodes.jsonl")
    per = {}
    for e in eps:
        per.setdefault((e["eval_index"], e["condition"]), []).append((e["episode"], e["eval_env_seed"], e["sticky"]))
    assert per == {(i, c): [(j, S(i, c) + j, 0.25 if c == "sticky_on" else 0.0) for j in range(2)]
                   for i in range(2) for c in ("sticky_on", "sticky_off")}
    assert [e["restarts"] for e in eps if (e["eval_index"], e["condition"]) == (1, "sticky_off")] == [1, 1]
    ev = [e for e in read_jsonl(root / "eval.jsonl") if e["kind"] == "eval"]
    assert [(e["step"], e["condition"], e["sticky"]) for e in ev] == [
        (200, "sticky_on", 0.25), (200, "sticky_off", 0.0), (300, "sticky_on", 0.25), (300, "sticky_off", 0.0)]
    assert ev[3]["eval_env_seeds"] == [S(1, "sticky_off")]
    conf = json.load(open(root / "config.json"))
    assert conf["eval_seed_schedule"]["sticky_off"][1] == [S(1, "sticky_off")] and "50 * c" in conf["eval_seed_rule"]


def test_dms_a2_backfill_from_milestone(tmp_path):
    """The backfill evaluates a milestone (online parameters only) under a condition, appends source=backfill
    records, refuses duplicates, and reproduces the in-run evaluation of the same point and condition."""
    import shutil

    ck, out = tmp_path / "ck", tmp_path / "out"
    p = _cli(NATURE + ["--seed", "1", "--steps", "500", "--learning-starts", "200", "--eval-schedule", "dms",
                       "--eval-points", "300,500", "--eval-conditions", "sticky_on", "--ckpt", ck, "--ckpt-replay",
                       "--out", out])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    root = out / "s1-lr0.0001"
    ms = str(ck / "milestones" / "step-300.npz")
    sm = TR.backfill_eval(str(root), ms, "sticky_off")
    assert sm["source"] == "backfill" and sm["condition"] == "sticky_off" and sm["sticky"] == 0.0
    bf = [e for e in read_jsonl(root / "eval_episodes.jsonl") if e["source"] == "backfill"]
    assert [(e["eval_index"], e["episode"], e["eval_env_seed"]) for e in bf] == [
        (0, j, E.eval_seed_dms(1, "Breakout", 0, "sticky_off") + j) for j in range(2)]
    assert all(e["counters"]["inferred"] and e["counters"]["updates"] == 200 for e in bf)
    with pytest.raises(ValueError):
        TR.backfill_eval(str(root), ms, "sticky_off")
    with pytest.raises(ValueError):
        TR.backfill_eval(str(root), ms, "sticky_on")     # the run evaluated it already
    # reproduce the in-run sticky_on evaluation of step 300 in a fresh folder
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    shutil.copy(root / "config.json", fresh / "config.json")
    TR.backfill_eval(str(fresh), ms, "sticky_on")
    run_on = [(e["score"], e["length"], e["eval_env_seed"]) for e in read_jsonl(root / "eval_episodes.jsonl")
              if e["source"] == "train" and e["eval_index"] == 0]
    bf_on = [(e["score"], e["length"], e["eval_env_seed"]) for e in read_jsonl(fresh / "eval_episodes.jsonl")]
    assert bf_on == run_on and len(run_on) == 2
    # the script entry point
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src"), REPO, env.get("PYTHONPATH", "")])
    q = subprocess.run([sys.executable, "scripts/study3/backfill_eval.py", "--run-dir", str(root), "--milestone",
                        str(ck / "milestones" / "step-500.npz"), "--condition", "sticky_off"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=900)
    assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
    assert json.loads(q.stdout.strip().splitlines()[-1])["eval_index"] == 1
