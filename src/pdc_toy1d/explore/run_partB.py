"""Part B measurements 1, 2 and 3 (project.md §5.3; 1-D sketch §8.5; brief p1d-explore "Measurements").

Usage (on a compute node, with ``src/`` on PYTHONPATH)::

    python -m pdc_toy1d.explore.run_partB --measure 1 --out OUT --raw RAW [--N 10 20] [--seeds 10] [--episodes 20000]
    python -m pdc_toy1d.explore.run_partB --measure 2 --out OUT --raw RAW [--N 10 20 40] [--T 0.02 0.05 0.2]
                                          [--arms exploiter egreedy count learned oracle actions] [--seeds 30]
                                          [--episodes 2000] [--fallback]
    python -m pdc_toy1d.explore.run_partB --measure 3 --out OUT --raw RAW [--variants a b] [--seeds 30]

Every batch writes one compact file to ``--out`` (all compact files of one measurement stay well under 1.5 MB) and
one file of raw per-run arrays to ``--raw``. Batches: measurement 1, one per N; measurement 2, one per (arm, N, T)
holding all of the arm's parameters x seeds; measurement 3, one per (variant, arm). A batch whose compact file exists
is skipped (unless ``--force``), so a requeued job resumes in seconds. Writes are atomic (temporary file, then rename).
Each compact file holds a ``meta`` JSON string with the settings, wall-clock seconds and environment steps.

Choices the spec leaves open (also in ``meta``):
- measurement 1: 20,000 episodes per run, exploring starts (uniform non-terminal start state and uniform first
  action, then the fixed pi), checkpoints every 2,000 episodes to show whether the levels are stable;
- measurement 3: a shared warm-up of 200 episodes (``--warmup``; uniform fork action for every arm, the critic learns
  as usual), then 2,000 episodes under the arm's own rule (``--episodes`` counts the episodes after the warm-up);
  T = 0.05;
- arm "oracle" is the data-consistent oracle (it expands only pairs the agent has taken, with their observed
  outcomes); "oracle_model" uses the true model. Measurement 2 runs "oracle_model" only when ``--arms`` names it;
  measurement 3 runs it by default (it is cheap there);
- seeds 0 .. n-1; the random stream of a run depends on (measurement, task, seed) only (common random numbers
  across arms and temperatures).

Mechanism-check options (DECISIONS 2026-11-20 13:30; brief p1d-mech). Each defaults to the registered behaviour:
``--q-step {const,1/n}`` (Q0 step; all measurements), ``--level-step X`` (level-logit step; default = the step 0.1),
``--fixed-q-target {none,exact}`` (measurement 1 only: the Q0 target table frozen at the exact Q^pi of each run's
fixed policy), ``--n-cand N`` (measurements 2 and 3: N >= 4 training candidates, the first 4 drawn as before; the
evaluation keeps 4). A non-default option requires ``--tag T``: every output file name then ends in ``_T`` and
``meta`` holds the tag and every option value. ``--tag`` may also mark a run that changes only existing options (for
example ``--warmup``). Without a tag, file names and every registered array and ``meta`` field stay as before; the
compact files of measurements 2 and 3 gain new arrays (``choice_mean``; m2 ``choice_run_blocks``; m3
``disagree_mean``, ``q_gap_fork``, ``coin_count_block`` and, for the learned arm with a warm-up, ``warm_w1`` and
``warm_w1_model``), and raw files hold every array that ``run_control`` returns.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time

import numpy as np

from pdc_wdist import categorical, normalize, w1

from . import agents as ag
from . import critic as cr
from .tasks import exact_q, fixed_right_policy, task_B, task_B2

KS = (1, 2, 4, 8)
ARM_PARAMS_M2 = {"exploiter": [0], "egreedy": [0], "count": [0.01, 0.1], "learned": [1, 2, 4, 8],
                 "oracle": [1, 2, 4, 8], "oracle_model": [1, 2, 4, 8], "actions": [1, 2, 4, 8]}
M2_DEFAULT_ARMS = ["exploiter", "egreedy", "count", "learned", "oracle", "actions"]
M3_K = (1, 2, 4)


def settings_meta(**extra) -> dict:
    return dict(n_atoms=cr.N_ATOMS, n_levels=cr.N_LEVELS, step=cr.STEP, target_every=cr.TARGET_EVERY,
                n_next=cr.N_NEXT, top_share=cr.TOP_SHARE, init_spread=cr.INIT_SPREAD, n_cand=ag.N_CAND,
                epsilon=ag.EPSILON, eval_every=ag.EVAL_EVERY, eval_episodes=ag.EVAL_EPISODES,
                commit_share=ag.COMMIT_SHARE, stream_base=ag.STREAM_BASE, numpy=np.__version__, **extra)


def save_npz(path: str, **arrays) -> None:
    """Atomic compressed npz write."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(buf.getvalue())
    os.replace(tmp, path)


def _suffix(level_init: str) -> str:
    return "" if level_init == "delta0" else f"_{level_init}"


# mechanism-check options and their registered defaults (DECISIONS 2026-11-20 13:30)
MECH_DEFAULTS = dict(q_step="const", level_step=None, fixed_q_target="none", n_cand=ag.N_CAND)
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def mech_options(args) -> dict:
    """The mechanism-check option values of ``args`` (registered defaults for any that are missing)."""
    return {k: getattr(args, k, v) for k, v in MECH_DEFAULTS.items()}


def non_default_options(args) -> list:
    """Names of the mechanism-check options whose value differs from the registered default."""
    return [k for k, v in mech_options(args).items() if v != MECH_DEFAULTS[k]]


def _tagged(name: str, args) -> str:
    tag = getattr(args, "tag", None)
    return f"{name}_{tag}" if tag else name


def _mech_meta(args) -> dict:
    """``meta`` fields of a tagged run: the tag and every option value (n_cand is the training value; the evaluation
    keeps ``eval_n_cand``). Empty for an untagged run, so its ``meta`` stays as registered."""
    if not getattr(args, "tag", None):
        return {}
    return dict(tag=args.tag, **mech_options(args), eval_n_cand=ag.N_CAND)


def m1_name(N: int, args) -> str:
    return _tagged(f"m1_N{N}{_suffix(args.level_init)}", args)


def m2_name(arm: str, N: int, T: float, args) -> str:
    return _tagged(f"m2_{arm}_N{N}_T{_tag(T)}{_suffix(args.level_init) if arm == 'learned' else ''}", args)


def m3_name(v: str, arm: str, args) -> str:
    return _tagged(f"m3_B2{v}_{arm}{_suffix(args.level_init) if arm == 'learned' else ''}", args)


def block_sums(x, every: int, n_blocks: int):
    """Sums of ``x`` [R, E] over blocks of ``every`` episodes as ``run_control`` assigns them (block of episode e =
    min(e // every, n_blocks - 1), so the last block keeps any remainder); [R, n_blocks]."""
    return np.add.reduceat(np.asarray(x), np.arange(n_blocks) * every, axis=1)


def coarse_run_share(share_block, ep_len, every: int, coarse: int = 100):
    """Per-run share over blocks of ``coarse`` episodes, step-weighted, from per-block shares ``share_block`` [R, V]
    (blocks of ``every`` episodes, as ``run_control`` reports them) and the episode lengths ``ep_len`` [R, E]. One
    block for the whole run when E is not a multiple of ``coarse``. Returns [R, n_coarse] float64."""
    R, V = share_block.shape
    E = ep_len.shape[1]
    steps = block_sums(ep_len.astype(np.int64), every, V).astype(np.float64)        # = run_control's step counts
    per = coarse // every if (E % coarse == 0 and coarse % every == 0 and V * every == E) else V
    nb = V // per
    num = (share_block.astype(np.float64) * steps).reshape(R, nb, per).sum(-1)
    den = steps.reshape(R, nb, per).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------------------------------------------------
# Measurement 1: spread check (policy evaluation)
# --------------------------------------------------------------------------------------------------------------------

def exact_gap_table(N: int, ps, ks=KS):
    """Exact laws of task B under "right with probability p": per (p, s, a, k) gap, mean and top-half mean, and the
    median gap over all non-terminal (s, a) pairs (project.md §4.5)."""
    t = task_B(N)
    sol = cr.ExactLevels(t)
    nt = t.nonterminal_states
    s0, a0 = np.repeat(nt, 2), np.tile([0, 1], nt.size)
    B = s0.size
    top = np.zeros((len(ps), nt.size, 2, len(ks)))
    mean = np.zeros_like(top)
    for i, p in enumerate(ps):
        pi = fixed_right_policy(t, p)
        q = exact_q(t, pi)
        for j, k in enumerate(ks):
            tp, mn = sol.stats(np.broadcast_to(q, (B,) + q.shape), np.broadcast_to(pi, (B,) + pi.shape), s0, a0, k)
            top[i, :, :, j] = tp.reshape(nt.size, 2)
            mean[i, :, :, j] = mn.reshape(nt.size, 2)
    gap = top - mean
    return dict(exact_top=top, exact_mean=mean, exact_gap=gap, table=np.median(gap.reshape(len(ps), -1, len(ks)), 1))


def measure1(args) -> None:
    ps = list(args.p)
    mo = mech_options(args)
    for N in args.N:
        name = m1_name(N, args)
        path = os.path.join(args.out, name + ".npz")
        if os.path.exists(path) and not args.force:
            _log(f"skip {name} (exists)")
            continue
        _log(f"start {name}")
        t0 = time.time()
        t = task_B(N)
        grid = cr.Grid.for_task(t)
        z = grid.z
        nt = t.nonterminal_states
        sol = cr.ExactLevels(t)
        seeds = np.arange(args.seed0, args.seed0 + args.seeds)
        nS = seeds.size
        ex = exact_gap_table(N, ps)
        pis_p = [fixed_right_policy(t, p) for p in ps]
        q_true = [exact_q(t, pi) for pi in pis_p]
        ckpts = [int(round(args.episodes * (c + 1) / args.checkpoints)) for c in range(args.checkpoints)]
        pis = np.stack([pis_p[i] for i in range(len(ps)) for _ in seeds])
        # --fixed-q-target exact: each run's Q0 target table is the exact Q^pi of its own fixed policy
        fixed = None
        if mo["fixed_q_target"] == "exact":
            fixed = np.stack([q_true[i] for i in range(len(ps)) for _ in seeds])
        out = ag.run_policy_evaluation(t, pis, np.tile(seeds, len(ps)), n_episodes=args.episodes, checkpoints=ckpts,
                                       stream_key=(1, N), levels_kept=KS, level_init=args.level_init,
                                       q_step=mo["q_step"], level_step=mo["level_step"], fixed_q_target=fixed)
        train_s = time.time() - t0
        # exact laws per (p, s, a, k) with the true Q^pi; projected fixed point
        ex_laws = {}
        proj_w1 = np.zeros((len(ps), nt.size, 2, len(KS)))
        proj_gap = np.zeros_like(proj_w1)
        for i, p in enumerate(ps):
            proj = cr.projected_level_tables(t, q_true[i], pis_p[i], grid)
            for si, s in enumerate(nt):
                for a in (0, 1):
                    for j, k in enumerate(KS):
                        v, m = sol.laws(q_true[i][None], pis_p[i][None], [s], [a], k)
                        d = normalize(v[0], m[0])
                        ex_laws[i, s, a, j] = d
                        pr = proj[k - 1, s, a]
                        proj_w1[i, si, a, j] = w1(categorical(z, pr), d)
                        proj_gap[i, si, a, j] = cr.grid_top_half_mean(pr, grid) - pr @ z
        shp = (len(ps), nS, nt.size, 2, len(KS))
        l_w1, l_gap, l_mean, o_w1 = (np.zeros(shp) for _ in range(4))
        C = len(ckpts)
        ck_w1 = np.zeros((len(ps), nS, C, len(KS)))
        ck_gap_err = np.zeros((len(ps), nS, C, len(KS)))
        q_err = np.zeros((len(ps), nS))
        for i in range(len(ps)):
            for si_, sd in enumerate(seeds):
                r = i * nS + si_
                q_err[i, si_] = np.abs(out["Q"][r][nt] - q_true[i][nt]).max()
                lv = out["levels"][r]                                         # [S, A, 4, n]
                top_l = cr.grid_top_half_mean(lv, grid)
                mean_l = lv @ z
                for si, s in enumerate(nt):
                    for a in (0, 1):
                        for j, k in enumerate(KS):
                            lp = categorical(z, lv[s, a, j])
                            l_w1[i, si_, si, a, j] = w1(lp, ex_laws[i, s, a, j])
                            l_gap[i, si_, si, a, j] = top_l[s, a, j] - mean_l[s, a, j]
                            l_mean[i, si_, si, a, j] = mean_l[s, a, j]
                            v, m = sol.laws(out["Q"][r][None], pis_p[i][None], [s], [a], k)
                            o_w1[i, si_, si, a, j] = w1(lp, normalize(v[0], m[0]))
                for c in range(C):
                    lvc = out["ckpt_levels"][r, c]
                    gap_c = cr.grid_top_half_mean(lvc, grid) - lvc @ z          # [S, A, 4]
                    for j in range(len(KS)):
                        ws = [w1(categorical(z, lvc[s, a, j]), ex_laws[i, s, a, j]) for s in nt for a in (0, 1)]
                        ck_w1[i, si_, c, j] = np.median(ws)
                        ck_gap_err[i, si_, c, j] = np.median(np.abs(gap_c[nt][:, :, j] - ex["exact_gap"][i][:, :, j]))
        meta = settings_meta(measure=1, N=N, p=ps, k=list(KS), seeds=seeds.tolist(), episodes=args.episodes,
                             checkpoints=ckpts, exploring_starts=True, level_init=args.level_init,
                             steps_max=int(out["steps"].max()), steps_total=int(out["steps"].sum()),
                             train_wall_s=train_s, wall_s=time.time() - t0)
        meta.update(_mech_meta(args))
        f32 = np.float32
        save_npz(path, meta=np.array(json.dumps(meta)), p=np.array(ps), k=np.array(KS), states=nt, seeds=seeds,
                 table=ex["table"], exact_gap=ex["exact_gap"], exact_mean=ex["exact_mean"], exact_top=ex["exact_top"],
                 proj_w1=proj_w1, proj_gap=proj_gap,
                 learned_w1=l_w1.astype(f32), learned_gap=l_gap.astype(f32), learned_mean=l_mean.astype(f32),
                 oracle_w1=o_w1.astype(f32), q_err=q_err.astype(f32), ckpt_episodes=np.array(ckpts),
                 ckpt_w1_median=ck_w1.astype(f32), ckpt_gap_abs_err_median=ck_gap_err.astype(f32))
        save_npz(os.path.join(args.raw, name + "_raw.npz"), meta=np.array(json.dumps(meta)),
                 Q=out["Q"], levels=out["levels"].astype(f32), ckpt_Q=out["ckpt_Q"], steps=out["steps"])
        _log(f"done {name}: wall {time.time() - t0:.1f} s, steps max {out['steps'].max()}; table (median exact gap):")
        for i, p in enumerate(ps):
            _log(f"  p={p}: " + "  ".join(f"{x:.3f}" for x in ex["table"][i]))


# --------------------------------------------------------------------------------------------------------------------
# Measurement 2: control on task B
# --------------------------------------------------------------------------------------------------------------------

def _tag(x: float) -> str:
    return f"{x:g}".replace(".", "p")


def measure2(args) -> None:
    Ns = args.N or ([10, 20] if args.fallback else [10, 20, 40])
    nseed = args.seeds or (10 if args.fallback else 30)
    seeds = np.arange(args.seed0, args.seed0 + nseed)
    mo = mech_options(args)
    for arm in args.arms:
        prm = ARM_PARAMS_M2[arm]
        for N in Ns:
            for T in args.T:
                name = m2_name(arm, N, T, args)
                path = os.path.join(args.out, name + ".npz")
                if os.path.exists(path) and not args.force:
                    _log(f"skip {name} (exists)")
                    continue
                _log(f"start {name}")
                t = task_B(N)
                params = np.repeat(prm, seeds.size)
                rs = np.tile(seeds, len(prm))
                out = ag.run_control(t, arm, params, T, rs, n_episodes=args.warmup + args.episodes,
                                     stream_key=(2, N), level_init=args.level_init, warmup=args.warmup,
                                     n_cand=mo["n_cand"], q_step=mo["q_step"], level_step=mo["level_step"])
                reached = out["ep_end_state"] == t.goal_state
                dc = ag.discovery_commitment(reached, out["eval_goal"])
                P, n = len(prm), seeds.size
                shape = lambda x: np.asarray(x).reshape(P, n)          # noqa: E731
                with np.errstate(invalid="ignore"):
                    gap_mean = np.nanmean(out["gap_block"].reshape(P, n, -1), axis=1) \
                        if np.isfinite(out["gap_block"]).any() else np.full((P, out["gap_block"].shape[1]), np.nan)
                meta = settings_meta(measure=2, arm=arm, N=N, T=T, params=list(map(float, prm)),
                                     seeds=seeds.tolist(), episodes=args.warmup + args.episodes,
                                     warmup=args.warmup, level_init=args.level_init,
                                     wall_s=out["wall_s"], lockstep_iters=int(out["lockstep_iters"]),
                                     steps_total=int(out["steps"].sum()), n_runs=int(rs.size))
                meta.update(_mech_meta(args))
                f32 = np.float32
                save_npz(path, meta=np.array(json.dumps(meta)), params=np.array(prm, dtype=float), seeds=seeds,
                         disc_time=shape(dc["disc_time"]), disc_event=shape(dc["disc_event"]),
                         commit_time=shape(dc["commit_time"]), commit_event=shape(dc["commit_event"]),
                         t2c_time=shape(dc["t2c_time"]), t2c_event=shape(dc["t2c_event"]),
                         final_eval_goal=shape(out["eval_goal"][:, -1]),
                         final_eval_return=shape(out["eval_return"][:, -1]),
                         train_goal_share=shape(reached.mean(axis=1)).astype(f32),
                         steps=shape(out["steps"]),
                         eval_goal_mean=(out["eval_goal"].reshape(P, n, -1).mean(1) / ag.EVAL_EPISODES).astype(f32),
                         eval_return_mean=out["eval_return"].reshape(P, n, -1).mean(1).astype(f32),
                         gap_mean=gap_mean.astype(f32),
                         disagree_mean=out["disagree_block"].reshape(P, n, -1).mean(1).astype(f32),
                         choice_mean=out["choice_block"].reshape(P, n, -1).mean(1).astype(f32),
                         choice_run_blocks=coarse_run_share(out["choice_block"], out["ep_len"],
                                                            ag.EVAL_EVERY).reshape(P, n, -1).astype(f32))
                save_npz(os.path.join(args.raw, name + "_raw.npz"), meta=np.array(json.dumps(meta)), params=params,
                         seeds=rs, **{k: v for k, v in out.items() if isinstance(v, np.ndarray)})
                _log(f"done {name}: wall {out['wall_s']:.1f} s, iters {out['lockstep_iters']}, steps "
                     f"{out['steps'].sum()}; discovered {dc['disc_event'].mean():.2f}, committed "
                     f"{dc['commit_event'].mean():.2f}")


# --------------------------------------------------------------------------------------------------------------------
# Measurement 3: choice or luck (task B2)
# --------------------------------------------------------------------------------------------------------------------

M3_ARMS = {"exploiter": [0], "learned": list(M3_K), "oracle": list(M3_K), "oracle_model": list(M3_K),
           "actions": list(M3_K)}


def measure3(args) -> None:
    seeds = np.arange(args.seed0, args.seed0 + (args.seeds or 30))
    mo = mech_options(args)
    for v in args.variants:
        t = task_B2(v)
        m = t.info["m"]
        safe_return = t.gamma ** (m - 1) * 1.0
        coin_mean = t.gamma ** (m - 1) * t.info["hi"] / 2
        for arm in args.arms3:
            # explorer depths: the sorted distinct --k values (default 1 2 4 gives the registered list; the mechanism
            # check C3 also needs k = 8, which the registered filter over M3_ARMS could not select)
            prm = M3_ARMS[arm] if arm == "exploiter" else sorted({int(k) for k in args.k})
            name = m3_name(v, arm, args)
            path = os.path.join(args.out, name + ".npz")
            if os.path.exists(path) and not args.force:
                _log(f"skip {name} (exists)")
                continue
            _log(f"start {name}")
            params = np.repeat(prm, seeds.size)
            rs = np.tile(seeds, len(prm))
            T = args.T[0] if args.T else 0.05
            W, E = args.warmup, args.episodes
            out = ag.run_control(t, arm, params, T, rs, n_episodes=W + E, stream_key=(3, ord(v)),
                                 level_init=args.level_init, warmup=W, n_cand=mo["n_cand"], q_step=mo["q_step"],
                                 level_step=mo["level_step"])
            P, n = len(prm), seeds.size
            coin = out["ep_first_action"] == t.coin_action                       # [R, W + E]
            post = coin[:, W:]
            ret_post = out["ep_return"][:, W:]
            last = min(500, E)
            blk = 100 if (W + E) % 100 == 0 else W + E
            blocks = coin.reshape(coin.shape[0], -1, blk).mean(-1)
            shape = lambda x: np.asarray(x).reshape(P, n)              # noqa: E731
            meta = settings_meta(measure=3, variant=v, arm=arm, T=T, params=list(map(float, prm)),
                                 seeds=seeds.tolist(), episodes=E, warmup=W, m=m, hi=t.info["hi"],
                                 safe_return=safe_return, coin_path_mean_return=coin_mean,
                                 level_init=args.level_init, wall_s=out["wall_s"],
                                 steps_total=int(out["steps"].sum()), last_episodes=last, block_episodes=blk)
            meta.update(_mech_meta(args))
            f32 = np.float32
            # mechanism-check arrays (C1 trace, C2 choice share, C3 warm-up W1); blocks of eval_every episodes
            V = out["choice_block"].shape[1]
            other = [b for b in range(t.n_actions) if b != t.coin_action and t.valid[t.start, b]][0]
            qs = out["q_snap"]
            mech = dict(disagree_mean=out["disagree_block"].reshape(P, n, -1).mean(1).astype(f32),
                        choice_mean=out["choice_block"].reshape(P, n, -1).mean(1).astype(f32),
                        q_gap_fork=(qs[:, :, t.start, t.coin_action] - qs[:, :, t.start, other]).reshape(P, n, V)
                        .astype(f32),
                        coin_count_block=block_sums(coin.astype(np.int16), ag.EVAL_EVERY, V).reshape(P, n, V))
            if "warm_w1" in out:
                mech.update(warm_w1=out["warm_w1"].reshape((P, n) + out["warm_w1"].shape[1:]).astype(f32),
                            warm_w1_model=out["warm_w1_model"].reshape((P, n) + out["warm_w1"].shape[1:]).astype(f32))
            save_npz(path, meta=np.array(json.dumps(meta)), params=np.array(prm, dtype=float), seeds=seeds,
                     coin_share_post=shape(post.mean(1)).astype(f32),
                     coin_share_last=shape(post[:, -last:].mean(1)).astype(f32),
                     coin_share_warmup=shape(coin[:, :W].mean(1) if W else np.full(coin.shape[0], np.nan)).astype(f32),
                     train_return_post=shape(ret_post.mean(1)).astype(f32),
                     train_return_last=shape(ret_post[:, -last:].mean(1)).astype(f32),
                     eval_coin_final=shape(out["eval_coin"][:, -1] / ag.EVAL_EPISODES).astype(f32),
                     eval_coin_last10=shape(out["eval_coin"][:, -10:].mean(1) / ag.EVAL_EPISODES).astype(f32),
                     eval_return_final=shape(out["eval_return"][:, -1]).astype(f32),
                     coin_share_blocks=blocks.reshape(P, n, -1).mean(1).astype(f32), **mech)
            save_npz(os.path.join(args.raw, name + "_raw.npz"), meta=np.array(json.dumps(meta)), params=params,
                     seeds=rs, **{k: v_ for k, v_ in out.items() if isinstance(v_, np.ndarray)})
            _log(f"done {name}: wall {out['wall_s']:.1f} s; coin share after warm-up by param: "
                 + ", ".join(f"{p_}: {x:.2f}" for p_, x in zip(prm, post.mean(1).reshape(P, n).mean(1))))


# --------------------------------------------------------------------------------------------------------------------

def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measure", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--out", required=True, help="directory for compact files")
    ap.add_argument("--raw", required=True, help="directory for raw per-run arrays")
    ap.add_argument("--N", type=int, nargs="+", default=None, help="line lengths (m1 default 10 20; m2 10 20 40)")
    ap.add_argument("--T", type=float, nargs="+", default=None, help="temperatures (m2 default 0.02 0.05 0.2; m3 0.05)")
    ap.add_argument("--p", type=float, nargs="+", default=[0.5, 0.7, 0.9, 0.99], help="m1 fixed policies")
    ap.add_argument("--arms", nargs="+", default=M2_DEFAULT_ARMS, choices=list(ARM_PARAMS_M2))
    ap.add_argument("--arms3", nargs="+", default=list(M3_ARMS), choices=list(M3_ARMS))
    ap.add_argument("--variants", nargs="+", default=["a", "b"], choices=["a", "b"])
    ap.add_argument("--k", type=int, nargs="+", default=list(M3_K), help="m3 depths (default 1 2 4; any of 1..8)")
    ap.add_argument("--seeds", type=int, default=None, help="number of seeds (m1 10, m2 30 or 10 with --fallback, m3 30)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes per run after the warm-up (m1 20000, m2 2000, m3 2000)")
    ap.add_argument("--warmup", type=int, default=None,
                    help="warm-up episodes with uniform actions before the arm's rule (m3 200, m2 0)")
    ap.add_argument("--checkpoints", type=int, default=10, help="m1 checkpoints")
    ap.add_argument("--fallback", action="store_true", help="m2: N in {10, 20} and 10 seeds (H1)")
    ap.add_argument("--level-init", default="delta0", choices=list(cr.LEVEL_INITS))
    ap.add_argument("--force", action="store_true", help="recompute batches whose compact file exists")
    # mechanism checks (DECISIONS 2026-11-20 13:30); a non-default value requires --tag
    ap.add_argument("--q-step", default="const", choices=list(cr.Q_STEPS), help="Q0 step: const (0.1) or 1/n(s, a)")
    ap.add_argument("--level-step", type=float, default=None, help="level-logit step (default: the step 0.1)")
    ap.add_argument("--fixed-q-target", default="none", choices=["none", "exact"],
                    help="m1 only: freeze the Q0 target table at the exact Q^pi of each run's policy")
    ap.add_argument("--n-cand", type=int, default=ag.N_CAND,
                    help="m2/m3: training candidates per step (>= 4; the first 4 drawn as registered)")
    ap.add_argument("--tag", default=None, help="appended to every output file name and stored in meta")
    a = ap.parse_args(argv)
    nd = non_default_options(a)
    if nd and not a.tag:
        ap.error("non-default option(s) " + ", ".join("--" + x.replace("_", "-") for x in nd) + " require --tag")
    if a.tag is not None and not TAG_RE.fullmatch(a.tag):
        ap.error(f"--tag must match {TAG_RE.pattern}; got {a.tag!r}")
    if a.fixed_q_target != "none" and a.measure != 1:
        ap.error("--fixed-q-target applies to measurement 1 only")
    if a.n_cand != ag.N_CAND and a.measure == 1:
        ap.error("--n-cand does not apply to measurement 1 (fixed-policy evaluation draws no candidates)")
    if a.n_cand < ag.N_CAND:
        ap.error(f"--n-cand must be >= {ag.N_CAND}")
    if a.level_step is not None and not a.level_step > 0:
        ap.error("--level-step must be > 0")
    if a.measure == 3 and not all(1 <= k <= cr.N_LEVELS for k in a.k):
        ap.error(f"--k values must lie in 1..{cr.N_LEVELS}")
    if a.warmup is None:
        a.warmup = 200 if a.measure == 3 else 0
    if a.measure == 1:
        if a.warmup:
            ap.error("--warmup does not apply to measurement 1 (fixed-policy evaluation)")
        a.N = a.N or [10, 20]
        a.seeds = a.seeds or 10
        a.episodes = a.episodes or 20000
    elif a.measure == 2:
        a.T = a.T or [0.02, 0.05, 0.2]
        a.episodes = a.episodes or 2000
    else:
        a.T = a.T or [0.05]
        a.episodes = a.episodes or 2000
    return a


def main(argv=None) -> int:
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.raw, exist_ok=True)
    {1: measure1, 2: measure2, 3: measure3}[a.measure](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
