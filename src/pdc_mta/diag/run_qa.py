"""Action-value diagnostic (owner amendment H6, 2026-11-22): does each head rank the 18 actions correctly?

For one trained network and each game:
1. States: the per-game states of the earlier diagnostic (`--states-dir/<game>.npz`) when they exist, else freshly
   collected with the acting head's greedy policy (as `run_diag`). `--n-states` of them, evenly spaced, are used for
   rollouts; up to `--feat-states` are used for the representation measures.
2. Ground truth: for every used state s and every action a, K rollouts that take a first (sticky actions apply),
   then follow the acting head's greedy policy, until the first life loss / game over or `--horizon` steps. The
   mean discounted normalised return estimates Q^pi(s, a), pi = the acting head's greedy policy. For the PDC
   anchors every level head is trained toward a target built from the base head's greedy actions, so all heads of
   the network estimate this same Q^pi (in expectation).
3. Predictions: every head's mean for all 18 actions at s; the shared-torso features at s (representation).

Writes per game `<raw>/<game>.npz` (resumable) and, at the end, `<out>/qa.json` with per-game summaries:
- per head: agreement of its argmax with the acting head's; regret vs the acting head's choice,
  mean_s [Q(s, a_acting) - Q(s, a_head)], in normalised units and in units of the GT action spread; regret vs the
  best GT action; the action-dependent prediction error (error minus its mean over actions), as an sd over actions,
  next to the GT's own sd over actions; Spearman rank correlation of head means with the GT over the 18 actions.
- representation (all states of the game, then pooled): effective rank srank_0.01 of the torso features, fraction
  of dormant units (mean |activation| / mean over units <= 0.025), feature norm.
The raw npz holds every rollout return, so any summary can be recomputed on the laptop.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .ale_env import GAMES, N_ACTIONS
from .rollouts import EmulatorPool, RolloutConfig, run_rollouts
from .run_diag import _n_workers, warmup
from .states import collect_states, load_states, save_states


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Action-value diagnostic (H6)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--anchor", type=int, required=True, choices=range(1, 8))
    p.add_argument("--games", nargs="+", default=["all"])
    p.add_argument("--states-dir", default=None, help="directory of <game>.npz saved states (earlier diagnostic)")
    p.add_argument("--n-states", type=int, default=40)
    p.add_argument("--feat-states", type=int, default=100)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--out", required=True)
    p.add_argument("--raw", required=True)
    a = p.parse_args(argv)
    games = [g for item in a.games for g in item.split(",") if g]
    a.games = list(GAMES) if games == ["all"] else games
    return a


def load(ckpt: str, anchor: int):
    """(policy, reader, gbar, features_fn(obs, task) -> (B, width)) of a trained run (as adapter.load_run)."""
    import jax
    import jax.numpy as jnp

    from pdc_mta import anchors as A

    from .adapter import final_gbar, load_online_params, read_manifest, reader_from_head_specs
    from .policy import JaxPolicy

    man, cfg = read_manifest(ckpt)
    if A.coerce_config(cfg).anchor != int(anchor):
        raise ValueError(f"--anchor {anchor} but the checkpoint is anchor {cfg.anchor}")
    an = A.make(cfg)
    params = load_online_params(man, an, cfg, 0)
    level_of = {f"L{k}": k for k in range(1, cfg.L + 1)} if an.pdc else {}
    reader = reader_from_head_specs(an.specs, acting=an.acting, base=an.acting, level_of=level_of)
    feats = jax.jit(an.net.features)

    def features(obs, task):
        t = jnp.full((obs.shape[0],), task, jnp.int32)
        return np.asarray(feats(params, obs, t), np.float64)

    return JaxPolicy(jax.jit(an.net.apply), params, reader), reader, final_gbar(man["host"], cfg, 0), features


def head_means(policy, reader, obs, chunk=32):
    """{head: (n, 18)} means of every head at the stacks obs (n, 84, 84, 4)."""
    n = obs.shape[0]
    out = {h: np.zeros((n, N_ACTIONS)) for h in reader.names}
    for lo in range(0, n, chunk):
        x = np.zeros((chunk,) + obs.shape[1:], np.uint8)
        m = min(chunk, n - lo)
        x[:m] = obs[lo:lo + m]
        o = policy.outputs(x)
        for h in reader.names:
            out[h][lo:lo + m] = np.asarray(reader.head_mean(h, o, np))[:m]
    return out


def srank(F, delta=0.01):
    s = np.linalg.svd(F, compute_uv=False)
    c = np.cumsum(s) / max(s.sum(), 1e-12)
    return int(np.searchsorted(c, 1.0 - delta) + 1)


def rep_stats(F):
    act = np.abs(F).mean(axis=0)
    score = act / max(act.mean(), 1e-12)
    return dict(srank=srank(F), dormant=float(np.mean(score <= 0.025)), norm=float(np.linalg.norm(F, axis=1).mean()),
                n=int(F.shape[0]))


def _spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def summarise(gt, means, acting):
    """Per-head summaries from the GT (n, 18, K) and the head means {h: (n, 18)}."""
    q = gt.mean(axis=2)                                   # (n, 18) GT action values
    q_sd = q.std(axis=1)                                  # GT spread over actions per state
    a_act = means[acting].argmax(axis=1)
    a_best = q.argmax(axis=1)
    rows = np.arange(q.shape[0])
    out = {"gt_action_sd": float(q_sd.mean()), "gt_best_minus_mean": float((q.max(1) - q.mean(1)).mean())}
    for h, m in means.items():
        a_h = m.argmax(axis=1)
        e = m - q
        e_dep = e - e.mean(axis=1, keepdims=True)
        reg_act = q[rows, a_act] - q[rows, a_h]
        reg_best = q[rows, a_best] - q[rows, a_h]
        out[h] = dict(
            agree=float(np.mean(a_h == a_act)),
            regret_vs_acting=float(reg_act.mean()),
            regret_vs_acting_per_sd=float(np.mean(reg_act / np.maximum(q_sd, 1e-9))),
            regret_vs_best=float(reg_best.mean()),
            err_action_sd=float(e_dep.std(axis=1).mean()),
            err_offset=float(e.mean()),
            pred_action_sd=float(m.std(axis=1).mean()),
            pred_gap=float(np.mean(np.sort(m, axis=1)[:, -1] - np.sort(m, axis=1)[:, -2])),
            spearman=float(np.nanmean([_spearman(m[i], q[i]) for i in rows])),
        )
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    policy, reader, gbar, features = load(a.ckpt, a.anchor)
    P = _n_workers(a)
    S = max(1, -(-a.slots // P))
    cfg = RolloutConfig(K=a.K, horizon=a.horizon, n_levels=reader.n_levels, eps=0.0, seed=a.seed)
    os.makedirs(os.path.join(a.raw, "states"), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    actions = list(range(N_ACTIONS))
    with EmulatorPool(P, S) as pool:
        warmup(policy, pool.N)
        for game in a.games:
            path = os.path.join(a.raw, f"{game}.npz")
            if os.path.exists(path):
                print(f"[qa] {game}: done, skipped", flush=True)
                continue
            t0 = time.perf_counter()
            sp = os.path.join(a.states_dir, f"{game}.npz") if a.states_dir else None
            if sp and os.path.exists(sp):
                st = load_states(sp)
                src = "reused"
            else:
                own = os.path.join(a.raw, "states", f"{game}.npz")
                if os.path.exists(own):
                    st = load_states(own)
                else:
                    st = collect_states(game, policy, a.feat_states, a.episodes, 0.001, a.seed)
                    save_states(own, st)
                src = "collected"
            n_all = len(st["state"])
            idx = np.unique(np.linspace(0, n_all - 1, min(a.n_states, n_all)).round().astype(int))
            sub = {"state": [st["state"][i] for i in idx]}
            sub.update({k: np.asarray(st[k])[idx] for k in ("obs", "lives", "step", "prev_action", "episode")})
            from .ale_env import task_id

            t_id = task_id(game)
            policy.set_task(t_id)
            roll = run_rollouts(pool, game, sub, policy, gbar[game], cfg, first_actions=actions)
            gt = roll["returns"].reshape(len(idx), N_ACTIONS, a.K)
            a0 = roll["a0"].reshape(len(idx), N_ACTIONS, a.K)
            assert (a0 == np.arange(N_ACTIONS)[None, :, None]).all(), "forced first action not taken"
            policy.set_task(t_id)
            means = head_means(policy, reader, np.asarray(sub["obs"]))
            F = features(np.asarray(st["obs"])[: a.feat_states], t_id)
            raw = dict(idx=idx, gt=gt.astype(np.float32), length=roll["length"].reshape(gt.shape).astype(np.int32),
                       gbar=np.float64(gbar[game]), states_source=src, F_mean=F.mean(0), F_absmean=np.abs(F).mean(0),
                       agent_steps=np.int64(roll["agent_steps"]), seconds=np.float64(roll["seconds"]))
            for h, m in means.items():
                raw[f"mean__{h}"] = m.astype(np.float32)
            rep = rep_stats(F)
            for k, v in rep.items():
                raw[f"rep__{k}"] = np.float64(v)
            np.save(os.path.join(a.raw, f"{game}.F.npy"), F.astype(np.float32))
            tmp = path + ".tmp.npz"
            np.savez_compressed(tmp, **raw)
            os.replace(tmp, path)
            print(f"[qa] {game}: {roll['agent_steps']} agent steps in {roll['seconds']:.1f} s; states {src} "
                  f"({len(idx)} used); total {time.perf_counter() - t0:.1f} s", flush=True)
    # summaries
    res = {"meta": dict(anchor=a.anchor, ckpt=os.path.basename(os.path.normpath(a.ckpt)), n_states=a.n_states, K=a.K,
                        horizon=a.horizon, acting=reader.acting, heads=list(reader.names)), "games": {}}
    Fs = []
    for game in a.games:
        r = np.load(os.path.join(a.raw, f"{game}.npz"))
        means = {h: r[f"mean__{h}"].astype(np.float64) for h in reader.names}
        g = summarise(r["gt"].astype(np.float64), means, reader.acting)
        g["rep"] = {k[5:]: float(r[k]) for k in r.files if k.startswith("rep__")}
        res["games"][game] = g
        Fs.append(np.load(os.path.join(a.raw, f"{game}.F.npy")).astype(np.float64))
    res["rep_pooled"] = rep_stats(np.concatenate(Fs, axis=0))
    with open(os.path.join(a.out, "qa.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
