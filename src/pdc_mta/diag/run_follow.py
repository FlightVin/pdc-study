"""Head-follow rollouts (owner H6, Q2): does a head act worse than the base when it controls the whole rollout?

The action-value check (run_qa) found that at states the base visits, a level head's one-step choice is as good as
the base's (the base policy takes over after that step). This check lets each head act for the whole rollout:
from the same states, K rollouts that follow the head's greedy policy until the first life loss / game over or
`--horizon` steps. If a level head's return here is below the base's, its weakness builds up over several steps
(it reaches states where its choices are poor); if it equals the base's, the score gap of the full evaluation
arises only on longer horizons than `--horizon`.

Writes per game `<raw>/<game>.npz` (resumable; returns and lengths per head) and `<out>/follow.json`: per game and head,
the mean discounted normalised return, its standard error, the mean length, the share of rollouts that end by a
life loss / game over before the horizon, and the switch rate (action changes per step).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .ale_env import GAMES, task_id
from .rollouts import EmulatorPool, RolloutConfig, run_rollouts
from .run_diag import _n_workers, warmup
from .states import load_states


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Head-follow rollouts (H6)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--anchor", type=int, required=True, choices=range(1, 8))
    p.add_argument("--games", nargs="+", default=["all"])
    p.add_argument("--states-dir", required=True, help="directory of <game>.npz saved states (earlier diagnostic)")
    p.add_argument("--n-states", type=int, default=30)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--heads", nargs="+", default=["all"])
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
    """(policies {head: JaxPolicy acting with that head}, n_levels, gbar)."""
    import jax

    from pdc_mta import anchors as A

    from .adapter import final_gbar, load_online_params, read_manifest, reader_from_head_specs
    from .policy import JaxPolicy

    man, cfg = read_manifest(ckpt)
    if A.coerce_config(cfg).anchor != int(anchor):
        raise ValueError(f"--anchor {anchor} but the checkpoint is anchor {cfg.anchor}")
    an = A.make(cfg)
    params = load_online_params(man, an, cfg, 0)
    level_of = {f"L{k}": k for k in range(1, cfg.L + 1)} if an.pdc else {}
    apply = jax.jit(an.net.apply)
    pols = {}
    for s in an.specs:
        reader = reader_from_head_specs(an.specs, acting=s.name, base=an.acting, level_of=level_of)
        pols[s.name] = JaxPolicy(apply, params, reader)
    order = [an.acting] + [h for h in pols if h != an.acting]
    return {h: pols[h] for h in order}, pols[an.acting].reader.n_levels, final_gbar(man["host"], cfg, 0)


def main(argv=None) -> int:
    a = parse_args(argv)
    pols, n_levels, gbar = load(a.ckpt, a.anchor)
    if a.heads != ["all"]:
        pols = {h: p for h, p in pols.items() if h in a.heads}
    P = _n_workers(a)
    S = max(1, -(-a.slots // P))
    cfg = RolloutConfig(K=a.K, horizon=a.horizon, n_levels=n_levels, eps=0.0, seed=a.seed)
    os.makedirs(a.raw, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    with EmulatorPool(P, S) as pool:
        for p in pols.values():
            warmup(p, pool.N)
        for game in a.games:
            path = os.path.join(a.raw, f"{game}.npz")
            if os.path.exists(path):
                print(f"[follow] {game}: done, skipped", flush=True)
                continue
            t0 = time.perf_counter()
            st = load_states(os.path.join(a.states_dir, f"{game}.npz"))
            n_all = len(st["state"])
            idx = np.unique(np.linspace(0, n_all - 1, min(a.n_states, n_all)).round().astype(int))
            sub = {"state": [st["state"][i] for i in idx]}
            sub.update({k: np.asarray(st[k])[idx] for k in ("obs", "lives", "step", "prev_action", "episode")})
            raw = dict(idx=idx, gbar=np.float64(gbar[game]))
            for h, p in pols.items():
                p.set_task(task_id(game))
                r = run_rollouts(pool, game, sub, p, gbar[game], cfg)
                raw[f"ret__{h}"] = r["returns"].astype(np.float32)
                raw[f"len__{h}"] = r["length"].astype(np.int32)
                raw[f"sw__{h}"] = r["switches"].astype(np.int32)
            tmp = path + ".tmp.npz"
            np.savez_compressed(tmp, **raw)
            os.replace(tmp, path)
            print(f"[follow] {game}: {len(pols)} heads, {len(idx)} states, K {a.K}; {time.perf_counter() - t0:.1f} s",
                  flush=True)
    res = {"meta": dict(anchor=a.anchor, ckpt=os.path.basename(os.path.normpath(a.ckpt)), n_states=a.n_states, K=a.K,
                        horizon=a.horizon, heads=list(pols)), "games": {}}
    for game in a.games:
        r = np.load(os.path.join(a.raw, f"{game}.npz"))
        g = {}
        first = next(iter(pols))
        base_ps = r[f"ret__{first}"].astype(np.float64).mean(1)
        for h in pols:
            ret = r[f"ret__{h}"].astype(np.float64)
            ln = r[f"len__{h}"]
            per_state = ret.mean(1)
            d = per_state - base_ps
            g[h] = dict(ret=float(ret.mean()), se=float(per_state.std(ddof=1) / np.sqrt(len(per_state))),
                        diff_vs_acting=float(d.mean()), diff_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                        length=float(ln.mean()), ended_early=float(np.mean(ln < a.horizon)))
            if f"sw__{h}" in r.files:   # action changes per decision step (H6: does the head dither?)
                g[h]["switch_rate"] = float((r[f"sw__{h}"] / np.maximum(ln - 1, 1)).mean())
        res["games"][game] = g
    with open(os.path.join(a.out, "follow.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
