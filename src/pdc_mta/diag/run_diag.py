"""Per-state W1/W2 diagnostic of one trained network (project.md §6.7; H1 C3: 100 states per game, K = 100).

Usage (on a GPU job; emulators on the job's CPU cores):
    python -m pdc_mta.diag.run_diag --ckpt <run checkpoint dir> --anchor <1..6> --games all --states 100 --K 100 \
        --horizon 500 --out <dir for the compact table> --raw <dir for per-state arrays>
    python -m pdc_mta.diag.run_diag --standin --anchor 5 --measure-rate [--games Pong]

Per game: saved states (`states.py`, cached in <raw>/states/<game>.npz), predictions at each state, K rollouts per
state (`rollouts.py`), per-state measures (`measure.py`), written to <raw>/<game>.npz. A game whose raw file exists is
skipped (resumable). After each game the compact table (<out>/table.csv, <out>/table.json) is rebuilt from the raw
files of all finished games of the selection.

`--measure-rate` runs one game with 5 states and prints one JSON line: the agent steps per second of the rollouts
(the dominant cost), the forward-only and emulator-only rates, and the time of each stage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .ale_env import GAMES
from .measure import KEYS, game_info, measure_states, modal_first_action, predictions, table_rows, write_tables
from .rollouts import EmulatorPool, RolloutConfig, _bucket, run_rollouts
from .states import collect_states, load_states, save_states

H1_AGENT_STEPS = 7.8e8   # project.md §6.7 item 8: 6 networks x 26 games x 100 states x 100 rollouts x 500 steps


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Per-state W1/W2 diagnostic (project.md §6.7)")
    p.add_argument("--ckpt", help="run checkpoint directory (see adapter.load_run)")
    p.add_argument("--anchor", type=int, required=True, choices=range(1, 7))
    p.add_argument("--games", nargs="+", default=["all"], help="'all' or game names (comma or space separated)")
    p.add_argument("--states", type=int, default=100)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--episodes", type=int, default=4, help="greedy episodes played per game to pick the states")
    p.add_argument("--max-episode-steps", type=int, default=27_000, help="episode limit while picking states")
    p.add_argument("--eps-collect", type=float, default=0.001)
    p.add_argument("--eps-rollout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="emulator processes (default: CPU cores of the job)")
    p.add_argument("--slots", type=int, default=256, help="concurrent rollouts per group (two groups)")
    p.add_argument("--gbar", help="JSON {game: final G_bar}; overrides the checkpoint's values")
    p.add_argument("--out")
    p.add_argument("--raw")
    p.add_argument("--standin", action="store_true", help="random-init stand-in network (tests, rate)")
    p.add_argument("--tiny", action="store_true", help="tiny stand-in network (unit tests only)")
    p.add_argument("--measure-rate", action="store_true")
    a = p.parse_args(argv)
    games = [g for item in a.games for g in item.split(",") if g]
    a.games = list(GAMES) if games == ["all"] else games
    for g in a.games:
        if g not in GAMES:
            p.error(f"unknown game {g}")
    if not a.measure_rate and not (a.out and a.raw):
        p.error("--out and --raw are required (except with --measure-rate)")
    if not a.standin and not a.ckpt:
        p.error("--ckpt is required unless --standin")
    return a


def build(a):
    """(policy, reader, gbar dict) for the stand-in or the real run."""
    from .policy import JaxPolicy

    if a.standin:
        from .standin import make_standin

        apply, params, reader = make_standin(a.anchor, seed=a.seed, tiny=a.tiny)
        gbar = {g: 1.0 for g in GAMES}
    else:
        from .adapter import load_run

        apply, params, reader, gbar = load_run(a.ckpt, a.anchor)
    if a.gbar:
        from .adapter import load_gbar

        gbar.update(load_gbar(a.gbar))
    return JaxPolicy(apply, params, reader), reader, gbar


def warmup(policy, N: int) -> float:
    """Compile the policy for every batch size the rollout loop can use. Returns seconds."""
    t = time.perf_counter()
    sizes = sorted({_bucket(n, N) for n in range(1, N + 1)})
    for b in sizes:
        policy.fetch(policy.dispatch(np.zeros((b, 84, 84, 4), np.uint8)))
    return time.perf_counter() - t


def _n_workers(a) -> int:
    if a.workers > 0:
        return a.workers
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def run_game(game, a, policy, reader, gbar, pool, cfg, states_path=None):
    """States, rollouts, predictions and measures of one game. Returns (raw dict, states, per-state, timings)."""
    t0 = time.perf_counter()
    if states_path and os.path.exists(states_path):
        st = load_states(states_path)
    else:
        st = collect_states(game, policy, a.states, a.episodes, a.eps_collect, a.seed,
                            max_episode_steps=a.max_episode_steps)
        if states_path:
            save_states(states_path, st)
    t1 = time.perf_counter()
    roll = run_rollouts(pool, game, st, policy, gbar[game], cfg)
    # Read every head at the first action the rollouts took (the GT is conditioned on it); keep the prediction
    # pass's own greedy action a0 to record agreement (they differ only at near-ties of the action means).
    a_roll = modal_first_action(roll["a0"])
    a0, rows = predictions(policy, reader, st["obs"], actions=a_roll)
    t2 = time.perf_counter()
    per_state = measure_states(reader, rows, roll["returns"], roll["levels"])
    t3 = time.perf_counter()
    raw = dict(a0=a0, a_measured=a_roll, step=st["step"], lives=st["lives"], episode=st["episode"], prev_action=st["prev_action"],
               episode_return=st["episode_return"], episode_length=st["episode_length"],
               returns=roll["returns"], levels=roll["levels"], length=roll["length"], end=roll["end"],
               a0_rollout=roll["a0"], gbar=np.float64(gbar[game]), agent_steps=np.int64(roll["agent_steps"]),
               seconds=np.float64(roll["seconds"]))
    for h, r in rows.items():
        raw[f"pred__{h}"] = r
    for (h, ref), d in per_state.items():
        for k in KEYS:
            raw[f"sum__{h}__{ref}__{k}"] = d[k]
    tim = dict(collect_s=t1 - t0, rollout_s=t2 - t1, measure_s=t3 - t2, roll=roll)
    return raw, st, per_state, tim


def per_state_from_raw(raw: dict) -> dict:
    out = {}
    for key in raw:
        if key.startswith("sum__"):
            _, h, ref, k = key.split("__")
            out.setdefault((h, ref), {})[k] = raw[key]
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    policy, reader, gbar = build(a)
    L = reader.n_levels
    P = _n_workers(a)
    S = max(1, -(-a.slots // P))
    if a.measure_rate:
        return measure_rate(a, policy, reader, gbar, P, S)
    cfg = RolloutConfig(K=a.K, horizon=a.horizon, n_levels=L, eps=a.eps_rollout, seed=a.seed)
    os.makedirs(os.path.join(a.raw, "states"), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    meta = dict(anchor=a.anchor, ckpt=os.path.basename(os.path.normpath(a.ckpt)) if a.ckpt else None,
                standin=a.standin, states=a.states, K=a.K, horizon=a.horizon, levels=L, episodes=a.episodes,
                max_episode_steps=a.max_episode_steps, eps_collect=a.eps_collect, eps_rollout=a.eps_rollout,
                seed=a.seed, workers=P,
                slots_per_group=P * S, heads=list(reader.names), acting=reader.acting, base=reader.base)
    todo = []
    for game in a.games:
        if os.path.exists(os.path.join(a.raw, f"{game}.npz")):
            print(f"[diag] {game}: done, skipped", flush=True)
        else:
            todo.append(game)
    if not todo:
        _write_table(a, reader, meta, gbar)
        return 0
    with EmulatorPool(P, S) as pool:
        warmup(policy, pool.N)
        for game in todo:
            path = os.path.join(a.raw, f"{game}.npz")
            raw, _, _, tim = run_game(game, a, policy, reader, gbar, pool, cfg,
                                      os.path.join(a.raw, "states", f"{game}.npz"))
            tmp = path + ".tmp.npz"
            np.savez_compressed(tmp, **raw)
            os.replace(tmp, path)
            r = tim["roll"]
            print(f"[diag] {game}: {r['agent_steps']} agent steps in {r['seconds']:.1f} s "
                  f"({r['agent_steps'] / max(r['seconds'], 1e-9):.0f}/s); collect {tim['collect_s']:.1f} s",
                  flush=True)
            _write_table(a, reader, meta, gbar)
    _write_table(a, reader, meta, gbar)
    return 0


def _write_table(a, reader, meta, gbar):
    rows, games = [], []
    for game in a.games:
        path = os.path.join(a.raw, f"{game}.npz")
        if not os.path.exists(path):
            continue
        with np.load(path) as z:
            raw = {k: z[k] for k in z.files}
        rows += table_rows(game, reader, per_state_from_raw(raw))
        roll = dict(end=raw["end"], length=raw["length"], a0=raw["a0_rollout"], returns=raw["returns"],
                    agent_steps=int(raw["agent_steps"]), seconds=float(raw["seconds"]))
        st = dict(episode_return=raw["episode_return"], episode_length=raw["episode_length"])
        info = game_info(game, roll, raw["a0"], st)
        info["gbar"] = float(raw["gbar"])
        games.append(info)
    write_tables(a.out, rows, games, meta)


def measure_rate(a, policy, reader, gbar, P, S) -> int:
    """One game, 5 states: print the pipeline's rates as one JSON line (project.md §6.7 item 8)."""
    from .policy import FnPolicy

    game = a.games[0] if len(a.games) == 1 else "Pong"
    a.states = 5
    cfg = RolloutConfig(K=a.K, horizon=a.horizon, n_levels=reader.n_levels, eps=a.eps_rollout, seed=a.seed)
    t0 = time.perf_counter()
    with EmulatorPool(P, S) as pool:
        t_pool = time.perf_counter() - t0
        t_compile = warmup(policy, pool.N)
        # forward-only rate on a full group
        x = np.zeros((pool.N, 84, 84, 4), np.uint8)
        tf = time.perf_counter()
        reps = 5
        for _ in range(reps):
            policy.fetch(policy.dispatch(x))
        fwd_rate = reps * pool.N / (time.perf_counter() - tf)
        raw, st, per_state, tim = run_game(game, a, policy, reader, gbar, pool, cfg)
        r = tim["roll"]
        # emulator-only rate: same states, constant action 0, no network
        const = FnPolicy(lambda o, t: {reader.acting: np.zeros((o.shape[0],) + _shape(reader), np.float32),
                                       reader.base: np.zeros((o.shape[0],) + _shape(reader, reader.base),
                                                             np.float32)}, reader)
        rc = run_rollouts(pool, game, st, const, 1.0, cfg)
    rate = r["agent_steps"] / max(r["seconds"], 1e-9)
    collect_steps = int(np.sum(st["episode_length"]))
    pipeline_s = tim["collect_s"] + tim["rollout_s"] + tim["measure_s"]
    res = dict(
        game=game, anchor=a.anchor, standin=a.standin, tiny=a.tiny, states=len(st["state"]), K=a.K,
        horizon=a.horizon, workers=P, slots_per_group=P * S,
        rollout_agent_steps=r["agent_steps"], rollout_seconds=round(r["seconds"], 3),
        agent_steps_per_s=round(rate, 1),
        main_wait_gpu_s=round(r["fetch_seconds"], 3), main_wait_workers_s=round(r["step_seconds"], 3),
        rom_load_s=round(r["load_seconds"], 3),
        forward_only_samples_per_s=round(fwd_rate, 1),
        emulator_only_agent_steps_per_s=round(rc["agent_steps"] / max(rc["seconds"], 1e-9), 1),
        collect_agent_steps=collect_steps, pipeline_s=round(pipeline_s, 3),
        pipeline_agent_steps_per_s=round((collect_steps + r["agent_steps"]) / max(pipeline_s, 1e-9), 1),
        collect_s=round(tim["collect_s"], 3), measure_s=round(tim["measure_s"], 3), compile_s=round(t_compile, 3),
        pool_start_s=round(t_pool, 3), total_s=round(time.perf_counter() - t0, 3),
        mean_rollout_length=float(r["length"].mean()),
        h1_upper_bound_hours_at_this_rate=round(H1_AGENT_STEPS / max(rate, 1e-9) / 3600.0, 2),
    )
    print(json.dumps(res), flush=True)
    return 0


def _shape(reader, name=None):
    h = reader.by_name[name or reader.acting]
    return (18,) if h.kind == "scalar" else (18, h.size)


if __name__ == "__main__":
    sys.exit(main())
