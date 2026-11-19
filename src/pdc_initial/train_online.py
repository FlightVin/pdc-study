"""Step 2 online: DQN-style learners (13 arms x S seeds) of one game, packed on one GPU. Spec §2-§4.

Writes compact curves to --out every --log-min minutes (harvested), and checkpoints + full episode logs to --ckpt.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np


def eps_at(t, warmup=20000, decay=250000, final=0.01):
    """Dopamine linearly_decaying_epsilon: 1.0 during warm-up, then linear to `final` over `decay` steps."""
    steps_left = decay + warmup - t
    bonus = np.clip((1.0 - final) * steps_left / decay, 0.0, 1.0 - final)
    return final + bonus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--arms", default="required")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--frames", type=float, default=5e6, help="environment frames per learner (agent steps x 4)")
    ap.add_argument("--capacity", type=int, default=1_000_000)
    ap.add_argument("--sticky", type=float, default=0.25)
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max-minutes", type=float, default=1e9, help="stop (partial) after this wall time")
    ap.add_argument("--log-min", type=float, default=5.0)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--eval-max-steps", type=int, default=60000, help="cap on eval agent steps per learner")
    ap.add_argument("--bin", type=int, default=50000, help="agent steps per curve bin")
    ap.add_argument("--warmup", type=int, default=20000)
    ap.add_argument("--algo", default="dqn", choices=["dqn", "flow", "passenger"],
                    help="flow = Design A (actor acts and bootstraps); passenger = Design B (Step 2 learner unchanged)")
    ap.add_argument("--bound-coef", type=float, default=1.0, help="flow actor bound loss weight (DECISIONS 02:35)")
    ap.add_argument("--sigma", type=float, default=0.3, help="flow SDE noise per Euler step")
    ap.add_argument("--clip", type=float, default=0.2, help="PPO clip epsilon (flow)")
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--G", type=int, default=8, help="chains per state for the PPO advantages")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    dev = jax.devices()[0]
    assert dev.platform == "gpu", f"no GPU in use: {jax.devices()}"           # babel-u9-20 fell back to CPU silently
    from pdc_initial.envs import Envs
    from pdc_initial.learner import Packed, FlowPacked, REQUIRED_ARMS, ARMS
    from pdc_initial.replay import Replay

    arms = REQUIRED_ARMS if args.arms == "required" else args.arms.split(",")
    for a in arms:
        assert a in ARMS, a
    seeds = [int(s) for s in args.seeds.split(",")]
    learners = [(a, s) for s in seeds for a in arms]
    n = len(learners)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.ckpt, exist_ok=True)
    T = int(args.frames // 4)
    t0 = time.time()

    envs = Envs(args.game, len(arms), seeds, sticky=args.sticky, stack=args.stack)   # paired env seeds across arms
    A = envs.n_actions
    if args.algo in ("flow", "passenger"):
        agent = FlowPacked(learners, A, stack=args.stack, sigma=args.sigma, clip=args.clip, actor_lr=args.actor_lr,
                           G=args.G, passenger=args.algo == "passenger", bound_coef=args.bound_coef)
    else:
        agent = Packed(learners, A, stack=args.stack)
    akey = jax.random.PRNGKey(777 + seeds[0])
    rng = np.random.default_rng(12345 + 100 * seeds[0])
    # per-learner streams seeded by the learner's seed only, one stream per purpose, so that arms with the same seed
    # share exploration coin flips and random actions (paired); head draws and replay draws have their own streams
    lrng = [np.random.default_rng([1000, s]) for (_, s) in learners]           # exploration
    hrng = [np.random.default_rng([2000, s]) for (_, s) in learners]           # acting-head draws (rand arms)
    rrng = [np.random.default_rng([3000, s]) for (_, s) in learners]           # replay index draws
    rb = Replay(n, args.capacity, rrng, stack=args.stack)
    H = agent.n_heads()
    act_rand = np.array([ARMS[a].act_rand for a, _ in learners])
    heads = np.array([hrng[i].integers(0, H[i]) if act_rand[i] == 1 else 0 for i in range(n)], np.int32)
    ep_off = np.zeros(n, np.int64)
    key = jax.random.PRNGKey(seeds[0])

    meta = dict(game=args.game, arms=arms, seeds=seeds, learners=learners, n_actions=int(A), frames=args.frames,
                agent_steps=T, capacity=args.capacity, sticky=args.sticky, stack=args.stack, algo=args.algo,
                sigma=args.sigma, clip=args.clip, actor_lr=args.actor_lr, G=args.G, bound_coef=args.bound_coef,
                device=str(dev), git=os.environ.get("AE_SHA", "unknown"), job=os.environ.get("SLURM_JOB_ID", ""))
    episodes = [[] for _ in range(n)]           # (t_end, return, length, truncated)
    losses = []                                 # (t, mean loss per learner, mean q per learner)
    timing = dict(act=0.0, env=0.0, write=0.0, sample=0.0, update=0.0)
    last_log = time.time()
    status = "running"

    def dump(final=False):
        nb = int(np.ceil(T / args.bin))
        curves = []
        for i, (a, s) in enumerate(learners):
            e = np.array(episodes[i]) if episodes[i] else np.zeros((0, 4))
            row = dict(arm=a, seed=s, n_episodes=len(e))
            if len(e):
                b = np.minimum((e[:, 0] // args.bin).astype(int), nb - 1)
                row["bin_mean"] = [float(e[b == k, 1].mean()) if (b == k).any() else None for k in range(nb)]
                row["bin_count"] = [int((b == k).sum()) for k in range(nb)]
                last = e[e[:, 0] > 0.9 * T]
                row["score_last10"] = float(last[:, 1].mean()) if len(last) else None
                row["n_last10"] = int(len(last))
                row["n_truncated"] = int(e[:, 3].sum())
            curves.append(row)
        L = np.array([l[1] for l in losses]) if losses else np.zeros((0, n))
        Q = np.array([l[2] for l in losses]) if losses else np.zeros((0, n))
        res = dict(meta=meta, t=int(t), status=status, elapsed_min=(time.time() - t0) / 60, timing=timing,
                   sps=t / max(1e-9, time.time() - t_loop), curves=curves,
                   loss_t=[l[0] for l in losses][::4], loss=L[::4].round(5).tolist(), q=Q[::4].round(4).tolist(),
                   actor=actor_log[::8])
        with open(os.path.join(args.out, "curves.json.tmp"), "w") as f:
            json.dump(res, f)
        os.replace(os.path.join(args.out, "curves.json.tmp"), os.path.join(args.out, "curves.json"))
        if final:
            with open(os.path.join(args.ckpt, "episodes.pkl"), "wb") as f:
                pickle.dump(dict(meta=meta, episodes=episodes, losses=losses), f)

    t = 0
    t_loop = time.time()
    loss_acc, q_acc, n_acc = np.zeros(n), np.zeros(n), 0
    extra, actor_log = {}, []
    while t < T:
        eps = eps_at(t, warmup=args.warmup)
        ta = time.time()
        obs = envs.obs.copy()
        if args.algo == "flow":
            akey, k = jax.random.split(akey)
            greedy = np.asarray(agent.act(jnp.asarray(obs), jnp.asarray(heads), k, "sde"))   # SDE-N1 acting
        elif args.algo == "passenger":                                                       # critic acts (Step 2)
            akey, k = jax.random.split(akey)
            greedy = np.asarray(agent.act(jnp.asarray(obs), jnp.asarray(heads), k, "greedy"))
        else:
            greedy = np.asarray(agent.act(jnp.asarray(obs), jnp.asarray(heads)))
        u = np.array([g.random() for g in lrng])
        ra = np.array([g.integers(0, A) for g in lrng])
        actions = np.where(u < eps, ra, greedy)
        tb = time.time()
        cur_frame = obs[:, :, :, -1]
        frames, rew, term, trunc, finished = envs.step(actions)
        tc = time.time()
        rb.write_all(cur_frame, actions, np.clip(rew, -1, 1), term.astype(np.float32), True, ep_off)
        done = term | trunc
        if done.any():
            ids = np.nonzero(done)[0]
            rb.write_all(frames[ids], 0, 0.0, 0.0, False, ep_off[ids] + 1, which=ids)
            for (i, ret, ln, tr) in finished:
                episodes[i].append((t + 1, ret, ln, int(tr)))
            ep_off[ids] = 0
            for i in ids:
                heads[i] = hrng[i].integers(0, H[i]) if act_rand[i] == 1 else 0
        ep_off[~done] += 1
        t += 1
        td = time.time()
        timing["act"] += tb - ta
        timing["env"] += tc - tb
        timing["write"] += td - tc
        if t > args.warmup and t % 4 == 0:
            idx = rb.sample_idx(32)
            batch = rb.gather(idx)
            te = time.time()
            key, k = jax.random.split(key)
            m = agent.update({k2: jnp.asarray(v) for k2, v in batch.items()}, k)
            if t % 1000 == 0:
                loss_acc = np.zeros(n)
                for f, mm in zip(agent.fams, m):
                    loss_acc[f["idx"]] = np.asarray(mm["loss"])
                    q_acc[f["idx"]] = np.asarray(mm["q"])
                    if "ratio_dev" in mm:
                        extra.setdefault("ratio_dev", np.zeros(n))[f["idx"]] = np.asarray(mm["ratio_dev"])
                        extra.setdefault("clipfrac", np.zeros(n))[f["idx"]] = np.asarray(mm["clipfrac"])
                        extra.setdefault("adv_abs", np.zeros(n))[f["idx"]] = np.asarray(mm["adv_abs"])
                        extra.setdefault("modal", np.zeros(n))[f["idx"]] = np.asarray(mm["modal"])
                        extra.setdefault("sat", np.zeros(n))[f["idx"]] = np.asarray(mm["sat"])
                if extra:
                    actor_log.append((t,) + tuple(extra[k3].round(5).tolist()
                                                  for k3 in ("ratio_dev", "clipfrac", "adv_abs", "modal", "sat")))
                losses.append((t, loss_acc.copy(), q_acc.copy()))
                assert np.all(np.isfinite(loss_acc)), f"non-finite loss at t={t}"
            tf = time.time()
            timing["sample"] += te - td
            timing["update"] += tf - te
        if t > args.warmup and t % 8000 == 0:
            agent.sync_targets()
        if time.time() - last_log > args.log_min * 60:
            dump()
            last_log = time.time()
            print(f"t={t} sps={t / (time.time() - t_loop):.1f} eps={eps:.3f} timing="
                  + json.dumps({k: round(v, 1) for k, v in timing.items()}), flush=True)
        if (time.time() - t0) / 60 > args.max_minutes:
            status = "partial_time_limit"
            break
    if status == "running":
        status = "complete"
    print(f"training ended: status={status} t={t}", flush=True)

    # ---- checkpoint (parameters only; Step 4 probes read these)
    st = jax.device_get(agent.state())
    with open(os.path.join(args.ckpt, "params.pkl"), "wb") as f:
        pickle.dump(dict(meta=meta, t=t, fams=[dict(name=fm["name"], idx=fm["idx"], arms=[a.name for a in fm["arms"]],
                                                    params=s["params"]) for fm, s in zip(agent.fams, st)]), f)
    dump(final=True)

    # ---- evaluation read: eps = 0.001, same acting rule, fresh episodes; records head means for F4
    res = json.load(open(os.path.join(args.out, "curves.json")))
    res["eval"] = {}
    for mode in (["greedy"] if args.algo == "dqn" else ["sde", "ode", "bo8", "greedy"]):   # flow, passenger: 4 reads
        ev = run_eval(agent, args, arms, seeds, learners, H, act_rand, hrng, jnp, mode)
        with open(os.path.join(args.ckpt, f"eval_trace_{mode}.pkl"), "wb") as f:
            pickle.dump(ev["trace"], f)
        res["eval"][mode] = ev["summary"]
        print(f"eval {mode} done", flush=True)
    res["status"] = status
    with open(os.path.join(args.out, "curves.json"), "w") as f:
        json.dump(res, f)
    print("done", flush=True)


def run_eval(agent, args, arms, seeds, learners, H, act_rand, hrng, jnp, mode="greedy"):
    import jax
    from pdc_initial.envs import Envs
    n = len(learners)
    rng = np.random.default_rng([4000, seeds[0]])
    ekey = jax.random.PRNGKey(4000 + seeds[0])
    envs = Envs(args.game, len(arms), seeds, sticky=args.sticky, stack=args.stack, eval_mode=True)
    heads = np.array([hrng[i].integers(0, H[i]) if act_rand[i] == 1 else 0 for i in range(n)], np.int32)
    rets = [[] for _ in range(n)]
    trace = [dict(m=[], a=[], r=[], ep=[]) for _ in range(n)]
    steps = np.zeros(n, np.int64)
    active = np.ones(n, bool)
    ep_id = np.zeros(n, np.int64)
    while active.any():
        obs = envs.obs.copy()
        o = jnp.asarray(obs)
        if args.algo in ("flow", "passenger"):
            ekey, k = jax.random.split(ekey)
            greedy = np.asarray(agent.act(o, jnp.asarray(heads), k, mode))
        else:
            greedy = np.asarray(agent.act(o, jnp.asarray(heads)))
        _, means = agent.features(o[:, None])
        means = np.asarray(means)[:, :, 0]                                         # [n, 5, A]
        actions = np.where(rng.random(n) < 0.001, rng.integers(0, envs.n_actions, size=n), greedy)
        _, rew, term, trunc, finished = envs.step(actions)
        for i in np.nonzero(active)[0]:
            trace[i]["m"].append(means[i, :, actions[i]].astype(np.float32))
            trace[i]["a"].append(int(actions[i]))
            trace[i]["r"].append(float(rew[i]))
            trace[i]["ep"].append(int(ep_id[i]))
        steps += active
        for (i, ret, ln, tr) in finished:
            if active[i]:
                rets[i].append((ret, ln, int(tr)))
                ep_id[i] += 1
                heads[i] = hrng[i].integers(0, H[i]) if act_rand[i] == 1 else 0
                if len(rets[i]) >= args.eval_episodes:
                    active[i] = False
        active &= steps < args.eval_max_steps
    summary = []
    for i, (a, s) in enumerate(learners):
        r = [x[0] for x in rets[i]]
        tr = trace[i]
        m = np.array(tr["m"]); rr = np.clip(np.array(tr["r"]), -1, 1); ep = np.array(tr["ep"])
        G = np.zeros_like(rr)                                                     # discounted clipped return-to-go
        acc = 0.0
        for k in range(len(rr) - 1, -1, -1):
            if k == len(rr) - 1 or ep[k + 1] != ep[k]:
                acc = 0.0
            acc = rr[k] + 0.99 * acc
            G[k] = acc
        done_mask = np.isin(ep, np.arange(len(rets[i])))                          # complete episodes only
        f4 = []
        for h in range(H[i]):
            if done_mask.sum() > 10:
                e = m[done_mask, h] - G[done_mask]
                f4.append(dict(head=h, bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                               corr=float(np.corrcoef(m[done_mask, h], G[done_mask])[0, 1])))
        summary.append(dict(arm=a, seed=s, eval_returns=r, eval_mean=float(np.mean(r)) if r else None,
                            n_eval=len(r), f4=f4))
        trace[i] = dict(m=m.astype(np.float16), G=G.astype(np.float32), ep=ep, a=np.array(tr["a"], np.int8))
    return dict(summary=summary, trace=trace)


if __name__ == "__main__":
    main()
