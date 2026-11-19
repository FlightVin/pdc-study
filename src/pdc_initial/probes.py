"""Step 4 feature measurements (PROJECT §4.3(b)).

build: roll out a common reference policy (one fixed checkpoint, the Step 2 `mse` learner of seed 0) in ale-py with the
  same preprocessing as envpool (verified: tools/check_preproc.py) and sticky actions implemented per frame by us, so the
  executed action and the RAM are known. Saves one probe set per game, the same for every arm.
eval: for each checkpointed learner, compute frozen penultimate features phi(s) on the probe set and report
  F1 held-out R^2 of a ridge probe phi -> discounted clipped return-to-go of the reference policy;
  F2 probes for hidden or semi-hidden variables: executed action at the last frame of the previous step (accuracy),
     reward within the next k agent steps and life loss within k steps (R^2 of a linear probe), RAM bytes (mean R^2);
  F3 feature health: effective rank srank_0.01 (Kumar et al. 2021), share of units inactive on every probe state,
     mean feature norm.
Splits are by episode (train on 70 % of the reference episodes, test on the rest).
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np

GAMMA = 0.99


def ale_env(game, seed):
    import envpool
    from ale_py import ALEInterface
    rom = [p for p in glob.glob(os.path.join(os.path.dirname(envpool.__file__), "**", "*.bin"), recursive=True)
           if os.path.basename(p).lower() == f"{game.lower()}.bin"][0]
    ale = ALEInterface()
    ale.setFloat("repeat_action_probability", 0.0)
    ale.setInt("frame_skip", 1)
    ale.setInt("random_seed", int(seed))
    ale.loadROM(rom)
    return ale


def build(args):
    import cv2
    import jax
    import jax.numpy as jnp
    from pdc_initial.nets import QNet
    from pdc_initial.learner import head_means, ARMS
    ck = pickle.load(open(args.ref_ckpt, "rb"))
    fam = [f for f in ck["fams"] if args.ref_arm in f["arms"]][0]
    j = fam["arms"].index(args.ref_arm)
    li = int(fam["idx"][j])
    assert ck["meta"]["learners"][li][1] == args.ref_seed, (ck["meta"]["learners"][li], args.ref_seed)
    p = jax.tree_util.tree_map(lambda x: x[j], fam["params"])
    A = ck["meta"]["n_actions"]
    net = QNet(A, fam["name"])
    base = ARMS[args.ref_arm].base
    q_fn = jax.jit(lambda o: head_means(net.apply(p, o), base)[0])
    ale = ale_env(args.game, args.seed)
    actions = ale.getMinimalActionSet()
    assert len(actions) == A
    rng = np.random.default_rng(args.seed)
    S, G_, EXE, R, LIFE, RAM, EP, CHOSEN = [], [], [], [], [], [], [], []
    for ep in range(args.episodes):
        ale.reset_game()
        ale.act(actions[0])                                   # envpool's single no-op frame at reset
        stack = np.zeros((84, 84, 4), np.uint8)
        prev_exe = 0
        buf = [np.zeros((210, 160), np.uint8), ale.getScreenGrayscale().copy()]
        stack[..., -1] = cv2.resize(np.maximum(buf[0], buf[1]), (84, 84), interpolation=cv2.INTER_AREA)
        rews, states, exes, lives, rams, chosen = [], [], [], [], [], []
        last_exe = 0
        for t in range(args.max_steps):
            states.append(stack.copy()); exes.append(last_exe); rams.append(ale.getRAM().copy())
            if rng.random() < args.eps:
                a = int(rng.integers(0, A))
            else:
                a = int(np.argmax(np.asarray(q_fn(jnp.asarray(stack[None])))[0]))
            chosen.append(a)
            r, frames, l0 = 0.0, [], ale.lives()
            for k in range(4):
                exe = prev_exe if rng.random() < args.sticky else a
                r += ale.act(actions[exe])
                prev_exe = exe
                if k >= 2:
                    frames.append(ale.getScreenGrayscale().copy())
                if ale.game_over():
                    break
            last_exe = prev_exe
            lives.append(int(ale.lives() < l0))
            rews.append(np.clip(r, -1, 1))
            if ale.game_over():
                break
            if len(frames) < 2:
                frames = [frames[-1]] * 2
            stack = np.concatenate([stack[..., 1:], cv2.resize(np.maximum(frames[0], frames[1]), (84, 84),
                                                               interpolation=cv2.INTER_AREA)[..., None]], -1)
        rews = np.array(rews, np.float32)
        G = np.zeros_like(rews); acc = 0.0
        for k in range(len(rews) - 1, -1, -1):
            acc = rews[k] + GAMMA * acc; G[k] = acc
        n = len(rews)
        S += states[:n]; G_ += list(G); EXE += exes[:n]; RAM += rams[:n]; EP += [ep] * n; CHOSEN += chosen[:n]
        R.append(rews); LIFE.append(np.array(lives))
        print(f"episode {ep}: {n} steps, clipped return {rews.sum():.0f}", flush=True)
    rw = np.concatenate(R); lf = np.concatenate(LIFE); ep = np.array(EP)
    fut = {}
    for k in (1, 5, 20):
        rk = np.zeros(len(rw)); lk = np.zeros(len(rw))
        for e in np.unique(ep):
            ii = np.nonzero(ep == e)[0]
            c_r, c_l = np.concatenate([[0], np.cumsum(rw[ii])]), np.concatenate([[0], np.cumsum(lf[ii])])
            hi = np.minimum(np.arange(len(ii)) + k, len(ii))
            rk[ii] = c_r[hi] - c_r[np.arange(len(ii))]; lk[ii] = c_l[hi] - c_l[np.arange(len(ii))]
        fut[f"rew_next{k}"], fut[f"life_next{k}"] = rk.astype(np.float32), (lk > 0).astype(np.float32)
    idx = np.sort(np.random.default_rng(0).choice(len(S), min(args.n_states, len(S)), replace=False))
    out = dict(s=np.array(S)[idx], G=np.array(G_, np.float32)[idx], exe=np.array(EXE)[idx], chosen=np.array(CHOSEN)[idx],
               ram=np.array(RAM)[idx], ep=ep[idx], **{k: v[idx] for k, v in fut.items()},
               meta=dict(game=args.game, ref_ckpt=args.ref_ckpt, ref_arm=args.ref_arm, ref_seed=args.ref_seed,
                         eps=args.eps, sticky=args.sticky, episodes=args.episodes, n_total=len(S)))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print(json.dumps(out["meta"]))


def _fit(Xtr, ytr, lam):
    A = np.c_[Xtr, np.ones(len(Xtr))]
    reg = lam * np.eye(A.shape[1]); reg[-1, -1] = 0.0
    return np.linalg.solve(A.T @ A + reg, A.T @ ytr)


def ridge_r2(X, y, tr, te, ep=None, lams=(0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)):
    """Ridge probe. Units with training s.d. below 1 % of the RMS s.d. are dropped. Features are centred on the training split and
    divided by ONE global scale (RMS training s.d. of the non-constant units), not per unit: per-unit standardisation blew up
    units that are almost silent on training states and active on test states (held-out R^2 down to -78, probe run
    11185207). With one scale, ridge shrinks low-variance units itself. The penalty is chosen on the last 25 % of
    the training episodes, then refit on all training data. Returns held-out R^2 (multi-output: mean over outputs)
    and the test predictions."""
    sd = X[tr].std(0)
    if not np.any(sd > 0):
        return float("nan"), np.zeros((te.sum(),) + y.shape[1:])
    scale = np.sqrt(np.mean(sd[sd > 0] ** 2))
    keep = sd > 1e-2 * scale                       # relative floor: near-silent units carry no training signal
    Xs = (X[:, keep] - X[tr][:, keep].mean(0)) / scale
    tr_i = np.nonzero(tr)[0]
    if ep is not None:
        e_tr = np.unique(ep[tr_i]); n_fit = max(1, int(round(0.75 * len(e_tr))))
        fit_m = np.isin(ep[tr_i], e_tr[:n_fit])
    else:
        fit_m = np.arange(len(tr_i)) < int(0.75 * len(tr_i))
    fi, vi = tr_i[fit_m], tr_i[~fit_m]

    def score(w, idx):
        pred = np.c_[Xs[idx], np.ones(len(idx))] @ w
        ss = ((y[idx] - y[idx].mean(0)) ** 2).sum(0)
        r2 = 1 - ((y[idx] - pred) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)
        return float(np.nanmean(r2)) if np.any(ss > 0) else float("nan"), pred
    best = max(lams, key=lambda l: np.nan_to_num(score(_fit(Xs[fi], y[fi], l), vi)[0], nan=-1e9)) if len(vi) else 1.0
    return score(_fit(Xs[tr_i], y[tr_i], best), np.nonzero(te)[0])


def srank(phi, delta=0.01):
    s = np.linalg.svd(phi, compute_uv=False)                  # uncentred, as Kumar et al. 2021
    c = np.cumsum(s) / s.sum()
    return int(np.searchsorted(c, 1 - delta) + 1)


def evaluate(args):
    import jax
    from pdc_initial.nets import QNet
    P = pickle.load(open(args.probe, "rb"))
    eps_ = np.unique(P["ep"]); n_tr = int(round(0.7 * len(eps_)))
    tr = np.isin(P["ep"], eps_[:n_tr]); te = ~tr
    rows = []
    for ckp in args.ckpts:
        ck = pickle.load(open(ckp, "rb"))
        A = ck["meta"]["n_actions"]; stack = ck["meta"].get("stack", 4)
        s = P["s"][..., -stack:]
        for fam in ck["fams"]:
            net = QNet(A, fam["name"])
            feat = jax.jit(jax.vmap(lambda p, o: net.apply(p, o)["phi"], in_axes=(0, None)))
            phis = np.concatenate([np.asarray(feat(fam["params"], s[i:i + 512])) for i in range(0, len(s), 512)], 1)
            for j, arm in enumerate(fam["arms"]):
                li = int(fam["idx"][j]); seed = ck["meta"]["learners"][li][1]
                X = phis[j].astype(np.float64)
                r = dict(ckpt=ckp, game=ck["meta"]["game"], algo=ck["meta"].get("algo", "dqn"), arm=arm, seed=seed,
                         t=ck["t"], stack=stack, sticky=ck["meta"]["sticky"])
                r["F1_return_r2"] = ridge_r2(X, P["G"], tr, te, P["ep"])[0]
                for k in (1, 5, 20):
                    r[f"F2_rew_next{k}_r2"] = ridge_r2(X, P[f"rew_next{k}"], tr, te, P["ep"])[0]
                    r[f"F2_life_next{k}_r2"] = ridge_r2(X, P[f"life_next{k}"], tr, te, P["ep"])[0]
                Y = np.eye(A)[P["exe"]]
                _, pr = ridge_r2(X, Y, tr, te, P["ep"])
                yt = P["exe"][te]; pa = pr.argmax(1)
                r["F2_exec_action_acc"] = float((pa == yt).mean())
                r["F2_exec_action_bal_acc"] = float(np.mean([(pa[yt == c] == c).mean() for c in np.unique(yt)]))
                r["F2_exec_action_majority"] = float(np.bincount(P["exe"][te], minlength=A).max() / te.sum())
                ram = P["ram"].astype(np.float64); var = ram[tr].std(0) > 0
                r["F2_ram_mean_r2"] = ridge_r2(X, ram[:, var], tr, te, P["ep"])[0] if var.any() else float("nan")
                r["F2_ram_n_bytes"] = int(var.sum())
                r["F3_srank"] = srank(X)
                r["F3_dead_frac"] = float((X.max(0) <= 0).mean())
                r["F3_norm"] = float(np.linalg.norm(X, axis=1).mean())
                rows.append(r)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "ckpt"}),
                      flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--game", required=True); b.add_argument("--ref-ckpt", required=True)
    b.add_argument("--ref-arm", default="mse"); b.add_argument("--ref-seed", type=int, default=0)
    b.add_argument("--episodes", type=int, default=10); b.add_argument("--max-steps", type=int, default=27000)
    b.add_argument("--eps", type=float, default=0.05); b.add_argument("--sticky", type=float, default=0.25)
    b.add_argument("--n-states", type=int, default=6000); b.add_argument("--seed", type=int, default=7)
    b.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--probe", required=True); e.add_argument("--ckpts", nargs="+", required=True)
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else evaluate(args)


if __name__ == "__main__":
    main()
