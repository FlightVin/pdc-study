"""Evaluation and fixed-probe worker for one run (project.md §10, §11 "Every 250K").

Reads saved models (<run>/models/model-<step>.msgpack + .json) and writes, never touching training state:
  eval/eval-<step>-sticky<mode>.jsonl  one line per episode (raw score, clipped score, length, termination, seed)
  eval/eval-<step>-sticky<mode>.DONE    written after all episodes of that (step, mode)
  probe/probe-<step>.json               fixed-probe diagnostics under the model's normalizer scale
Evaluation: epsilon 0.001, sticky 0.25 and 0, 27,000-step cap, independent ALE instances and RNGs per episode.
Seeds are frozen functions of (game, mode, episode index): the same list for every method, training seed and
checkpoint; the final (10M) evaluation uses a disjoint list of 100 seeds per mode.

Usage: python -m atari_rescale.evaluate --game G --method M --seed S --run-root R [--follow]
"""
import argparse
import glob
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import targets as T
from .checkpoint import atomic_write_bytes, atomic_write_json
from .config import Config, EVAL_POINTS, seed_key
from .env import AtariEnv
from .learner import Learner

INTERMEDIATE, FINAL = "intermediate", "final"


def eval_seeds(game, mode, kind, n):
    return [seed_key("ars-eval", kind, game, f"{mode:.2f}", i) % (2 ** 31 - 1) for i in range(n)]


def run_episodes(learner, params, cfg, mode, seeds):
    """Lockstep episodes (independent envs); batched greedy forward pass. Returns per-episode records."""
    envs = [AtariEnv(cfg.game, s, mode, cfg.frame_skip, cfg.screen_size) for s in seeds]
    rngs = [np.random.default_rng(seed_key("ars-eval-act", s)) for s in seeds]
    n = len(envs)
    stacks = np.zeros((n, cfg.screen_size, cfg.screen_size, cfg.stack_size), np.uint8)
    for i, e in enumerate(envs):
        stacks[i, ..., -1] = e.reset()
    live = list(range(n))
    rec = [{"seed": int(seeds[i]), "episode": i, "return_raw": 0.0, "return_clipped": 0.0, "length": 0}
           for i in range(n)]
    na = envs[0].num_actions
    while live:
        q = np.asarray(learner.q_values(params, stacks[live]))
        nxt = []
        for j, i in enumerate(live):
            if rngs[i].random() <= cfg.epsilon_eval:
                a = int(rngs[i].integers(0, na))
            else:
                a = int(np.argmax(q[j]))
            obs, r, go, _ = envs[i].step(a)
            ri = rec[i]
            ri["return_raw"] += r
            ri["return_clipped"] += float(np.clip(r, -1.0, 1.0))
            ri["length"] += 1
            if go or ri["length"] >= cfg.max_episode_steps:
                ri["termination"] = "game_over" if go else "truncation"
                ri["frames"] = envs[i].frames
            else:
                stacks[i] = np.roll(stacks[i], -1, axis=-1)
                stacks[i, ..., -1] = obs
                nxt.append(i)
        live = nxt
    return rec


def probe_diagnostics(learner, cfg, online, target, alpha, probe):
    s, a, r_raw, s2, term = (probe[k] for k in ("state", "action", "reward", "next_state", "terminal"))
    logits, feats = learner.net.apply({"params": online}, s, return_features=True)
    out = {}
    for k, h in feats.items():
        h = np.asarray(h).reshape(h.shape[0], -1)
        out[f"act/{k}"] = {"mean": float(h.mean()), "std": float(h.std()), "zero_frac": float((h == 0).mean()),
                           "feature_spread": float(h.std(axis=0).mean())}
    f = np.asarray(feats["fc"], np.float64)
    fc = f - f.mean(0)
    ev = np.clip(np.linalg.eigvalsh(fc.T @ fc / max(len(f) - 1, 1)), 0, None)[::-1]
    p = ev / ev.sum() if ev.sum() > 0 else ev
    erank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())) if ev.sum() > 0 else None
    out["fc_cov"] = {"effective_rank": erank, "top_eigs": ev[:10].tolist(), "trace": float(ev.sum())}
    lg = np.asarray(logits)
    probs = jax.nn.softmax(logits, -1)
    q = np.asarray(jnp.sum(probs * learner.values, -1))
    qs = np.sort(q, -1)
    out["logit_std_mean"] = float(lg.std(-1).mean())
    out["q_mean"], out["q_std"] = float(q.mean()), float(q.std())
    out["action_gap_mean"] = float((qs[:, -1] - qs[:, -2]).mean())
    labels, aux = learner._targets(target, s2, jnp.asarray(alpha * r_raw, jnp.float32), jnp.asarray(term))
    out["alpha"] = float(alpha)
    st = np.asarray(aux["scalar_target"])
    out["scalar_target_q"] = np.quantile(st, [0, 0.05, 0.5, 0.95, 1]).tolist()
    if cfg.method == "c51":
        sh, pn = np.asarray(aux["shifted"]), np.asarray(aux["p_next"])
        out["c51_mass_below"] = float((pn * (sh < cfg.v_min)).sum(-1).mean())
        out["c51_mass_above"] = float((pn * (sh > cfg.v_max)).sum(-1).mean())
        out["c51_proj_err_abs_mean"] = float(np.abs(np.asarray(jnp.sum(labels * learner.values, -1)) - st).mean())
    else:
        out["hl_frac_below"], out["hl_frac_above"] = float((st < cfg.v_min).mean()), float((st > cfg.v_max).mean())
        out["hl_enc_err_abs_mean"] = float(np.abs(np.asarray(jnp.sum(labels * learner.values, -1)) - st).mean())
    return out


class Worker:
    def __init__(self, cfg: Config, run_root: str, probe_root: str):
        self.cfg, self.root = cfg, run_root
        self.dir = os.path.join(run_root, cfg.run_id)
        self.eval_dir, self.probe_dir = os.path.join(self.dir, "eval"), os.path.join(self.dir, "probe")
        os.makedirs(self.eval_dir, exist_ok=True)
        os.makedirs(self.probe_dir, exist_ok=True)
        self.probe_path = os.path.join(probe_root, f"{cfg.game}.npz")
        na = AtariEnv(cfg.game, 0, 0.0).num_actions
        self.learner = Learner(cfg, na)
        self.template = self.learner.init(jax.random.PRNGKey(0))["online"]
        self._probe = None

    def models(self):
        out = []
        for p in sorted(glob.glob(os.path.join(self.dir, "models", "model-*.msgpack"))):
            if os.path.exists(p + ".json"):
                out.append((int(os.path.basename(p)[6:16]), p))
        return out

    def load(self, path):
        import flax.serialization as fs
        with open(path, "rb") as fh:
            d = fs.msgpack_restore(fh.read())
        with open(path + ".json") as fh:
            meta = json.load(fh)
        return d["online"], d["target"], meta

    def pending(self):
        work = []
        for step, path in self.models():
            if step in EVAL_POINTS:
                for mode in self.cfg.eval_sticky_modes:
                    if not os.path.exists(self._eval_file(step, mode) + ".DONE"):
                        work.append(("eval", step, mode, path))
            if not os.path.exists(os.path.join(self.probe_dir, f"probe-{step:010d}.json")) and \
                    os.path.exists(self.probe_path):
                work.append(("probe", step, None, path))
        return work

    def _eval_file(self, step, mode):
        return os.path.join(self.eval_dir, f"eval-{step:010d}-sticky{mode:.2f}.jsonl")

    def do(self, kind, step, mode, path):
        online, target, meta = self.load(path)
        t0 = time.time()
        if kind == "eval":
            final = step == self.cfg.total_env_steps
            n = self.cfg.final_eval_episodes if final else self.cfg.eval_episodes
            seeds = eval_seeds(self.cfg.game, mode, FINAL if final else INTERMEDIATE, n)
            recs = run_episodes(self.learner, online, self.cfg, mode, seeds)
            lines = [json.dumps(dict(r, env_steps=step, sticky=mode, kind=FINAL if final else INTERMEDIATE,
                                     epsilon=self.cfg.epsilon_eval, run_id=self.cfg.run_id,
                                     config_hash=meta["config_hash"])) for r in recs]
            f = self._eval_file(step, mode)
            atomic_write_bytes(f, ("\n".join(lines) + "\n").encode())
            atomic_write_json(f + ".DONE", {"episodes": n, "seconds": time.time() - t0,
                                            "steps": sum(r["length"] for r in recs), "time": time.time(),
                                            "job": os.environ.get("SLURM_JOB_ID")})
        else:
            if self._probe is None:
                with np.load(self.probe_path) as z:
                    self._probe = {k: z[k] for k in z.files}
            out = probe_diagnostics(self.learner, self.cfg, online, target, meta["alpha"], self._probe)
            out.update(env_steps=step, seconds=time.time() - t0, probe_file=os.path.basename(self.probe_path),
                       probe_provenance=str(self._probe.get("provenance")))
            atomic_write_json(os.path.join(self.probe_dir, f"probe-{step:010d}.json"), out)

    def loop(self, follow=True, poll=60):
        while True:
            work = self.pending()
            for w in work:
                self.do(*w)
            done = os.path.exists(os.path.join(self.dir, "TRAIN_DONE")) and os.path.exists(self.probe_path)
            if done and not self.pending():
                atomic_write_json(os.path.join(self.dir, "EVAL_DONE"), {"time": time.time(),
                                                                        "job": os.environ.get("SLURM_JOB_ID")})
                return
            if not follow:
                return
            if not work:
                time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--probe-root", default=None)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args(argv)
    cfg = Config(game=a.game, method=a.method, seed=a.seed, **json.loads(a.override))
    Worker(cfg, a.run_root, a.probe_root or os.path.join(a.run_root, "probes")).loop(follow=a.follow)


if __name__ == "__main__":
    main()
