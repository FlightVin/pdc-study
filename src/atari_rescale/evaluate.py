"""Evaluation and fixed-probe worker for one run (project.md §10, §11 "Every 250K").

Reads saved models (<run>/models/model-<step>.msgpack + .json) and writes, never touching training state:
  eval/eval-<step>-sticky<mode>.jsonl  one line per episode (raw score, clipped score, length, termination, seed)
  eval/eval-<step>-sticky<mode>.DONE    written after all episodes of that (step, mode)
  probe/probe-<step>.json               fixed-probe diagnostics under the model's normalizer scale
Evaluation: epsilon 0.001, sticky 0.25 and 0, 27,000-step cap, independent ALE instances and RNGs per episode.
Seeds are frozen functions of (kind, game, mode, episode index): the same list for every method, training seed and
checkpoint. 100-episode evaluations per mode use disjoint lists: kind "final" at 10M (the completed study's list) and
kind "final50m" at 50M (the extension's final model). Intermediate points use kind "intermediate" (10 episodes).
Main evaluation is mean-based for every run, upper-tail runs included (upper-tail amendment §10): it uses
learner.q_values, never learner.behavior_scores. PDC acts on its base head everywhere above (its main score).
In addition, at the final model (max(EVAL_POINTS) = 50M) each PDC level k acts greedily on its own mean as a
DIAGNOSTIC readout (extension §7), cfg.eval_episodes (10) episodes per sticky mode,
seed list kind "aux50m" shared across levels and runs:
  eval/auxlevel<k>-<step>-sticky<mode>.jsonl (+ .DONE), records labelled kind "aux50m_diagnostic", head k.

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
from .config import Config, EVAL_POINTS, FINAL_EVAL_POINTS, seed_key
from .env import AtariEnv
from .learner import LN_LAYERS, Learner, ln_activation_stats
from . import retention


def to_py_dict(d):
    """jnp values -> JSON values; non-finite -> None (never 0)."""
    out = {}
    for k, v in d.items():
        a = np.asarray(v, np.float64)
        f = lambda x: float(x) if np.isfinite(x) else None
        out[k] = f(a) if a.ndim == 0 else [f(x) for x in a.ravel()]
    return out

INTERMEDIATE, FINAL = "intermediate", "final"
AUX_SEEDS, AUX_KIND, AUX_STEP = "aux50m", "aux50m_diagnostic", max(EVAL_POINTS)


def eval_seeds(game, mode, kind, n):
    return [seed_key("ars-eval", kind, game, f"{mode:.2f}", i) % (2 ** 31 - 1) for i in range(n)]


def run_episodes(learner, params, cfg, mode, seeds, q_fn=None):
    """Lockstep episodes (independent envs); batched greedy forward pass. Returns per-episode records.
    q_fn(params, states) -> [n, A] action values; default learner.q_values (the base head for PDC)."""
    q_fn = learner.q_values if q_fn is None else q_fn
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
        q = np.asarray(q_fn(params, stacks[live]))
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
                stacks[i, ..., :-1] = stacks[i, ..., 1:]
                stacks[i, ..., -1] = obs
                nxt.append(i)
        live = nxt
    return rec


def probe_diagnostics(learner, cfg, online, target, alpha, probe):
    s, a, r_raw, s2, term = (probe[k] for k in ("state", "action", "reward", "next_state", "terminal"))
    logits, feats = learner.net.apply({"params": online}, s, return_features=True)
    out = {}
    for k in ("conv1", "conv2", "conv3", "fc"):                    # post-ReLU activations (both archs)
        h = feats[k]
        h = np.asarray(h).reshape(h.shape[0], -1)
        out[f"act/{k}"] = {"mean": float(h.mean()), "std": float(h.std()), "zero_frac": float((h == 0).mean()),
                           "feature_spread": float(h.std(axis=0).mean())}
    if cfg.arch == "layernorm":                                    # amendment §11 activation statistics
        out.update(to_py_dict(ln_activation_stats(feats["ln"])))
        for ln in LN_LAYERS:
            for prm in ("gain", "bias"):
                v = np.asarray(online[ln][prm])
                out[f"ln/{ln}/{prm}_q"] = np.quantile(v, [0, 0.05, 0.5, 0.95, 1]).tolist()
    elif cfg.arch != "plain":
        raise ValueError(f"unknown arch {cfg.arch!r}")
    f = np.asarray(feats["fc"], np.float64)
    fc = f - f.mean(0)
    ev = np.clip(np.linalg.eigvalsh(fc.T @ fc / max(len(f) - 1, 1)), 0, None)[::-1]
    p = ev / ev.sum() if ev.sum() > 0 else ev
    erank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())) if ev.sum() > 0 else None
    out["fc_cov"] = {"effective_rank": erank, "top_eigs": ev[:10].tolist(), "trace": float(ev.sum())}
    pdc = cfg.method == "pdc"
    if cfg.method not in ("c51", "hlgauss", "pdc"):
        raise ValueError(f"unknown method {cfg.method!r}")
    all_logits = logits
    if pdc:
        logits = logits[:, :, 0]                       # base head [B, A, N]; levels are reported below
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
    else:                                              # hlgauss, or the PDC base head (labels[:, 0] = H(y))
        base_labels = labels[:, 0] if pdc else labels
        out["hl_frac_below"], out["hl_frac_above"] = float((st < cfg.v_min).mean()), float((st > cfg.v_max).mean())
        out["hl_enc_err_abs_mean"] = float(np.abs(np.asarray(jnp.sum(base_labels * learner.values, -1)) - st).mean())
    if pdc:
        qh = np.asarray(learner.head_means(jax.nn.softmax(all_logits, -1)))     # [B, A, H], own value vectors
        greedy0 = qh[:, :, 0].argmax(-1)
        for k in range(1, cfg.pdc_levels + 1):
            diff = qh[:, :, k] - qh[:, :, 0]                                    # identical (s, a) inputs
            out[f"pdc/level{k}/q_mean"] = float(qh[:, :, k].mean())
            out[f"pdc/level{k}/minus_base_mean"] = float(diff.mean())
            out[f"pdc/level{k}/minus_base_abs_mean"] = float(np.abs(diff).mean())
            out[f"pdc/level{k}/greedy_agreement"] = float((qh[:, :, k].argmax(-1) == greedy0).mean())
            out[f"pdc/level{k}/proj_change_abs_mean"] = float(np.abs(
                np.asarray(jnp.sum(labels[:, k] * learner.support, -1)) - np.asarray(aux["pre_mean"][:, k - 1])).mean())
    if cfg.method in ("c51", "pdc"):
        out.update(upper_tail_probe(learner, cfg, all_logits))
    return out


# Production upper-tail parameters (amendment §4): beta, rho, PDC level k. Controls are probed with these values.
PRODUCTION_UT = (1.0, 0.5, 4)


def upper_tail_probe(learner, cfg, logits):
    """Upper-tail behavior quantities on the fixed probe states (amendment §11), from the online logits already
    computed for the probe (offline: no RNG, no training state, no effect on any action). Upper-tail runs use their
    configured beta/rho/k; mean-behavior controls use the production values and are labelled as what the upper-tail
    rule WOULD choose (their training actions use the mean)."""
    ut = cfg.behavior == "upper_tail"
    beta, rho, level = (cfg.ut_beta, cfg.ut_rho, cfg.pdc_behavior_level) if ut else PRODUCTION_UT
    parts = learner.ut_parts(logits, beta, rho, level)
    out = to_py_dict(learner.ut_summary(parts, rho))
    na = parts["q"].shape[-1]
    a_s, a_m = np.asarray(jnp.argmax(parts["score"], -1)), np.asarray(jnp.argmax(parts["q"], -1))
    out["ut/mean_action_counts"] = np.bincount(a_m, minlength=na).tolist()
    out["ut/upper_tail_action_counts"] = np.bincount(a_s, minlength=na).tolist()
    out["ut/params"] = {"beta": float(beta), "rho": float(rho),
                        "pdc_behavior_level": int(level) if cfg.method == "pdc" else None}
    out["ut/role"] = ("configured training behavior rule" if ut else
                      "control: what the upper-tail rule would choose (not used for acting)")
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
            if self.cfg.method == "pdc" and step == AUX_STEP:
                for k in range(1, self.cfg.pdc_levels + 1):
                    for mode in self.cfg.eval_sticky_modes:
                        if not os.path.exists(self._aux_file(k, step, mode) + ".DONE"):
                            work.append((f"auxlevel{k}", step, mode, path))
        return work

    def _eval_file(self, step, mode):
        return os.path.join(self.eval_dir, f"eval-{step:010d}-sticky{mode:.2f}.jsonl")

    def _aux_file(self, head, step, mode):
        return os.path.join(self.eval_dir, f"auxlevel{head}-{step:010d}-sticky{mode:.2f}.jsonl")

    def do(self, kind, step, mode, path):
        online, target, meta = self.load(path)
        t0 = time.time()
        if kind.startswith("auxlevel"):
            # PDC diagnostic readout: level `head` acts greedily on its own mean (never the main score).
            head = int(kind[len("auxlevel"):])
            assert self.cfg.method == "pdc" and 1 <= head <= self.cfg.pdc_levels and step == AUX_STEP
            n = self.cfg.eval_episodes
            seeds = eval_seeds(self.cfg.game, mode, AUX_SEEDS, n)
            q_fn = lambda p, x: self.learner.q_values_head(p, x, head=head)
            recs = run_episodes(self.learner, online, self.cfg, mode, seeds, q_fn=q_fn)
            lines = [json.dumps(dict(r, env_steps=step, sticky=mode, kind=AUX_KIND, head=head, seed_list=AUX_SEEDS,
                                     epsilon=self.cfg.epsilon_eval, run_id=self.cfg.run_id,
                                     config_hash=meta["config_hash"])) for r in recs]
            f = self._aux_file(head, step, mode)
            atomic_write_bytes(f, ("\n".join(lines) + "\n").encode())
            atomic_write_json(f + ".DONE", {"episodes": n, "head": head, "kind": AUX_KIND,
                                            "seconds": time.time() - t0, "steps": sum(r["length"] for r in recs),
                                            "time": time.time(), "job": os.environ.get("SLURM_JOB_ID")})
        elif kind == "eval":
            kind = FINAL_EVAL_POINTS.get(step, INTERMEDIATE)
            n = self.cfg.final_eval_episodes if kind != INTERMEDIATE else self.cfg.eval_episodes
            seeds = eval_seeds(self.cfg.game, mode, kind, n)
            recs = run_episodes(self.learner, online, self.cfg, mode, seeds)
            lines = [json.dumps(dict(r, env_steps=step, sticky=mode, kind=kind,
                                     epsilon=self.cfg.epsilon_eval, run_id=self.cfg.run_id,
                                     config_hash=meta["config_hash"])) for r in recs]
            f = self._eval_file(step, mode)
            atomic_write_bytes(f, ("\n".join(lines) + "\n").encode())
            atomic_write_json(f + ".DONE", {"episodes": n, "seconds": time.time() - t0,
                                            "steps": sum(r["length"] for r in recs), "time": time.time(),
                                            "job": os.environ.get("SLURM_JOB_ID")})
        elif kind == "probe":
            if self._probe is None:
                with np.load(self.probe_path) as z:
                    self._probe = {k: z[k] for k in z.files}
            out = probe_diagnostics(self.learner, self.cfg, online, target, meta["alpha"], self._probe)
            out.update(env_steps=step, seconds=time.time() - t0, probe_file=os.path.basename(self.probe_path),
                       probe_provenance=str(self._probe.get("provenance")))
            atomic_write_json(os.path.join(self.probe_dir, f"probe-{step:010d}.json"), out)
        else:
            raise ValueError(f"unknown work kind {kind!r}")

    def retention_ready(self, step):
        """True when everything that reads model `step` is written (probe; evaluations; PDC readouts)."""
        if not os.path.exists(os.path.join(self.probe_dir, f"probe-{step:010d}.json")):
            return False
        if step in EVAL_POINTS and not all(os.path.exists(self._eval_file(step, m) + ".DONE")
                                           for m in self.cfg.eval_sticky_modes):
            return False
        if self.cfg.method == "pdc" and step == AUX_STEP and not all(
                os.path.exists(self._aux_file(k, step, m) + ".DONE")
                for k in range(1, self.cfg.pdc_levels + 1) for m in self.cfg.eval_sticky_modes):
            return False
        return True

    def apply_retention(self):
        """Decision D-X3 (retention.py); only inside this run's own directory."""
        for step, path in self.models():
            if self.retention_ready(step):
                retention.apply(path, step, log=self._log_retention)

    def _log_retention(self, rec):
        with open(os.path.join(self.eval_dir, "retention.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(rec, time=time.time())) + "\n")

    def expected_complete(self):
        """Every expected probe, evaluation and PDC readout of this run exists (audit B9). Continuations start after the
        completed study's 10M milestone, whose outputs live in the read-only milestone directory."""
        cfg = self.cfg
        start = 10_000_000 + cfg.probe_every_env_steps if os.path.exists(
            os.path.join(self.dir, "CONTINUATION.json")) else 0
        missing = []
        for step in range(start, cfg.total_env_steps + 1, cfg.probe_every_env_steps):
            if not os.path.exists(os.path.join(self.probe_dir, f"probe-{step:010d}.json")):
                missing.append(("probe", step))
        for step in (p for p in EVAL_POINTS if p >= start):
            for m in cfg.eval_sticky_modes:
                if not os.path.exists(self._eval_file(step, m) + ".DONE"):
                    missing.append(("eval", step, m))
        if cfg.method == "pdc":
            for k in range(1, cfg.pdc_levels + 1):
                for m in cfg.eval_sticky_modes:
                    if not os.path.exists(self._aux_file(k, AUX_STEP, m) + ".DONE"):
                        missing.append((f"auxlevel{k}", AUX_STEP, m))
        return missing

    def loop(self, follow=True, poll=60):
        from .locks import acquire
        acquire(self.dir, "evaluator")       # exactly one evaluation worker per run directory (audit B1)
        while True:
            work = self.pending()
            for w in work:
                self.do(*w)
            self.apply_retention()
            done = os.path.exists(os.path.join(self.dir, "TRAIN_DONE")) and os.path.exists(self.probe_path)
            if done and not self.pending():
                missing = self.expected_complete()
                if not missing:
                    atomic_write_json(os.path.join(self.dir, "EVAL_DONE"), {"time": time.time(),
                                                                            "job": os.environ.get("SLURM_JOB_ID")})
                    return
                # Training is done but expected outputs are missing (e.g. a model file absent): never claim completion;
                # report and keep waiting so the stall is visible (audit B9).
                with open(os.path.join(self.eval_dir, "missing.json"), "w") as fh:
                    json.dump({"time": time.time(), "missing": missing[:200], "n": len(missing)}, fh)
            if not follow:
                return
            if not work:
                time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", default="plain", choices=("plain", "layernorm"))
    ap.add_argument("--behavior", default="mean", choices=("mean", "upper_tail"))
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--probe-root", default=None)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args(argv)
    cfg = Config(game=a.game, method=a.method, seed=a.seed, arch=a.arch, behavior=a.behavior,
                 **json.loads(a.override))
    Worker(cfg, a.run_root, a.probe_root or os.path.join(a.run_root, "probes")).loop(follow=a.follow)


if __name__ == "__main__":
    main()
