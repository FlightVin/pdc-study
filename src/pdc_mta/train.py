"""Training loop of Phase 2 (mta-spec §1–§6; project.md §6.1–§6.3, §6.8). CLI: `python -m pdc_mta.train --help`.

One process trains K >= 1 packed runs (same anchor and shapes; seeds and learning rates may differ) with `vmap` over
parameters, optimiser states, replays and normalisers. Every run has its own 26 envpool pools.

Joint step t (0-based), for every run:
  1. act: epsilon-greedy on the acting-head means of the 26 current states (one batched forward);
  2. env: the 26 pools step (send/recv); finished games reset at once (envs.py);
  3. store: one transition per game into the GPU replay;
  4. learn (once the replay holds >= 1,600 transitions per game): 2 gradient updates (lax.scan), each on a stratified
     batch of 256 with return normalisation, AdamW, then Polyak tau = 5e-3. The updates of step t use the
     transitions 0..t-1; the action of step t uses the parameters after the updates of step t-1.
Step modes (same results; see the tests). SPEC-QUESTION: the brief asks for action selection + both updates in ONE
jit AND for env stepping that overlaps the update; the two exclude each other (an XLA program returns the actions
only when it ends), so both are implemented and `fused` (the literal reading of "one jit") is the default.
  fused   (default) one jit-compiled program per joint step does action selection + both updates; the env step runs
          after it (no overlap; one dispatch and one host round trip per step besides the store);
  overlap the actions come from a small act program; the env step runs on the CPU while the GPU runs the update
          program (saves the env time per step at the cost of one more dispatch).
Keys are derived from (seed, purpose, step) with fold_in, so a resumed run draws the same random numbers.

Diagnostics run in their own jit-compiled functions, outside the training update (which uses feat_grad_norms=False):
every `gradnorm_every` updates (default 1,000 = 500 joint steps) the per-head gradient norms on a fresh batch (the
feature-level norm from loss_fn with feat_grad_norms=True, and anchor.head_grad_norms w.r.t. the shared parameters);
every `diag_every` joint steps (default 1,000) the per-task loss and gradient norm (loss_fn on each game's 9 rows).

Return normalisation Gbar (mta-spec §3) lives on the host in float64: per game, the running max over completed segments
(a segment ends at d = 1 or truncation) of |discounted return-to-go| of raw rewards; 1.0 before the first completed
segment. A resume restarts every game (envpool state cannot be saved); the unfinished segments and games are dropped.

Checkpoints (`--ckpt DIR`; project.md §6.8): params, target params, optimiser state, Gbar, episode records, step and
probe windows; with `--ckpt-replay` also the replay (small arrays compressed; frames in compressed chunks written
incrementally, so a preemption save writes only the frames since the last save). The newest `ckpt_keep` checkpoints
are kept (study 2: 1; study 3: 2): write new, verify, switch LATEST, then delete older ones. SIGUSR1 or the file
$AE_PREEMPT_FLAG => save and exit 143.

Study 3 (project.md §4-§13; brief dms-core). `--games Breakout` trains one game per learner (n_tasks = 1,
per_game = 256, a 1 x 32 embedding table for Group A); `--net nature` selects the Group B network; `--eval-schedule dms`
selects the 35 study-3 evaluation points AND the study-3 defaults (2 retained checkpoints, a checkpoint at every
evaluation point and every 1,800 wall seconds, online-parameter milestones, and owner amendment A2: two evaluation
conditions per point, sticky_on (sticky 0.25, primary) and sticky_off (sticky 0, sensitivity), 10 episodes each, with
per-(point, condition) completion bookkeeping). `scripts/study3/backfill_eval.py` evaluates a milestone file. Every study-2 default is unchanged.
Always on (cheap, study-2 results unaffected): per-episode evaluation records (eval_episodes.jsonl); separate counters
of training transitions, optimiser updates and replay samples drawn, checked against
updates == utd * max(0, t - learning_starts) at every evaluation point and after a restore (when the replay is
continuous); the hook `--diag-module MODULE` (MODULE.run(trainer, eval_index) after each evaluation); the parameter
change over the first training step after each evaluation point (diag_update.jsonl). Canonical study-3 command:

  python -m pdc_mta.train --games Breakout --net impala|nature --anchor hl|c51|pdc_hl_c51 --seed 1 --steps 1250000 \
      --eval-schedule dms --ckpt $S3/ckpt/<run> --ckpt-replay --out $AE_RESULTS [--diag-module pdc_mta.diag3]
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")  # 2 replays (K = 2) need > the default 75 %
os.environ.setdefault("WANDB_SILENT", "true")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from . import config as C  # noqa: E402
from . import envs as E  # noqa: E402
from . import logging_utils as LU  # noqa: E402
from . import replay as RP  # noqa: E402

EXIT_PREEMPTED = 143
STATE_FIELDS = ("anchor", "m", "M", "L", "channels", "embed_dim", "width", "depth", "n_actions", "replay_capacity",
                "games", "dtype", "n_tasks", "net")
STATE_DEFAULTS = {"net": "impala"}   # fields missing from checkpoints written before they existed


class Preempted(Exception):
    """Raised inside the loop when a preemption notice arrived; the caller saves and exits 143."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ===================================================================================================== small helpers
def tree_stack(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def tree_index(tree, k: int):
    return jax.tree_util.tree_map(lambda x: x[k], tree)


def polyak(target, params, tau: float):
    return jax.tree_util.tree_map(lambda t, p: (1.0 - tau) * t + tau * p, target, params)


def make_tx(cfg: C.Config, lr: float):
    """AdamW (mta-spec §2): weight decay 1e-4, Adam eps 1.5e-4, betas (0.9, 0.999), no clipping; lr in the state."""
    return optax.inject_hyperparams(optax.adamw)(learning_rate=lr, b1=0.9, b2=0.999, eps=cfg.adam_eps,
                                                 weight_decay=cfg.weight_decay)


def head_specs(anchor):
    specs = getattr(anchor, "specs", None) or getattr(anchor, "head_specs", None)
    return tuple(specs) if specs is not None else None


def apply_fn(anchor):
    net = getattr(anchor, "net", None)
    if net is not None and hasattr(net, "apply"):
        return net.apply
    return anchor.apply


def head_mean(spec, x, cfg: C.Config):
    """Head mean (mta-spec §4): categorical sum p z (C51 atoms) or sum p c (HL bin centres); QR mean; scalar q."""
    if spec.kind == "scalar":
        return x
    if spec.kind == "quantile":
        return jnp.mean(x, axis=-1)
    return jnp.sum(jax.nn.softmax(x, axis=-1) * support(spec, cfg, x.dtype), axis=-1)


def support(spec, cfg: C.Config, dtype=jnp.float32):
    m = spec.size
    if spec.support == "bins":
        e = np.linspace(cfg.vmin, cfg.vmax, m + 1)
        return jnp.asarray(0.5 * (e[:-1] + e[1:]), dtype)
    return jnp.asarray(np.linspace(cfg.vmin, cfg.vmax, m), dtype)


def pit_categorical(logits, y, z, key):
    """Randomised PIT of y under a categorical law on atoms z (project.md §6.8).

    y is clipped to the support and rounded to one of its two neighbouring atoms with the linear (two-hot)
    probabilities, so the observation becomes an atom j; PIT = F(z_{j-1}) + V p_j with V ~ U(0, 1). If y follows the
    predicted law (after the same projection), the PIT is exactly Uniform(0, 1).
    """
    p = jax.nn.softmax(logits, axis=-1)
    m = z.shape[0]
    dz = (z[-1] - z[0]) / (m - 1)
    u = (jnp.clip(y, z[0], z[-1]) - z[0]) / dz
    lo = jnp.clip(jnp.floor(u), 0, m - 2).astype(jnp.int32)
    w = u - lo
    k1, k2 = jax.random.split(key)
    j = lo + (jax.random.uniform(k1, y.shape) < w).astype(jnp.int32)
    cdf = jnp.cumsum(p, axis=-1)
    pj = jnp.take_along_axis(p, j[:, None], axis=-1)[:, 0]
    cj = jnp.take_along_axis(cdf, j[:, None], axis=-1)[:, 0]
    return jnp.clip(cj - pj + jax.random.uniform(k2, y.shape) * pj, 0.0, 1.0)


def pit_quantile(theta, y, key):
    """PIT of y under M quantiles theta at tau_i = (2i-1)/(2M): linear between sorted quantiles; uniform in the tails
    [0, tau_1] below theta_(1) and [tau_M, 1] above theta_(M)."""
    M = theta.shape[-1]
    taus = (2.0 * jnp.arange(1, M + 1, dtype=theta.dtype) - 1.0) / (2.0 * M)
    th = jnp.sort(theta, axis=-1)
    F = jax.vmap(lambda yy, tt: jnp.interp(yy, tt, taus))(y, th)
    V = jax.random.uniform(key, y.shape, dtype=theta.dtype)
    F = jnp.where(y < th[:, 0], V * taus[0], F)
    F = jnp.where(y > th[:, -1], taus[-1] + V * (1.0 - taus[-1]), F)
    return F


# ===================================================================================================== checkpoints
def _zip_arrays(path: str, arrays: dict, level: int) -> None:
    tmp = path + ".tmp"
    comp = zipfile.ZIP_DEFLATED if level > 0 else zipfile.ZIP_STORED
    with zipfile.ZipFile(tmp, "w", compression=comp, compresslevel=(level if level > 0 else None),
                         allowZip64=True) as zf:
        for name, arr in arrays.items():
            with zf.open(name + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)
    os.replace(tmp, path)


def _zip_stream(path: str, name: str, shape: tuple, dtype, blocks, level: int) -> None:
    """Write one .npy entry of `shape` (C order) from consecutive blocks along axis 0, compressed."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=max(1, level),
                         allowZip64=True) as zf:
        with zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
                                                     "fortran_order": False, "shape": tuple(shape)})
            n = 0
            for b in blocks:
                b = np.ascontiguousarray(b, dtype=dtype)
                f.write(b.tobytes())
                n += b.shape[0]
            assert n == shape[0], (n, shape)
    os.replace(tmp, path)


def _put_frames_impl(frames, block, start):
    """frames (K, G, N, 84, 84) <- block (K, G, n, 84, 84) at slot `start` (donated: in place)."""
    return jax.lax.dynamic_update_slice_in_dim(frames, block, start, axis=2)


_put_frames = jax.jit(_put_frames_impl, donate_argnums=(0,))
_get_frames = jax.jit(lambda fr, s, n: jax.lax.dynamic_slice_in_dim(fr, s, n, axis=2), static_argnums=(2,))


def _verify_zip(path: str) -> None:
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
    if bad is not None:
        raise IOError(f"checkpoint file {os.path.basename(path)} failed its CRC check at {bad}")


def _read_manifest(ckpt_dir: str, name: str) -> dict:
    d = os.path.join(ckpt_dir, name)
    with open(os.path.join(d, "manifest.json")) as f:
        man = json.load(f)
    man["dir"] = d
    return man


def validate_checkpoint(ckpt_dir: str, man: dict) -> None:
    """CRC check of every file of a checkpoint and of the frame chunks it references; raises IOError if bad."""
    d = man["dir"]
    for fn in os.listdir(d):
        if fn.endswith(".npz"):
            _verify_zip(os.path.join(d, fn))
    for c in man.get("chunks", []):
        p = os.path.join(ckpt_dir, c)
        if not os.path.exists(p):
            raise IOError(f"frame chunk {c} of {os.path.basename(d)} is missing")
        _verify_zip(p)


def checkpoint_names(ckpt_dir: str) -> list:
    """Complete checkpoint directories (with a manifest), oldest first."""
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return []
    return sorted(fn for fn in os.listdir(ckpt_dir) if fn.startswith("ckpt-") and not fn.endswith((".tmp", ".old"))
                  and os.path.exists(os.path.join(ckpt_dir, fn, "manifest.json")))


def latest_checkpoint(ckpt_dir: str | None, validate: bool = False):
    """Manifest of the checkpoint named by LATEST (None if there is none).

    validate=True (used when resuming): CRC-check it first; if it is damaged, fall back to the newest older retained
    checkpoint that validates (project.md §12: two validated recovery checkpoints) and log the fallback.
    """
    if not ckpt_dir:
        return None
    p = os.path.join(ckpt_dir, "LATEST")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        name = f.read().strip()
    if not validate:
        d = os.path.join(ckpt_dir, name)
        if not os.path.exists(os.path.join(d, "manifest.json")):
            raise IOError(f"LATEST names {name}, which has no manifest")
        return _read_manifest(ckpt_dir, name)
    order = [name] + [n for n in reversed(checkpoint_names(ckpt_dir)) if n < name]
    errors = []
    for n in order:
        try:
            man = _read_manifest(ckpt_dir, n)
            validate_checkpoint(ckpt_dir, man)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{n}: {type(e).__name__}: {e}")
            continue
        if n != name:
            log(f"LATEST checkpoint {name} is not usable ({errors}); falling back to {n}")
            man["fallback_from"] = name
        return man
    raise IOError(f"no valid checkpoint in {ckpt_dir}: {errors}")


def expected_updates(step: int, cfg) -> int:
    """Optimiser updates after `step` joint steps with a continuous replay (project.md §6.1):
    utd * max(0, step - learning_starts); 2,496,800 at 1,250,000 steps."""
    return int(cfg.utd) * max(0, int(step) - int(cfg.learning_starts))


def eval_conditions(cfg) -> list:
    """Evaluation conditions of each point: [None] (study 2: one evaluation) or cfg.eval_conditions (A2)."""
    return list(cfg.eval_conditions) or [None]


def cond_key(condition) -> str:
    """Bookkeeping label of a condition ("" for the study-2 single evaluation)."""
    return condition or ""


def eval_seed_schedule(cfg, seeds) -> dict:
    """Pool seeds of every evaluation: {run seed: [eval index][game]} (study 2) or {run seed: {condition: [eval
    index][game]}} (owner amendment A2). Episode j runs with envpool seed = pool seed + j (envs.py)."""
    n = len(cfg.eval_points())

    def table(s, c):
        return [[E.pool_eval_seed(cfg, s, g, i, c) for g in range(cfg.n_games)] for i in range(n)]

    if not cfg.eval_conditions:
        return {str(s): table(s, None) for s in seeds}
    return {str(s): {c: table(s, c) for c in cfg.eval_conditions} for s in seeds}


def make_eval_policy(anchor, cfg):
    """jit(params (K, ...), obs (K, B, 84, 84, 4), task (B,), keys (K, 2), head) -> (actions (K, B), q_taken (K, B)):
    epsilon-greedy (eps_eval = 0.001) on the acting head (head=None) or on one named head. Shared by the trainer
    and the milestone backfill, so both act identically."""
    A = cfg.n_actions

    def eval_policy_k(params, obs, task_b, key_t, head):
        def one(p, o, k):
            if head is None:
                q = anchor.act_values(p, o, task_b)
            else:
                q = anchor.head_means(p, o, task_b)[head]
            greedy = jnp.argmax(q, axis=-1)
            k1, k2 = jax.random.split(k)
            rand = jax.random.randint(k1, greedy.shape, 0, A)
            a = jnp.where(jax.random.uniform(k2, greedy.shape) < cfg.eps_eval, rand, greedy).astype(jnp.int32)
            return a, jnp.take_along_axis(q, a[:, None], axis=-1)[:, 0]

        return jax.vmap(one)(params, obs, key_t)

    return jax.jit(eval_policy_k, static_argnums=(4,))


KEY_PURPOSES = ("init", "act", "upd", "diag", "probe", "eval", "gnorm")


def run_keys(seed: int) -> dict:
    """{purpose: key} of one run: fold_in(PRNGKey(seed), index of the purpose)."""
    base = jax.random.PRNGKey(int(seed))
    return {name: jax.random.fold_in(base, i) for i, name in enumerate(KEY_PURPOSES)}


def eval_step_keys(eval_keys, eval_index: int, condition, counter: int):
    """Keys (K, 2) of evaluation step `counter` of (eval index, condition); eval_keys (K, 2) are the runs' "eval"
    keys. The study-2 single evaluation (condition None) keeps its original derivation."""
    def one(k):
        k = jax.random.fold_in(k, eval_index)
        if condition is not None:
            k = jax.random.fold_in(k, 1000 + E.EVAL_CONDITION_INDEX[condition])
        return jax.random.fold_in(k, counter)

    return jax.vmap(one)(eval_keys)


def eval_episode_records(cfg, seeds, lrs, r, eval_index: int, eval_step: int, condition, head: str, extra: dict):
    """[(k, record)] per evaluation episode of EvalResult r (project.md §13; brief dms-core item 4; A2)."""
    out = []
    for k, (seed, lr) in enumerate(zip(seeds, lrs)):
        chash = config_hash(cfg, lr)
        for g, game in enumerate(cfg.games):
            pool_seed = E.pool_eval_seed(cfg, seed, g, eval_index, condition)
            for i in range(r.score.shape[2]):
                rec = dict(run_seed=seed, game=game, eval_index=eval_index, eval_step=eval_step, condition=condition,
                           sticky=C.condition_sticky(cfg, condition), episode=i, eval_env_seed=pool_seed + i,
                           score=float(r.score[k, g, i]), length=int(r.length[k, g, i]),
                           termination="truncation" if bool(r.truncated[k, g, i]) else "game_over", head=head,
                           config_hash=chash, eps=cfg.eps_eval)
                rec.update(extra)
                out.append((k, rec))
    return out


def config_hash(cfg, lr: float) -> str:
    """Identity of one run's resolved configuration (cfg with the run's own learning rate), 12 hex digits."""
    d = cfg.to_dict()
    d["lr"] = float(lr)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ===================================================================================================== the trainer
@dataclasses.dataclass
class RunInfo:
    seed: int
    lr: float
    tag: str
    name: str


class Trainer:
    """K packed runs of one anchor configuration. `run()` executes the loop; see the module docstring."""

    def __init__(self, cfg: C.Config, seeds, lrs=None, out: str | None = None, ckpt_dir: str | None = None,
                 ckpt_replay: bool = False, anchor=None, wandb_mode: str = "online", group: str = "pmt-dev",
                 expid: str | None = None, setting: str | None = None, wandb_dir: str | None = None,
                 max_gpu_used_gb: float | None = 2.0, require_gpu: bool = True, diag_module: str | None = None,
                 attempt: int = 1):
        self.cfg = cfg
        self.diag_module = diag_module
        self.attempt = int(attempt)
        self.seeds = [int(s) for s in seeds]
        self.K = len(self.seeds)
        self.lrs = [float(x) for x in (lrs if lrs is not None else [cfg.lr] * self.K)]
        assert len(self.lrs) == self.K
        self.out = out or os.environ.get("AE_RESULTS") or os.path.abspath("pmt-out")
        self.ckpt_dir = ckpt_dir
        self.ckpt_replay = bool(ckpt_replay)
        self.wandb_mode = wandb_mode
        self.group = group
        self.expid = expid or os.environ.get("AE_EXPID") or "dev"
        self.setting = setting
        self.wandb_dir = wandb_dir
        # ---- GPU checks (project.md §6.3 step 1; brief: fail if the GPU holds > 2 GB before we start)
        if max_gpu_used_gb is not None and max_gpu_used_gb > 0:
            used = LU.nvidia_smi_used_gb()
            if used is None:
                raise RuntimeError("nvidia-smi unavailable: cannot check the allocated GPU's memory")
            if used > max_gpu_used_gb:
                raise RuntimeError(f"the allocated GPU already holds {used:.2f} GB (> {max_gpu_used_gb} GB) "
                                   "before this run starts")
            log(f"GPU memory in use before start: {used:.2f} GB")
        if require_gpu:
            assert jax.default_backend() == "gpu", f"a GPU device is required, JAX backend is {jax.default_backend()}"
        log(f"JAX devices: {jax.devices()}")
        if anchor is None:
            from . import anchors as A

            # training anchor without the per-update feature-gradient metric; a second anchor (same network and
            # parameters) computes it in the separate gradient-norm function every `gradnorm_every` updates
            anchor = A.make(dataclasses.replace(cfg, feat_grad_norms=False))
            self.metric_anchor = A.make(dataclasses.replace(cfg, feat_grad_norms=True))
        else:
            self.metric_anchor = anchor
        self.anchor = anchor
        self.specs = head_specs(anchor)
        self.apply = apply_fn(anchor) if self.specs is not None else None
        self.G = cfg.n_games
        self.N = cfg.replay_capacity
        self.task = jnp.arange(self.G, dtype=jnp.int32)
        self.tx = make_tx(cfg, self.lrs[0])
        rk = [run_keys(s) for s in self.seeds]
        self.keys = {name: jnp.stack([r[name] for r in rk]) for name in KEY_PURPOSES}
        self.runs = []
        for s, lr in zip(self.seeds, self.lrs):
            tag = f"s{s}-lr{lr:g}"
            setting_ = self.setting or f"lr{lr:g}"
            self.runs.append(RunInfo(seed=s, lr=lr, tag=tag, name=f"{self.expid}-{cfg.anchor}-{setting_}-s{s}"))
        self._build_functions()

    # ------------------------------------------------------------------------------------------ jit functions
    def _build_functions(self):
        cfg, anchor, tx, K = self.cfg, self.anchor, self.tx, self.K
        G, A = self.G, cfg.n_actions
        task = self.task

        def act_one(params, obs, eps, key):
            q = anchor.act_values(params, obs, task)
            greedy = jnp.argmax(q, axis=-1)
            k1, k2 = jax.random.split(key)
            rand = jax.random.randint(k1, greedy.shape, 0, A)
            a = jnp.where(jax.random.uniform(k2, greedy.shape) < eps, rand, greedy).astype(jnp.int32)
            return a, jnp.take_along_axis(q, a[:, None], axis=-1)[:, 0]

        def act_k(params, obs, eps, t, keys):
            ks = jax.vmap(lambda k: jax.random.fold_in(k, t))(keys)
            return jax.vmap(act_one, in_axes=(0, 0, None, 0))(params, obs, eps, ks)

        def scan_updates(learner, rs, gbar, key):
            def body(carry, k):
                params, target, opt = carry
                ks, ka = jax.random.split(k)
                batch, info = RP.sample(rs, ks, gbar, cfg)
                (loss, met), grads = jax.value_and_grad(anchor.loss_fn, has_aux=True)(params, target, batch, ka, cfg)
                upd, opt = tx.update(grads, opt, params)
                params = optax.apply_updates(params, upd)
                target = polyak(target, params, cfg.tau)
                m = {k_: jnp.mean(v).astype(jnp.float32) for k_, v in met.items()}
                m["loss"] = jnp.asarray(loss, jnp.float32)
                m["grad_norm"] = optax.global_norm(grads).astype(jnp.float32)
                m["replay/n_invalid"] = info["n_invalid"].astype(jnp.float32)
                return (params, target, opt), m

            keys = jax.random.split(key, cfg.utd)
            (p, t_, o), ms = jax.lax.scan(body, (learner["params"], learner["target"], learner["opt"]), keys)
            return dict(params=p, target=t_, opt=o), jax.tree_util.tree_map(lambda x: jnp.mean(x, 0), ms)

        def update_k(learner, acc, rs, gbar, t, keys):
            ks = jax.vmap(lambda k: jax.random.fold_in(k, t))(keys)
            learner, m = jax.vmap(scan_updates)(learner, rs, gbar, ks)
            acc = {k_: acc[k_] + m[k_] for k_ in m} | {"_n": acc["_n"] + 1.0}
            return learner, acc

        def fused_k(learner, acc, rs, obs, eps, t, act_keys, upd_keys, gbar):
            a, q = act_k(learner["params"], obs, eps, t, act_keys)
            learner, acc = update_k(learner, acc, rs, gbar, t, upd_keys)
            return a, learner, acc

        def store_k(rs, frame, tig, act, rew, done):
            s = rs.count[0] % rs.frames.shape[2]

            def upd(buf, x):
                return jax.lax.dynamic_update_slice_in_dim(buf, x[:, :, None].astype(buf.dtype), s, axis=2)

            return RP.ReplayState(frames=upd(rs.frames, frame), act=upd(rs.act, act), rew=upd(rs.rew, rew),
                                  done=upd(rs.done, done), tig=upd(rs.tig, tig), count=rs.count + 1)

        def diag_one(learner, rs, gbar, key):
            params, target = learner["params"], learner["target"]
            ks, ka = jax.random.split(key)
            batch, _ = RP.sample(rs, ks, gbar, cfg)
            P = cfg.per_game

            def per_task(g):
                sub = jax.tree_util.tree_map(lambda x: jax.lax.dynamic_slice_in_dim(x, g * P, P, axis=0), batch)
                (loss, met), grads = jax.value_and_grad(anchor.loss_fn, has_aux=True)(params, target, sub, ka, cfg)
                r = {k_: jnp.mean(v) for k_, v in met.items() if k_.startswith("loss/")}
                r["loss"] = loss
                r["grad_norm"] = optax.global_norm(grads)
                return r

            return {"task/" + k_: v for k_, v in jax.lax.map(per_task, jnp.arange(G)).items()}

        def diag_k(learner, rs, gbar, t, keys):
            ks = jax.vmap(lambda k: jax.random.fold_in(k, t))(keys)
            return jax.vmap(diag_one)(learner, rs, gbar, ks)

        metric_anchor = self.metric_anchor

        def gradnorm_one(learner, rs, gbar, key):
            """Per-head gradient norms on a fresh stratified batch: the feature-level norm ||d loss_h / d h_0||
            (loss_fn with feat_grad_norms=True) and ||d loss_h / d shared params|| (anchor.head_grad_norms)."""
            params, target = learner["params"], learner["target"]
            ks, ka = jax.random.split(key)
            batch, _ = RP.sample(rs, ks, gbar, cfg)
            _, met = metric_anchor.loss_fn(params, target, batch, ka, cfg)
            out = {k_: jnp.mean(v) for k_, v in met.items() if k_.startswith("gnorm")}
            if hasattr(anchor, "head_grad_norms"):
                out.update({k_: jnp.mean(v) for k_, v in anchor.head_grad_norms(params, target, batch, ka).items()})
            return out

        def gradnorm_k(learner, rs, gbar, t, keys):
            ks = jax.vmap(lambda k: jax.random.fold_in(k, t))(keys)
            return jax.vmap(gradnorm_one)(learner, rs, gbar, ks)

        self.act_fn = jax.jit(act_k)
        self.update_fn = jax.jit(update_k, donate_argnums=(0, 1))
        self.fused_fn = jax.jit(fused_k, donate_argnums=(0, 1))
        self.store_fn = jax.jit(store_k, donate_argnums=(0,))
        def sample_windows_one(rs_all, k, key, gbar, n):
            cfg_n = dataclasses.replace(cfg, batch_size=n, per_game=n // G)
            rs = jax.tree_util.tree_map(lambda x: x[k], rs_all)   # inside the jit: no copy of the frame buffer
            return RP.sample(rs, key, gbar, cfg_n)[0]

        self._sample_windows_fn = jax.jit(sample_windows_one, static_argnums=(4,))
        self.diag_fn = jax.jit(diag_k)
        self.gradnorm_fn = jax.jit(gradnorm_k)
        self.eval_fn = make_eval_policy(anchor, cfg)
        self._scan_updates = scan_updates
        if cfg.pdc and self.specs is not None:
            self.horizon_fn = jax.jit(jax.vmap(self._horizon_one, in_axes=(0, 0, 0, 0, 0, 0, 0)))

    def _horizon_one(self, params, target, rs, gbar, g, tau, key):
        """Per-window terms of the PDC horizon check (project.md §6.8) for one run; see `horizon_check`."""
        cfg, L, A = self.cfg, self.cfg.L, self.cfg.n_actions
        gam = cfg.gamma
        win = RP.gather_window(rs, g, tau, L, gbar, cfg)
        Cn = g.shape[0]
        obs = win["obs"].reshape((Cn * (L + 1),) + win["obs"].shape[2:])
        out = self.apply(params, obs, jnp.repeat(g, L + 1))
        acting = self.specs[0]
        q_on = head_mean(acting, out[acting.name], cfg).reshape(Cn, L + 1, A)
        greedy = jnp.argmax(q_on, axis=-1)                                      # online-greedy a_k at s_k
        obs_b = win["obs"][:, 1:].reshape((Cn * L,) + win["obs"].shape[2:])
        q_tg = self.anchor.act_values(target, obs_b, jnp.repeat(g, L)).reshape(Cn, L, A)
        qb = jnp.take_along_axis(q_tg, greedy[:, 1:, None], axis=-1)[..., 0]    # Q0_target(s_k, a_k), k = 1..L
        rew, dcum = win["rew"], win["done"]
        alive = jnp.concatenate([jnp.ones((Cn, 1), dcum.dtype), 1.0 - dcum], axis=1)   # alive_k, k = 0..L
        disc = gam ** jnp.arange(L, dtype=jnp.float32)
        S = jnp.concatenate([jnp.zeros((Cn, 1), rew.dtype), jnp.cumsum(rew * disc, axis=1)], axis=1)
        kk = jnp.arange(1, L + 1, dtype=jnp.float32)
        y = S[:, 1:] + (gam ** kk) * alive[:, 1:] * qb                         # y_k, k = 1..L
        # SPEC-QUESTION: project.md §6.8 keeps windows whose stored actions after the first equal the greedy ones;
        # applied per level: level k keeps windows with a_j == greedy(s_j) for j = 1..k-1 (before the first d).
        match = (win["act"][:, 1:] == greedy[:, 1:L]) | (alive[:, 1:L] == 0)    # j = 1..L-1
        onp = jnp.concatenate([jnp.ones((Cn, 1), bool), jnp.cumprod(match, axis=1).astype(bool)], axis=1)
        a0 = win["act"][:, 0]
        pits, diffs = [], []
        keys = jax.random.split(key, L)
        for k in range(1, L + 1):
            spec = self.specs[k]
            xk = out[spec.name].reshape((Cn, L + 1) + out[spec.name].shape[1:])[:, 0]    # (Cn, A, size) at s_0
            xk = jnp.take_along_axis(xk, a0[:, None, None], axis=1)[:, 0]               # (Cn, size) at a_0
            yk = y[:, k - 1]
            if spec.kind == "categorical":
                pits.append(pit_categorical(xk, yk, support(spec, cfg, xk.dtype), keys[k - 1]))
            else:
                pits.append(pit_quantile(xk, yk, keys[k - 1]))
            diffs.append(head_mean(spec, xk, cfg) - yk)
        return jnp.stack(pits, 1), jnp.stack(diffs, 1), onp

    # ------------------------------------------------------------------------------------------ diagnostics API
    def sample_windows(self, k: int, n: int, key) -> dict:
        """n replay windows of learner k drawn with `key` only: the batch dict of the training update (obs0, obs1,
        obs3, act0, task, rew (Gbar applied, current scale), done). Stratified by game exactly as the update (one game:
        all n rows from it). Reads the replay and Gbar; changes nothing and draws no training randomness."""
        gb = jnp.asarray(self.gbar_eff()[k], jnp.float32)
        return self._sample_windows_fn(self.replay, jnp.int32(k), key, gb, int(n))

    def learner_k(self, k: int) -> dict:
        """Learner k's {params, target, opt} (views of the stacked state; do not donate)."""
        return tree_index(self.learner, k)

    def run_dir(self, k: int) -> str:
        """Per-run output folder of learner k (<out>/<tag>)."""
        return os.path.join(self.out, self.runs[k].tag)

    def run_diagnostics(self, eval_index: int) -> None:
        """Brief dms-core item 7: importlib.import_module(diag_module).run(self, eval_index), if a module is given."""
        if not self.diag_module:
            return
        t0 = time.time()
        importlib.import_module(self.diag_module).run(self, eval_index)
        log(f"diagnostics {self.diag_module} at eval index {eval_index} (step {self.step}) took "
            f"{time.time() - t0:.1f} s")

    def _snapshot_for_update_diag(self, eval_index: int) -> None:
        """Copy of the online parameters before the first training step after an evaluation point."""
        self._upd_snap = (eval_index, self.step, jax.tree_util.tree_map(jnp.copy, self.learner["params"]))

    def _write_update_diag(self) -> None:
        """diag_update.jsonl: per learner and top-level module, ||theta_after - theta_before|| over the first training
        step after an evaluation point (utd = 2 updates) and ||theta_before|| (brief dms-core item 7)."""
        eval_index, step0, before = self._upd_snap
        self._upd_snap = None
        from .net import module_groups, group_norms

        for k in range(self.K):
            b = jax.device_get(tree_index(before, k))
            a = jax.device_get(tree_index(self.learner["params"], k))
            groups = module_groups(b)
            diff = jax.tree_util.tree_map(lambda x, y: np.asarray(x, np.float64) - np.asarray(y, np.float64), a, b)
            dn, pn = group_norms(diff, groups), group_norms(b, groups)
            line = dict(step=self.step, eval_index=eval_index, step_before=step0, updates=self.updates,
                        updates_in_step=self.updates - self._upd_before,
                        update_l2={g: LU.rnd(v, 6) for g, v in dn.items()},
                        param_l2_before={g: LU.rnd(v, 6) for g, v in pn.items()},
                        ratio={g: (LU.rnd(dn[g] / pn[g], 6) if pn[g] > 0 else None) for g in dn},
                        total_update_l2=LU.rnd(float(np.sqrt(sum(v * v for v in dn.values()))), 6),
                        total_param_l2_before=LU.rnd(float(np.sqrt(sum(v * v for v in pn.values()))), 6))
            self.files[k].append("diag_update.jsonl", line)

    # ------------------------------------------------------------------------------------------ state
    def _init_learner(self):
        cfg = self.cfg
        learners = []
        for k, (s, lr) in enumerate(zip(self.seeds, self.lrs)):
            params = self.anchor.init(self.keys["init"][k])
            target = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params)
            opt = make_tx(cfg, lr).init(params)
            learners.append(dict(params=params, target=target, opt=opt))
        return tree_stack(learners)

    def _init_replay(self):
        K, G, N = self.K, self.G, self.N
        return RP.ReplayState(frames=jnp.zeros((K, G, N, 84, 84), jnp.uint8), act=jnp.zeros((K, G, N), jnp.int32),
                              rew=jnp.zeros((K, G, N), jnp.float32), done=jnp.zeros((K, G, N), bool),
                              tig=jnp.zeros((K, G, N), jnp.int32), count=jnp.zeros((K,), jnp.int32))

    def _zero_acc(self, learner, rs):
        one = lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype)  # noqa: E731
        shapes = jax.eval_shape(self._scan_updates, jax.tree_util.tree_map(one, learner),
                                jax.tree_util.tree_map(one, rs), jax.ShapeDtypeStruct((self.G,), jnp.float32),
                                jax.ShapeDtypeStruct((2,), jnp.uint32))[1]
        acc = {k: jnp.zeros((self.K,), jnp.float32) for k in shapes}
        acc["_n"] = jnp.zeros((self.K,), jnp.float32)
        return acc

    def gbar_eff(self) -> np.ndarray:
        """Gbar used for normalisation: running max over completed segments (BRC Eq. 2); before a game's first
        completed segment, max(gbar_init, largest |r| seen so far in that game), so that no early reward is scaled
        above 8 (audit 3 row 49; DECISIONS 2026-11-20). The replay applies the floor cfg.gbar_floor = 1 on top."""
        return np.where(self.gbar_seen, self.gbar_max, np.maximum(self.cfg.gbar_init, self.rmax_seen))

    # ------------------------------------------------------------------------------------------ checkpoints
    def _host_state(self) -> dict:
        return dict(step=self.step, count=self.count, gbar_max=self.gbar_max.tolist(),
                    gbar_seen=self.gbar_seen.tolist(), rmax_seen=self.rmax_seen.tolist(), episodes=self.episodes, evals_done=sorted(self.evals_done),
                    wandb_ids=self.wandb_ids, seeds=self.seeds, lrs=self.lrs, wall=self._wall(),
                    state_cfg={k: getattr(self.cfg, k) for k in STATE_FIELDS}, cfg=self.cfg.to_dict(),
                    probe_draw_count=self.probe_draw_count,
                    counters=dict(transitions=self.step, updates=self.updates, replay_samples=self.samples,
                                  updates_base=self.updates_base, replay_count=self.count),
                    eval_points=list(self.cfg.eval_points()),
                    completed_eval_indices=sorted(self.cfg.eval_points().index(p) for p in self.evals_done
                                                  if p in self.cfg.eval_points()),
                    eval_conds_done=sorted([int(p), c] for p, c in self.eval_conds_done),
                    eval_seed_schedule=eval_seed_schedule(self.cfg, self.seeds),
                    restarts=self.restarts, attempt=self.attempt, commit=self._commit(),
                    diag_done=sorted(self.diag_done))

    def save_checkpoint(self, reason: str) -> None:
        if not self.ckpt_dir:
            return
        t0 = time.time()
        os.makedirs(self.ckpt_dir, exist_ok=True)
        name = f"ckpt-{self.step:09d}"
        final = os.path.join(self.ckpt_dir, name)
        tmp = final + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        leaves, treedef = jax.tree_util.tree_flatten(self.learner)
        host_leaves = [np.asarray(x) for x in leaves]
        _zip_arrays(os.path.join(tmp, "learner.npz"), {f"a{i:05d}": x for i, x in enumerate(host_leaves)}, 0)
        if self.probes is not None:
            _zip_arrays(os.path.join(tmp, "probes.npz"), dict(tau=self.probes[0], mask=self.probes[1]), 1)
        chunks = []
        if self.ckpt_replay:
            rs = self.replay
            _zip_arrays(os.path.join(tmp, "replay_meta.npz"),
                        dict(act=np.asarray(rs.act), rew=np.asarray(rs.rew), done=np.asarray(rs.done),
                             tig=np.asarray(rs.tig), count=np.asarray(rs.count)), self.cfg.ckpt_compress_level)
            lo = max(self.count - self.N, 0)
            start = max(self.frames_saved_upto, lo)
            if self.count > start:
                cname = f"frames-{start:09d}-{self.count:09d}.npz"
                self._write_frame_chunk(os.path.join(self.ckpt_dir, cname), start, self.count)
                self.frame_chunks.append((start, self.count, cname))
            self.frame_chunks = [c for c in self.frame_chunks if c[1] > lo]
            chunks = [c[2] for c in self.frame_chunks]
        host = self._host_state()
        manifest = dict(step=self.step, count=self.count, has_replay=self.ckpt_replay, chunks=chunks,
                        chunk_ranges=[[c[0], c[1]] for c in self.frame_chunks] if self.ckpt_replay else [],
                        n_leaves=len(host_leaves), treedef=str(treedef), reason=reason, host=host,
                        written=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(os.path.join(tmp, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        # verify: CRC of every file, learner arrays equal to the in-memory ones
        for fn in os.listdir(tmp):
            if fn.endswith(".npz"):
                _verify_zip(os.path.join(tmp, fn))
        with np.load(os.path.join(tmp, "learner.npz")) as z:
            for i, x in enumerate(host_leaves):
                if not np.array_equal(z[f"a{i:05d}"], x):
                    raise IOError(f"checkpoint verification failed at learner leaf {i}")
        for c in chunks:
            if c in self._new_chunks:
                _verify_zip(os.path.join(self.ckpt_dir, c))
        self._new_chunks = set()
        if os.path.exists(final):          # a second save at the same step replaces the first one
            old = final + ".old"
            shutil.rmtree(old, ignore_errors=True)
            os.replace(final, old)
            os.replace(tmp, final)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.replace(tmp, final)
        with open(os.path.join(self.ckpt_dir, "LATEST.tmp"), "w") as f:
            f.write(name)
        os.replace(os.path.join(self.ckpt_dir, "LATEST.tmp"), os.path.join(self.ckpt_dir, "LATEST"))
        self.frames_saved_upto = self.count if self.ckpt_replay else self.frames_saved_upto
        self.last_ckpt_wall = time.time()
        self.last_ckpt_step = self.step
        # keep the newest cfg.ckpt_keep checkpoints; delete older ones and frame chunks no kept checkpoint uses
        # (names after this one exist only after a fallback restore past a damaged checkpoint: they are deleted)
        names = [n for n in checkpoint_names(self.ckpt_dir) if n <= name]
        keep = set(names[-max(1, int(self.cfg.ckpt_keep)):]) | {name}
        used = set(chunks)
        for n in keep:
            if n != name:
                try:
                    used |= set(_read_manifest(self.ckpt_dir, n).get("chunks", []))
                except Exception:  # noqa: BLE001  (unreadable: it is deleted below on the next save)
                    pass
        for fn in os.listdir(self.ckpt_dir):
            p = os.path.join(self.ckpt_dir, fn)
            if fn.startswith("ckpt-") and fn not in keep:
                shutil.rmtree(p, ignore_errors=True)
            elif fn.startswith("frames-") and fn not in used and not fn.endswith(".tmp"):
                os.remove(p)
        log(f"checkpoint {name} written ({reason}; replay={self.ckpt_replay}; kept {sorted(keep)}) in "
            f"{time.time() - t0:.1f} s")

    def save_milestone(self) -> None:
        """Online parameters only (float32; no target, optimiser or replay; coordinator amendment to brief item 6) at
        an evaluation point: <ckpt>/milestones/step-<N>.npz, never rotated. Keys: "online/<param path>" with a
        leading learner axis K, plus "seeds"."""
        if not self.ckpt_dir:
            return
        d = os.path.join(self.ckpt_dir, "milestones")
        os.makedirs(d, exist_ok=True)
        arrays = {"seeds": np.asarray(self.seeds, np.int64), "step": np.asarray(self.step, np.int64)}
        for path, x in jax.tree_util.tree_leaves_with_path(self.learner["params"]):
            key = "online/" + "/".join(getattr(q, "key", str(q)) for q in path)
            arrays[key] = np.asarray(x, np.float32)
        final = os.path.join(d, f"step-{self.step}.npz")
        _zip_arrays(final, arrays, 0)
        _verify_zip(final)

    def _write_frame_chunk(self, path: str, t0: int, t1: int) -> None:
        """Frames of times [t0, t1) as one array (T, K, G, 84, 84), streamed in blocks from the GPU."""
        N, blk = self.N, 1000

        def blocks():
            t = t0
            while t < t1:
                s = t % N
                n = min(blk, t1 - t, N - s)
                b = np.asarray(_get_frames(self.replay.frames, s, n))  # (K, G, n, 84, 84)
                yield np.transpose(b, (2, 0, 1, 3, 4))
                t += n

        _zip_stream(path, "frames", (t1 - t0, self.K, self.G, 84, 84), np.uint8, blocks(),
                    self.cfg.ckpt_compress_level)
        self._new_chunks.add(os.path.basename(path))

    def restore(self, man: dict) -> None:
        d = man["dir"]
        host = man["host"]
        want = {k: getattr(self.cfg, k) for k in STATE_FIELDS}
        got = dict(STATE_DEFAULTS)
        got.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in host["state_cfg"].items()})
        if want != got or host["seeds"] != self.seeds or [float(x) for x in host["lrs"]] != self.lrs:
            raise ValueError(f"checkpoint in {self.ckpt_dir} does not match this run's configuration/seeds/lrs")
        leaves, treedef = jax.tree_util.tree_flatten(self.learner)
        with np.load(os.path.join(d, "learner.npz")) as z:
            new = [z[f"a{i:05d}"] for i in range(len(leaves))]
        for a, b in zip(leaves, new):
            assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
        self.learner = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in new])
        self.step = int(host["step"])
        self.gbar_max = np.asarray(host["gbar_max"], np.float64)
        self.gbar_seen = np.asarray(host["gbar_seen"], bool)
        self.rmax_seen = np.asarray(host.get("rmax_seen", np.zeros_like(self.gbar_max)), np.float64)
        self.episodes = [[tuple(e) for e in run] for run in host["episodes"]]
        self.evals_done = set(int(x) for x in host["evals_done"])
        self.diag_done = set(int(x) for x in host.get("diag_done", []))
        if "eval_conds_done" in host:
            self.eval_conds_done = {(int(p), str(c)) for p, c in host["eval_conds_done"]}
        else:  # checkpoint written before amendment A2: every condition of a completed point is complete
            self.eval_conds_done = {(p, cond_key(c)) for p in self.evals_done for c in eval_conditions(self.cfg)}
        self.wandb_ids = host["wandb_ids"]
        self.wall_before = float(host["wall"])
        if man["has_replay"]:
            with np.load(os.path.join(d, "replay_meta.npz")) as z:
                rs = RP.ReplayState(frames=self.replay.frames, act=jnp.asarray(z["act"]), rew=jnp.asarray(z["rew"]),
                                    done=jnp.asarray(z["done"]), tig=jnp.asarray(z["tig"]),
                                    count=jnp.asarray(z["count"]))
            self.replay = rs
            self.count = int(man["count"])
            lo = max(self.count - self.N, 0)
            for (t0, t1), cname in zip(man["chunk_ranges"], man["chunks"]):
                with np.load(os.path.join(self.ckpt_dir, cname)) as z:
                    fr = z["frames"]                                    # (T, K, G, 84, 84)
                t = max(t0, lo)
                while t < t1:
                    s = t % self.N
                    n = min(t1 - t, self.N - s)
                    blk = jnp.asarray(np.transpose(fr[t - t0:t - t0 + n], (1, 2, 0, 3, 4)))
                    self.replay = self.replay._replace(frames=_put_frames(self.replay.frames, blk, s))
                    t += n
            self.frame_chunks = [(a, b, c) for (a, b), c in zip(man["chunk_ranges"], man["chunks"])]
            self.frames_saved_upto = self.count
            self.probe_draw_count = host.get("probe_draw_count")
            if os.path.exists(os.path.join(d, "probes.npz")):
                with np.load(os.path.join(d, "probes.npz")) as z:
                    self.probes = (z["tau"], z["mask"])
        else:
            self.count = 0  # empty replay: learning restarts after learning_starts new transitions
            self.frame_chunks, self.frames_saved_upto = [], 0
            self.probes, self.probe_draw_count = None, None
        # counters, schedules (brief dms-core items 4-6)
        ctr = host.get("counters")
        if ctr is not None:
            self.updates, self.samples = int(ctr["updates"]), int(ctr["replay_samples"])
            self.updates_base = int(ctr.get("updates_base", 0))
            assert int(ctr["transitions"]) == self.step, (ctr, self.step)
        else:  # study-2 checkpoint without counters: reconstructed from the schedule
            self.updates = expected_updates(self.step, self.cfg)
            self.samples = self.updates * self.cfg.batch_size
            self.updates_base = 0
        if "eval_points" in host and self.cfg.eval_schedule == "dms":
            # study 3: the points already passed and their seeds must be unchanged. (Not checked for the study-2
            # schedule: a study-2 resume may extend --steps, which moves its final evaluation point.)
            past = [q for q in host["eval_points"] if q <= self.step]
            assert past == [q for q in self.cfg.eval_points() if q <= self.step], "evaluation schedule changed"
            if "eval_seed_schedule" in host:
                new = eval_seed_schedule(self.cfg, self.seeds)
                n = len(past)
                for s_ in new:
                    old_t, new_t = host["eval_seed_schedule"][s_], new[s_]
                    if isinstance(new_t, dict):     # per condition (owner amendment A2)
                        assert sorted(old_t) == sorted(new_t), "evaluation conditions changed"
                        same = all(old_t[c][:n] == new_t[c][:n] for c in new_t)
                    else:
                        same = old_t[:n] == new_t[:n]
                    assert same, "evaluation seed schedule changed"
        self.restarts = int(host.get("restarts", 0)) + 1
        if not man["has_replay"]:
            # the replay restarts empty: updates resume after learning_starts new transitions
            self.updates_base = self.updates
        self._check_counters("restore")
        log(f"resumed from {os.path.basename(d)}: step {self.step}, replay count {self.count}, "
            f"replay restored {man['has_replay']}, updates {self.updates}, restart {self.restarts}")

    # ------------------------------------------------------------------------------------------ bookkeeping
    def _wall(self) -> float:
        return self.wall_before + (time.time() - self.t_start)

    def _preempt_requested(self) -> bool:
        if self._usr1[0]:
            return True
        p = os.environ.get("AE_PREEMPT_FLAG")
        return bool(p) and os.path.exists(p)

    def _check_preempt(self):
        if self._preempt_requested():
            raise Preempted()

    def _commit(self) -> str:
        sha = os.environ.get("AE_SHA")
        if sha:
            return sha
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                                  cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
        except Exception:  # noqa: BLE001
            return "unknown"

    def _setup_logging(self, resumed: bool):
        self.files = []
        self.wb = []
        if not resumed or not self.wandb_ids:
            self.wandb_ids = []
            for r in self.runs:
                h = hashlib.sha1(f"{r.name}-{time.time()}-{os.getpid()}".encode()).hexdigest()[:8]
                rid = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in r.name)[:55] + "-" + h
                self.wandb_ids.append(rid)
        wb_dir = self.wandb_dir or (os.path.join(os.environ["S2"], "wandb") if os.environ.get("S2")
                                    else os.path.join(os.path.dirname(os.path.abspath(self.out)), "wandb-local"))
        commit = self._commit()
        for k, r in enumerate(self.runs):
            f = LU.RunFiles(os.path.join(self.out, r.tag))
            # Resume: keep the lines up to the checkpoint step. Fresh start: drop every line of an earlier attempt (a
            # requeue preempted before its first checkpoint starts again at step 0; DECISIONS 2026-11-20 04:33).
            f.truncate_after_step(self.step if resumed else -1, self.eval_conds_done if resumed else None)
            conf = dict(cfg=self.cfg.to_dict(), seed=r.seed, lr=r.lr, K=self.K, packed_seeds=self.seeds,
                        packed_lrs=self.lrs, commit=commit, expid=self.expid, group=self.group, name=r.name,
                        wandb_id=self.wandb_ids[k], slurm_job=os.environ.get("SLURM_JOB_ID"),
                        node=socket.gethostname(), ckpt=bool(self.ckpt_dir), ckpt_replay=self.ckpt_replay,
                        jax=jax.__version__, xla_flags=os.environ.get("XLA_FLAGS", ""),
                        config_hash=config_hash(self.cfg, r.lr), attempt=self.attempt, restarts=self.restarts,
                        diag_module=self.diag_module, eval_points=self.cfg.eval_points(),
                        eval_seed_rule=(E.EVAL_SEED_RULE_DMS if self.cfg.eval_schedule == "dms" else
                                        "study 2: envs.eval_seed(run_seed, task, eval_index) + episode"),
                        eval_seed_schedule=eval_seed_schedule(self.cfg, [r.seed])[str(r.seed)],
                        counters_rule=f"updates = {self.cfg.utd} * max(0, transitions - {self.cfg.learning_starts}); "
                                      f"replay_samples = updates * {self.cfg.batch_size}",
                        expected_updates_at_end=expected_updates(self.cfg.steps, self.cfg),
                        network=self._network_record())
            self.files.append(f)
            wb = LU.WandbRun(self.wandb_mode, "pdc-study", self.group, r.name, conf, self.wandb_ids[k], wb_dir, log)
            conf["wandb_mode"] = wb.mode
            f.write_json("config.json", conf)
            self.wb.append(wb)

    def _network_record(self) -> dict:
        """Parameter counts per top-level module (project.md §5.3), from the stacked learner 0."""
        from .net import module_groups, param_count

        try:
            p0 = tree_index(self.learner["params"], 0)
            groups = module_groups(p0)
            flat = {"/".join(getattr(q, "key", str(q)) for q in path): x
                    for path, x in jax.tree_util.tree_leaves_with_path(p0)}
            counts = {g: int(sum(np.prod(flat[k].shape) for k in ks)) for g, ks in groups.items()}
            return dict(net=self.cfg.net, total=param_count(p0), per_module=counts)
        except Exception as e:  # noqa: BLE001  (stub anchors in tests)
            return dict(net=self.cfg.net, error=type(e).__name__)

    def _new_bin(self):
        self.bin = dict(t0=self.step, wall0=self._wall(), ret=np.zeros((self.K, self.G)),
                        n=np.zeros((self.K, self.G), np.int64), env=0.0, wait=0.0, store=0.0, host=0.0, upd=0,
                        diag=None, gn=None)

    def _segment_end(self, k: int, g: int) -> None:
        val = LU.segment_gbar(self.seg[k][g], self.cfg.gamma)
        self.gbar_max[k, g] = max(self.gbar_max[k, g], val) if self.gbar_seen[k, g] else val
        self.gbar_seen[k, g] = True
        self.seg[k][g] = []

    def _flush_bin(self):
        b = self.bin
        n_steps = self.step - b["t0"]
        if n_steps <= 0:
            return
        dt = max(self._wall() - b["wall0"], 1e-9)
        acc = {k: np.asarray(v) for k, v in self.acc.items()}
        self.acc = jax.tree_util.tree_map(jnp.zeros_like, self.acc)
        nacc = acc.pop("_n")
        gpu = LU.gpu_mem_gb()
        rss = LU.rnd(LU.host_rss_gb(), 4)
        gb = self.gbar_eff()
        for k in range(self.K):
            with np.errstate(invalid="ignore", divide="ignore"):
                ret = b["ret"][k] / b["n"][k]
            losses = {m: LU.rnd(v[k] / nacc[k]) for m, v in acc.items()} if nacc[k] > 0 else {}
            line = dict(step=self.step, t0=b["t0"], wall=LU.rnd(self._wall(), 6), sps=LU.rnd(n_steps / dt, 4),
                        eps=LU.rnd(self.cfg.epsilon(self.step - 1), 4), count=self.count,
                        ret=LU.rnd_list(ret), n=b["n"][k].tolist(), gbar=LU.rnd_list(gb[k], 4), upd=b["upd"],
                        counters=self._counters(),
                        m=losses,
                        time=dict(env=LU.rnd(b["env"] / n_steps, 4), wait=LU.rnd(b["wait"] / n_steps, 4),
                                  store=LU.rnd(b["store"] / n_steps, 4), host=LU.rnd(b["host"] / n_steps, 4)),
                        gpu=gpu, rss=rss)
            if b["diag"] is not None:
                line["diag"] = {m: (LU.rnd_list(v[k], 4) if np.ndim(v[k]) else LU.rnd(v[k], 4))
                                for m, v in b["diag"].items()}
            if b["gn"]:
                line["gn"] = {m: [[s_, LU.rnd(x[k], 4)] for s_, x in vals] for m, vals in b["gn"].items()}
            self.files[k].append("curve.jsonl", line)
            wbm = {f"train/return/{g}": (None if b["n"][k, i] == 0 else float(ret[i]))
                   for i, g in enumerate(self.cfg.games)}
            wbm.update({f"gbar/{g}": float(gb[k, i]) for i, g in enumerate(self.cfg.games)})
            wbm.update({f"train/{m}": v for m, v in losses.items()})
            wbm.update({"perf/sps": n_steps / dt, "perf/env_s": b["env"] / n_steps, "perf/wait_s": b["wait"] / n_steps,
                        "perf/eps": self.cfg.epsilon(self.step - 1), "mem/host_rss_gb": rss,
                        "mem/gpu_in_use_gb": gpu.get("in_use"), "mem/gpu_peak_gb": gpu.get("peak")})
            if b["gn"]:
                wbm.update({f"gradnorm/{m}": float(vals[-1][1][k]) for m, vals in b["gn"].items()})
            if b["diag"] is not None:
                for m, v in b["diag"].items():
                    vk = np.asarray(v[k])
                    if vk.ndim:
                        wbm[f"diag/{m}/mean"] = float(np.mean(vk))
                        wbm[f"diag/{m}/std"] = float(np.std(vk))
                        wbm.update({f"diag/{m}/{g}": float(vk[i]) for i, g in enumerate(self.cfg.games)})
                    else:
                        wbm[f"diag/{m}"] = float(vk)
            self.wb[k].log_metrics(wbm, self.step)
        self._new_bin()

    # ------------------------------------------------------------------------------------------ evaluation
    def evaluate(self, eval_index: int, condition=None):
        """10 games per task with eps = 0.001 (mta-spec §5), value bias (§6), and, if asked, every level head at the
        FINAL evaluation point only (project.md §6.6: "evaluate the final networks once per head"; at every point the
        8 extra evaluations x 4 points would add hours to a PDC run; DECISIONS 2026-11-20 03:10).
        condition (owner amendment A2): the evaluation condition (sticky_on / sticky_off), or None (study 2)."""
        cfg = self.cfg
        heads = [None]
        if cfg.eval_all_heads and cfg.pdc and self.specs is not None and self.step >= cfg.steps:
            heads += [s.name for s in self.specs[1:]]
        results = {}
        for head in heads:
            counter = [0]
            params = self.learner["params"]

            def policy(stack, task_b, head=head):
                self._check_preempt()
                kt = eval_step_keys(self.keys["eval"], eval_index, condition, counter[0])
                counter[0] += 1
                a, q = self.eval_fn(params, stack, jnp.asarray(task_b), kt, head)
                return np.asarray(a), np.asarray(q)

            results[head] = E.run_eval(cfg, self.seeds, eval_index, policy, record=(head is None),
                                       condition=condition)
        return results

    def horizon_check(self):
        """PDC horizon check (project.md §6.8) on the fixed probe windows; per run, game and level k <= L:
        on-policy share, KS distance of the PIT of y_k from uniform, mean(level-k mean - y_k)."""
        cfg, K, G, L = self.cfg, self.K, self.G, self.cfg.L
        if self.probes is None:
            taus, masks = [], []
            for k in range(K):
                tig = np.asarray(self.replay.tig[k])
                done = np.asarray(self.replay.done[k])
                t_, m_ = RP.draw_probe_windows(tig, done, self.count, cfg.probe_windows, L,
                                               seed=10_007 * self.seeds[k] + 1)
                taus.append(t_)
                masks.append(m_)
            self.probes = (np.stack(taus), np.stack(masks))              # (K, G, P)
            self.probe_draw_count = self.count
            log(f"probe windows drawn at replay count {self.count}: {int(self.probes[1].sum())} windows")
        taus, mask = self.probes
        mask = mask & RP.probe_still_valid(self.count, self.N, taus, L)
        P = taus.shape[2]
        gflat = np.broadcast_to(np.arange(G)[None, :, None], taus.shape).reshape(K, G * P)
        tflat = taus.reshape(K, G * P)
        gb = jnp.asarray(self.gbar_eff(), jnp.float32)
        chunk = 32  # windows per forward: 32 x (L + 1) observations through the encoder
        pits, diffs, onps = [], [], []
        for i in range(0, G * P, chunk):
            self._check_preempt()
            gi = gflat[:, i:i + chunk]
            ti = tflat[:, i:i + chunk]
            if gi.shape[1] < chunk:  # pad the last chunk to the compiled shape
                padn = chunk - gi.shape[1]
                gi = np.concatenate([gi, np.repeat(gi[:, -1:], padn, 1)], 1)
                ti = np.concatenate([ti, np.repeat(ti[:, -1:], padn, 1)], 1)
            kt = jax.vmap(lambda k: jax.random.fold_in(jax.random.fold_in(k, self.step), i))(self.keys["probe"])
            p, dfr, o = self.horizon_fn(self.learner["params"], self.learner["target"], self.replay, gb,
                                        jnp.asarray(gi, jnp.int32), jnp.asarray(ti, jnp.int32), kt)
            pits.append(np.asarray(p))
            diffs.append(np.asarray(dfr))
            onps.append(np.asarray(o))
        pit = np.concatenate(pits, 1)[:, :G * P].reshape(K, G, P, L)
        dif = np.concatenate(diffs, 1)[:, :G * P].reshape(K, G, P, L)
        onp = np.concatenate(onps, 1)[:, :G * P].reshape(K, G, P, L)
        res = []
        for k in range(K):
            ks, bias, share, nk = [], [], [], []
            for g in range(G):
                nwin = int(mask[k, g].sum())
                rk, rb, rs_, rn = [], [], [], []
                for lv in range(L):
                    keep = mask[k, g] & onp[k, g, :, lv]
                    rk.append(LU.rnd(LU.ks_uniform(pit[k, g, keep, lv]), 4))
                    rb.append(LU.rnd(float(np.mean(dif[k, g, keep, lv])) if keep.any() else float("nan"), 4))
                    rs_.append(LU.rnd(keep.sum() / max(nwin, 1), 4))
                    rn.append(int(keep.sum()))
                ks.append(rk)
                bias.append(rb)
                share.append(rs_)
                nk.append(nwin)
            res.append(dict(ks=ks, bias=bias, share=share, n_windows=nk, drawn_at_count=self.probe_draw_count))
        return res

    def _eval_point(self, eval_index: int, do_eval: bool, conditions=None):
        """One evaluation point: per condition (owner amendment A2; [None] for study 2) an evaluation of the frozen
        model, its episode records and one eval.jsonl line per run, then (step, condition) is marked complete, so a
        resume redoes only a missing condition. Horizon check and task embedding go into the first line written."""
        cfg = self.cfg
        t0 = time.time()
        self._check_counters(f"evaluation point {eval_index}")
        hz = self.horizon_check() if (cfg.pdc and getattr(cfg, "level_n", 1) == 1 and self.specs is not None
                                     and self.count > cfg.L + 4) else None  # 1-step levels only (owner H7)
        gb = self.gbar_eff()
        emb = None
        net = getattr(self.anchor, "net", None)
        if net is not None and hasattr(net, "embedding_table") and getattr(net, "has_embedding", True):
            emb = np.asarray(jax.vmap(lambda p: net.embedding_table(p, self.G))(self.learner["params"]))
        if not do_eval:
            conds = [None]
        elif conditions is None:
            conds = [c for c in eval_conditions(cfg) if (self.step, cond_key(c)) not in self.eval_conds_done]
        else:
            conds = list(conditions)
        first = True
        for cond in conds:
            tc = time.time()
            ev = self.evaluate(eval_index, cond) if do_eval else None
            if ev is not None:
                self._write_eval_episodes(ev, eval_index, cond)
            for k in range(self.K):
                self._write_eval_line(k, eval_index, do_eval, cond, ev, gb, hz if first else None,
                                      emb if first else None, time.time() - tc)
            if do_eval:
                self.eval_conds_done.add((self.step, cond_key(cond)))
            first = False
            log(f"evaluation point {eval_index} at step {self.step}: "
                f"{('condition ' + str(cond)) if do_eval else 'horizon only'} took {time.time() - tc:.1f} s")
        log(f"evaluation point {eval_index} at step {self.step} ({len(conds)} condition(s); "
            f"{'horizon' if hz is not None else 'no horizon'}) took {time.time() - t0:.1f} s")

    def _write_eval_line(self, k, eval_index, do_eval, cond, ev, gb, hz, emb, seconds):
        cfg = self.cfg
        line = dict(step=self.step, eval_index=eval_index, kind="eval" if do_eval else "horizon",
                    counters=self._counters(), source="train")
        if do_eval and cfg.eval_conditions:
            line.update(condition=cond, sticky=C.condition_sticky(cfg, cond))
        pre = "eval" if cond in (None, "sticky_on") else f"eval_{cond}"     # W&B: primary keeps the study-2 names
        wbm = {}
        if ev is not None:
            base = ev[None]
            sc = base.score[k]
            mean = sc.mean(1)
            hn = LU.hns_list(cfg.games, mean)
            line.update(score=[LU.rnd_list(x, 6) for x in sc], mean=LU.rnd_list(mean, 6),
                        length=base.length[k].tolist(), truncated=base.truncated[k].astype(int).tolist(),
                        hns=None if hn is None else LU.rnd_list(hn), seconds=LU.rnd(base.seconds, 4))
            if cfg.eval_conditions:
                line["eval_env_seeds"] = [E.pool_eval_seed(cfg, self.seeds[k], g, eval_index, cond)
                                          for g in range(self.G)]
            if hn is not None:
                line["hns_iqm"] = LU.rnd(LU.iqm(hn))
                wbm[f"{pre}/hns_iqm"] = line["hns_iqm"]
            vb = LU.value_bias([tr for tr in base.traj if tr["run"] == k], gb[k], cfg.gamma, cfg.reward_scale,
                               cfg.gbar_floor, self.G)
            line["value_bias"] = vb
            bpre = "bias" if pre == "eval" else f"bias_{cond}"
            for i, g in enumerate(cfg.games):
                wbm[f"{pre}/score/{g}"] = float(mean[i])
                if hn is not None:
                    wbm[f"{pre}/hns/{g}"] = float(hn[i])
                if vb["bias"][i] is not None:
                    wbm[f"{bpre}/{g}"] = vb["bias"][i]
            finite = [b for b in vb["bias"] if b is not None]
            if finite:
                wbm[f"{bpre}/mean"] = float(np.mean(finite))
                wbm[f"{bpre}/std"] = float(np.std(finite))
            heads = {}
            for h, r in ev.items():
                if h is None:
                    continue
                hm = r.score[k].mean(1)
                hh = LU.hns_list(cfg.games, hm)
                heads[h] = dict(mean=LU.rnd_list(hm, 6), hns_iqm=None if hh is None else LU.rnd(LU.iqm(hh)))
                if hh is not None:
                    wbm[f"{pre}_head/{h}/hns_iqm"] = heads[h]["hns_iqm"]
            if heads:
                line["heads"] = heads
        if hz is not None:
            line["horizon"] = hz[k]
            for lv in range(cfg.L):
                col = lambda key: [row[lv] for row in hz[k][key] if row[lv] is not None]  # noqa: E731
                for key in ("ks", "bias", "share"):
                    v = col(key)
                    if v:
                        wbm[f"horizon/{key}/L{lv + 1}"] = float(np.mean(v))
        if emb is not None:
            line["embedding"] = [LU.rnd_list(row, 4) for row in emb[k]]
            self.wb[k].log_table("task_embedding", ["game"] + [f"e{j}" for j in range(emb.shape[2])],
                                 [[g] + emb[k, i].tolist() for i, g in enumerate(cfg.games)], self.step)
        line["gbar"] = LU.rnd_list(gb[k], 4)
        line["seconds_total"] = LU.rnd(seconds, 4)
        self.files[k].append("eval.jsonl", line)
        self.wb[k].log_metrics(wbm, self.step)

    def _counters(self) -> dict:
        """Training transitions (= joint steps; per learner), optimiser updates, replay samples drawn by updates."""
        return dict(transitions=self.step, updates=self.updates, replay_samples=self.samples)

    def _check_counters(self, where: str) -> None:
        """updates == updates_base + utd * max(0, count - learning_starts), samples == updates * batch; with a
        continuous replay (no resume without replay) updates == utd * max(0, step - learning_starts) (project.md
        §6.1; brief dms-core item 5)."""
        cfg = self.cfg
        exp = self.updates_base + int(cfg.utd) * max(0, self.count - int(cfg.learning_starts))
        assert self.updates == exp, f"{where}: {self.updates} optimiser updates, expected {exp}"
        assert self.samples == self.updates * cfg.batch_size, f"{where}: replay samples {self.samples}"
        if self.updates_base == 0 and self.count == self.step:
            assert self.updates == expected_updates(self.step, cfg), (where, self.updates, self.step)

    def _write_eval_episodes(self, ev: dict, eval_index: int, condition=None) -> None:
        """eval_episodes.jsonl: one line per evaluation episode (project.md §13; brief dms-core item 4; A2)."""
        extra = dict(commit=self._commit(), attempt=self.attempt, restarts=self.restarts, counters=self._counters(),
                     source="train")
        for head, r in ev.items():
            hname = head if head is not None else (self.specs[0].name if self.specs else "acting")
            for k, rec in eval_episode_records(self.cfg, self.seeds, self.lrs, r, eval_index, self.step, condition,
                                               hname, extra):
                self.files[k].append("eval_episodes.jsonl", rec)

    def _after_eval(self, eval_index: int) -> None:
        """Study-3 work after an evaluation (and its eval.jsonl line): diagnostics hook, milestone parameters, the
        parameter-change snapshot, and a recovery checkpoint (brief dms-core items 6-7)."""
        cfg = self.cfg
        if self.diag_module and eval_index not in self.diag_done:
            self.run_diagnostics(eval_index)
            self.diag_done.add(eval_index)
        if cfg.milestones:
            self.save_milestone()
        if self.step < cfg.steps:
            self._snapshot_for_update_diag(eval_index)
            self._upd_before = self.updates
        if self.ckpt_dir and cfg.ckpt_at_eval and self.step < cfg.steps:
            self.save_checkpoint(f"evaluation point {eval_index}")

    def write_summary(self, status: str):
        cfg = self.cfg
        for k, r in enumerate(self.runs):
            ts = LU.training_scores(self.episodes[k], self.step, self.G)
            hn = LU.hns_list(cfg.games, ts["score"])
            s = dict(status=status, step=self.step, steps_target=cfg.steps, wall=LU.rnd(self._wall(), 6),
                     train_score=LU.rnd_list(ts["score"], 6), train_n=ts["n"], train_fallback=ts["fallback"],
                     train_hns=None if hn is None else LU.rnd_list(hn),
                     train_hns_iqm=None if hn is None else LU.rnd(LU.iqm(hn)),
                     sps_mean=LU.rnd((self.step - self.step0) / max(time.time() - self.t_start, 1e-9), 4),
                     gpu=LU.gpu_mem_gb(), host_peak_gb=LU.rnd(LU.host_peak_gb(), 4), games=list(cfg.games))
            self.files[k].write_json("summary.json", s)
            if s["train_hns_iqm"] is not None:
                self.wb[k].log_metrics({"final/train_hns_iqm": s["train_hns_iqm"]}, self.step)

    # ------------------------------------------------------------------------------------------ the loop
    def run(self, stop_after_steps: int | None = None) -> dict:
        """Train until cfg.steps (or until `stop_after_steps` joint steps in this call: test hook). Returns a dict
        with "status" ("done" | "preempted" | "stopped"), "step", and host copies of the final learner."""
        cfg, K, G = self.cfg, self.K, self.G
        self.t_start = time.time()
        self.wall_before = 0.0
        self.step = 0
        self.count = 0
        self.gbar_max = np.zeros((K, G))
        self.gbar_seen = np.zeros((K, G), bool)
        self.rmax_seen = np.zeros((K, G))
        self.episodes = [[] for _ in range(K)]
        self.evals_done = set()
        self.diag_done = set()
        self.eval_conds_done = set()
        self.updates, self.samples, self.updates_base, self.restarts = 0, 0, 0, 0
        self._upd_snap, self._upd_before = None, 0
        self.last_ckpt_wall = time.time()
        self.last_ckpt_step = -1
        self.wandb_ids = []
        self.probes, self.probe_draw_count = None, None
        self.frame_chunks, self.frames_saved_upto, self._new_chunks = [], 0, set()
        self.learner = self._init_learner()
        self.replay = self._init_replay()
        log(f"replay allocated: {K} x {RP.nbytes(G, self.N) / 1e9:.2f} GB; GPU {LU.gpu_mem_gb()}")
        man = latest_checkpoint(self.ckpt_dir, validate=True)
        if man is not None:
            self.restore(man)
        resumed = man is not None
        self.acc = self._zero_acc(self.learner, self.replay)
        self.step0 = self.step
        self._setup_logging(resumed)
        self._usr1 = [False]
        prev_handler = None
        try:
            prev_handler = signal.signal(signal.SIGUSR1, lambda *_: self._usr1.__setitem__(0, True))
        except ValueError:  # not in the main thread
            pass
        status = "done"
        envs = E.TrainEnvs(cfg, self.seeds, start_step=self.step)
        try:
            frame, tig, stack = envs.reset()
            self.seg = [[[] for _ in range(G)] for _ in range(K)]
            self._new_bin()
            eval_pts = cfg.eval_points()
            n_this_call = 0
            last_log = time.time()
            log(f"start: step {self.step}/{cfg.steps}, K={K}, seeds={self.seeds}, lrs={self.lrs}, "
                f"mode={'fused' if cfg.fused else 'overlap'}")
            # an evaluation point interrupted by a preemption: the checkpoint holds that step's parameters
            for i, p in enumerate(eval_pts):
                if p <= self.step and p not in self.evals_done:
                    self._eval_point(i, do_eval=True)      # only the conditions not yet complete (A2)
                    self.evals_done.add(p)
                    self._after_eval(i)
                elif p == self.step and self.diag_module and i not in self.diag_done:
                    self.run_diagnostics(i)       # evaluated, but the hook was interrupted
                    self.diag_done.add(i)
            if self.step in eval_pts and self.step < cfg.steps and self._upd_snap is None:
                self._snapshot_for_update_diag(eval_pts.index(self.step))
                self._upd_before = self.updates
            while self.step < cfg.steps:
                if stop_after_steps is not None and n_this_call >= stop_after_steps:
                    status = "stopped"
                    break
                self._check_preempt()
                t = self.step
                eps = np.float32(cfg.epsilon(t))
                learning = self.count >= cfg.learning_starts
                gb = jnp.asarray(self.gbar_eff(), jnp.float32)
                h0 = time.perf_counter()
                if learning and cfg.fused:
                    a_dev, self.learner, self.acc = self.fused_fn(self.learner, self.acc, self.replay, stack, eps,
                                                                  np.int32(t), self.keys["act"], self.keys["upd"], gb)
                    a = np.asarray(a_dev)
                    h1 = time.perf_counter()
                    out = envs.step(a)
                elif learning:
                    a = np.asarray(self.act_fn(self.learner["params"], stack, eps, np.int32(t), self.keys["act"])[0])
                    h1 = time.perf_counter()
                    envs.send(a)
                    self.learner, self.acc = self.update_fn(self.learner, self.acc, self.replay, gb, np.int32(t),
                                                            self.keys["upd"])
                    out = envs.recv()
                else:
                    a = np.asarray(self.act_fn(self.learner["params"], stack, eps, np.int32(t), self.keys["act"])[0])
                    h1 = time.perf_counter()
                    out = envs.step(a)
                h2 = time.perf_counter()
                self.replay = self.store_fn(self.replay, frame, tig, a, out.reward, out.done)
                self.count += 1
                h3 = time.perf_counter()
                # host bookkeeping: segments (Gbar), finished games, next state
                rew, done, trunc = out.reward, out.done, out.truncated
                for k in range(K):
                    for g in range(G):
                        self.seg[k][g].append(float(rew[k, g]))
                        self.rmax_seen[k, g] = max(self.rmax_seen[k, g], abs(float(rew[k, g])))
                        if done[k, g] or trunc[k, g]:
                            self._segment_end(k, g)
                for (k, g, ret, length, how) in out.ended:
                    e = (t + 1, g, ret, length, how)
                    self.episodes[k].append(e)
                    self.files[k].append("episodes.jsonl", [t + 1, g, LU.rnd(ret, 8), length, how])
                    self.bin["ret"][k, g] += ret
                    self.bin["n"][k, g] += 1
                frame, tig, stack = out.frame, out.tig, out.stack
                self.step = t + 1
                n_this_call += 1
                b = self.bin
                b["wait"] += h1 - h0
                b["env"] += out.env_seconds
                b["store"] += h3 - h2
                b["upd"] += int(learning)
                if learning:
                    self.updates += int(cfg.utd)
                    self.samples += int(cfg.utd) * int(cfg.batch_size)
                    if self._upd_snap is not None:
                        self._write_update_diag()
                b["host"] += time.perf_counter() - h3
                # periodic work
                if learning and cfg.diag_every > 0 and self.step % cfg.diag_every == 0:
                    d = self.diag_fn(self.learner, self.replay, gb, np.int32(t), self.keys["diag"])
                    b["diag"] = {m: np.asarray(v) for m, v in d.items()}
                gn_period = max(1, cfg.gradnorm_every // max(cfg.utd, 1))
                if learning and cfg.gradnorm_every > 0 and self.step % gn_period == 0:
                    d = self.gradnorm_fn(self.learner, self.replay, gb, np.int32(t), self.keys["gnorm"])
                    b["gn"] = b["gn"] or {}
                    for m, v in d.items():
                        b["gn"].setdefault(m, []).append((self.step, np.asarray(v)))
                if self.step % cfg.log_every == 0 or time.time() - last_log > cfg.flush_secs:
                    self._flush_bin()
                    last_log = time.time()
                if self.step in eval_pts and self.step not in self.evals_done:
                    self._flush_bin()
                    self._eval_point(eval_pts.index(self.step), do_eval=True)
                    self.evals_done.add(self.step)
                    self.write_summary("running" if self.step < cfg.steps else "done")
                    self._after_eval(eval_pts.index(self.step))
                elif cfg.horizon_every > 0 and self.step % cfg.horizon_every == 0 and learning:
                    self._eval_point(-1, do_eval=False)
                if self.last_ckpt_step == self.step:
                    pass                          # already saved at this step (evaluation-point checkpoint)
                elif self.ckpt_dir and cfg.ckpt_every > 0 and self.step % cfg.ckpt_every == 0 \
                        and self.step < cfg.steps:
                    self.save_checkpoint("periodic")
                elif self.ckpt_dir and cfg.ckpt_secs > 0 and time.time() - self.last_ckpt_wall >= cfg.ckpt_secs \
                        and self.step < cfg.steps:
                    self.save_checkpoint("wall clock")
        except Preempted:
            status = "preempted"
            log(f"preemption notice at step {self.step}: saving and exiting with {EXIT_PREEMPTED}")
        finally:
            envs.close()
            if prev_handler is not None:
                signal.signal(signal.SIGUSR1, prev_handler)
        self._flush_bin()
        self.write_summary(status)
        if self.ckpt_dir:
            self.save_checkpoint({"done": "final", "preempted": "preemption", "stopped": "stopped"}[status])
        sps = (self.step - self.step0) / max(time.time() - self.t_start, 1e-9)
        log(f"{status}: step {self.step}; {self.step - self.step0} joint steps in {time.time() - self.t_start:.1f} s "
            f"({sps:.2f} joint steps/s incl. compile, evals, checkpoints); GPU {LU.gpu_mem_gb()}")
        for k in range(K):
            self.wb[k].finish(exit_code=EXIT_PREEMPTED if status == "preempted" else 0)
            self.files[k].close()
        return dict(status=status, step=self.step, count=self.count,
                    params=jax.device_get(self.learner["params"]), target=jax.device_get(self.learner["target"]),
                    gbar=self.gbar_eff(), episodes=self.episodes, sps=sps)


# ===================================================================================================== backfill
def load_milestone_params(anchor, path: str, seed: int):
    """(online params of run `seed` with a leading learner axis of 1, step) from <ckpt>/milestones/step-N.npz."""
    template = jax.eval_shape(anchor.init, jax.random.PRNGKey(0))
    paths, treedef = jax.tree_util.tree_flatten_with_path(template)
    with np.load(path) as z:
        seeds = [int(x) for x in z["seeds"]]
        assert int(seed) in seeds, f"seed {seed} not in milestone {path} (seeds {seeds})"
        k = seeds.index(int(seed))
        leaves = []
        for pth, sd in paths:
            key = "online/" + "/".join(getattr(q, "key", str(q)) for q in pth)
            x = z[key][k]
            assert x.shape == sd.shape and x.dtype == np.float32, (key, x.shape, sd.shape, x.dtype)
            leaves.append(jnp.asarray(x)[None])
        step = int(z["step"])
    return jax.tree_util.tree_unflatten(treedef, leaves), step


def backfill_eval(run_dir: str, milestone: str, condition: str, out_dir: str | None = None) -> dict:
    """Evaluate a milestone (online parameters only) under one condition and append the records with
    source="backfill" (owner amendment A2). run_dir holds the run's config.json; records go to out_dir (default
    run_dir): eval_episodes.jsonl (one line per episode) and one eval.jsonl summary line.

    The evaluation is the in-run one: same policy code (make_eval_policy), same evaluation keys (run_keys(seed)
    ["eval"] folded with eval index and condition), same pool seeds and settings. It refuses to write a duplicate of
    an existing (eval index, condition) record. Value bias is not computed (it needs the run's Gbar at that step).
    Counters in the records are inferred from the step (marked "inferred").
    """
    from . import anchors as A

    out_dir = out_dir or run_dir
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    cfg = C.from_dict(conf["cfg"])
    seed, lr = int(conf["seed"]), float(conf["lr"])
    assert condition in C.EVAL_CONDITIONS, condition
    anchor = A.make(dataclasses.replace(cfg, feat_grad_norms=False))
    params, step = load_milestone_params(anchor, milestone, seed)
    pts = cfg.eval_points()
    assert step in pts, f"milestone step {step} is not an evaluation point of this run"
    eval_index = pts.index(step)
    ep_path = os.path.join(out_dir, "eval_episodes.jsonl")
    if os.path.exists(ep_path):
        with open(ep_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rc = r.get("condition") or "sticky_on"     # a study-2 style record is a sticky_on evaluation
                if r.get("eval_index") == eval_index and rc == condition:
                    raise ValueError(f"{ep_path} already holds eval index {eval_index} condition {condition}")
    policy_fn = make_eval_policy(anchor, cfg)
    ekeys = run_keys(seed)["eval"][None]
    counter = [0]

    def policy(stack, task_b):
        kt = eval_step_keys(ekeys, eval_index, condition, counter[0])
        counter[0] += 1
        a, q = policy_fn(params, stack, jnp.asarray(task_b), kt, None)
        return np.asarray(a), np.asarray(q)

    r = E.run_eval(cfg, [seed], eval_index, policy, record=False, condition=condition)
    ups = expected_updates(step, cfg)
    extra = dict(source="backfill", milestone=os.path.basename(milestone), commit=conf.get("commit"),
                 attempt=conf.get("attempt"), restarts=None,
                 counters=dict(transitions=step, updates=ups, replay_samples=ups * cfg.batch_size, inferred=True))
    os.makedirs(out_dir, exist_ok=True)
    files = LU.RunFiles(out_dir)
    for _, rec in eval_episode_records(cfg, [seed], [lr], r, eval_index, step, condition, anchor.specs[0].name, extra):
        files.append("eval_episodes.jsonl", rec)
    sc = r.score[0]
    summary = dict(step=step, eval_index=eval_index, kind="eval", source="backfill", condition=condition,
                   sticky=C.condition_sticky(cfg, condition), milestone=os.path.basename(milestone),
                   score=[LU.rnd_list(x, 6) for x in sc], mean=LU.rnd_list(sc.mean(1), 6),
                   length=r.length[0].tolist(), truncated=r.truncated[0].astype(int).tolist(),
                   eval_env_seeds=[E.pool_eval_seed(cfg, seed, g, eval_index, condition) for g in range(cfg.n_games)],
                   seconds=LU.rnd(r.seconds, 4), counters=extra["counters"])
    files.append("eval.jsonl", summary)
    files.close()
    log(f"backfill: {os.path.basename(milestone)} condition {condition}: mean {summary['mean']} in {r.seconds:.1f} s")
    return summary


# ===================================================================================================== CLI
def _list(s, typ):
    return [typ(x) for x in str(s).split(",") if x != ""]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Phase 2 multi-task Atari training (mta-spec).")
    p.add_argument("--anchor", default="c51", choices=C.ANCHORS)
    p.add_argument("--seed", default="0", help="seed, or comma list for K packed runs")
    p.add_argument("--lr", default=None, help="learning rate, or comma list (one per seed)")
    p.add_argument("--steps", type=int, default=100_000, help="agent steps per game (= joint steps)")
    p.add_argument("--out", default=None, help="compact files (default $AE_RESULTS)")
    p.add_argument("--ckpt", default=None, help="checkpoint directory; resume when it holds a checkpoint")
    p.add_argument("--ckpt-replay", action="store_true", help="also checkpoint the replay (compressed frames)")
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--group", default="pmt-dev")
    p.add_argument("--expid", default=None)
    p.add_argument("--setting", default=None, help="setting label in the W&B run name (default lr<lr>)")
    p.add_argument("--wandb", default="online", choices=("online", "offline", "disabled"))
    p.add_argument("--wandb-dir", default=None)
    p.add_argument("--eval-all-heads", action="store_true")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-games", type=int, default=None)
    p.add_argument("--eval-max-steps", type=int, default=None)
    p.add_argument("--m", type=int, default=None)
    p.add_argument("--M", type=int, default=None)
    p.add_argument("--L", type=int, default=None)
    p.add_argument("--sigma-per-bin", type=float, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--diag-every", type=int, default=None, help="joint steps between per-task diagnostics")
    p.add_argument("--gradnorm-every", type=int, default=None,
                   help="updates between per-head gradient norms (default 1000; 0 = off)")
    p.add_argument("--horizon-every", type=int, default=None)
    p.add_argument("--probe-windows", type=int, default=None)
    p.add_argument("--mode", default="fused", choices=("fused", "overlap"))
    p.add_argument("--max-gpu-used-gb", type=float, default=2.0, help="fail if the GPU holds more before start")
    # study 3 (brief dms-core)
    p.add_argument("--games", default=None, help="comma list of games (default: the 26 study-2 games); study 3: one")
    p.add_argument("--net", default="impala", choices=C.NETS, help="impala (Group A) | nature (Group B)")
    p.add_argument("--conv-impl", default=None, choices=("lax", "patch"), help="Group B convolution implementation")
    p.add_argument("--eval-schedule", default="every", choices=C.EVAL_SCHEDULES,
                   help="every (study 2) | dms (study 3: 35 points + study-3 checkpoint/milestone defaults)")
    p.add_argument("--ckpt-secs", type=float, default=None, help="wall seconds between checkpoints (dms: 1800)")
    p.add_argument("--ckpt-keep", type=int, default=None, help="recovery checkpoints kept (default 1; dms: 2)")
    p.add_argument("--diag-module", default=None, help="MODULE with run(trainer, eval_index), after each evaluation")
    p.add_argument("--attempt", type=int, default=1, help="attempt number (a fresh initialisation is a new attempt)")
    p.add_argument("--eval-points", default=None, help="TEST ONLY: comma list of evaluation steps")
    p.add_argument("--eval-conditions", default=None,
                   help="comma list of sticky_on,sticky_off, or 'none' (default none; dms: sticky_on,sticky_off)")
    p.add_argument("--deterministic", action="store_true",
                   help="XLA deterministic GPU ops (bitwise-reproducible runs and resumes; slower scatter/convs)")
    # test flags
    p.add_argument("--sticky", type=float, default=None, help="sticky-action probability (default 0.25; owner H7 control: 0)")
    p.add_argument("--noop-max", type=int, default=None, help="max random no-ops at reset (default 1; owner H7 control: 30)")
    p.add_argument("--level-n", type=int, default=None, help="PDC levels: 1-step (default) or 3-step backups (owner H7)")
    p.add_argument("--learning-starts", type=int, default=None, help="TEST ONLY")
    p.add_argument("--replay-capacity", type=int, default=None, help="TEST ONLY")
    p.add_argument("--max-episode-steps", type=int, default=None, help="TEST ONLY")
    p.add_argument("--anchor-impl", default=None, help="TEST ONLY: module:attr building the anchor from cfg")
    p.add_argument("--stop-after", type=int, default=None, help="TEST ONLY: stop after this many joint steps")
    return p.parse_args(argv)


def config_from_args(a) -> tuple:
    seeds = _list(a.seed, int)
    lrs = _list(a.lr, float) if a.lr is not None else [1e-4]
    if len(lrs) == 1:
        lrs = lrs * len(seeds)
    assert len(lrs) == len(seeds), "give one lr, or one per seed"
    kw = dict(anchor=a.anchor, steps=a.steps, lr=lrs[0], fused=(a.mode == "fused"), eval_all_heads=a.eval_all_heads)
    kw["net"] = getattr(a, "net", "impala")
    kw["eval_schedule"] = getattr(a, "eval_schedule", "every")
    if getattr(a, "games", None):
        games = tuple(_list(a.games, str))
        unknown = [g for g in games if g not in C.GAMES]
        assert not unknown, f"unknown games {unknown}; names as in config.GAMES"
        assert len(set(games)) == len(games), games
        kw.update(games=games, n_tasks=len(games), per_game=C.Config.batch_size // len(games))
    if kw["eval_schedule"] == "dms":  # study-3 bookkeeping defaults (project.md §12)
        kw.update(ckpt_keep=2, ckpt_secs=1800.0, ckpt_at_eval=True, milestones=True,
                  eval_conditions=("sticky_on", "sticky_off"))           # owner amendment A2
    ec = getattr(a, "eval_conditions", None)
    if ec is not None:
        kw["eval_conditions"] = () if ec == "none" else tuple(_list(ec, str))
    for name in ("conv_impl", "ckpt_secs", "ckpt_keep"):
        v = getattr(a, name, None)
        if v is not None:
            kw[name] = v
    if getattr(a, "eval_points", None):
        kw["eval_points_override"] = tuple(_list(a.eval_points, int))
    for name, attr in (("ckpt_every", "ckpt_every"), ("eval_every", "eval_every"), ("eval_games", "eval_games"),
                       ("eval_max_steps", "eval_max_steps"), ("m", "m"), ("M", "M"), ("L", "L"),
                       ("sigma_per_bin", "sigma_per_bin"), ("log_every", "log_every"), ("diag_every", "diag_every"),
                       ("gradnorm_every", "gradnorm_every"),
                       ("horizon_every", "horizon_every"), ("probe_windows", "probe_windows"),
                       ("learning_starts", "learning_starts"), ("replay_capacity", "replay_capacity"),
                       ("max_episode_steps", "max_episode_steps"), ("sticky", "sticky"), ("noop_max", "noop_max"), ("level_n", "level_n")):
        v = getattr(a, attr)
        if v is not None:
            kw[name] = v
    return C.Config(**kw), seeds, lrs


def load_anchor_impl(spec: str, cfg):
    mod, attr = spec.split(":")
    return getattr(importlib.import_module(mod), attr)(cfg)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.deterministic:  # must precede the first JAX computation (backend initialisation)
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()
    cfg, seeds, lrs = config_from_args(a)
    anchor = load_anchor_impl(a.anchor_impl, cfg) if a.anchor_impl else None
    tr = Trainer(cfg, seeds, lrs, out=a.out, ckpt_dir=a.ckpt, ckpt_replay=a.ckpt_replay, anchor=anchor,
                 wandb_mode=a.wandb, group=a.group, expid=a.expid, setting=a.setting, wandb_dir=a.wandb_dir,
                 max_gpu_used_gb=a.max_gpu_used_gb, diag_module=a.diag_module, attempt=a.attempt)
    res = tr.run(stop_after_steps=a.stop_after)
    if res["status"] == "preempted":
        return EXIT_PREEMPTED
    return 0


if __name__ == "__main__":
    sys.exit(main())
