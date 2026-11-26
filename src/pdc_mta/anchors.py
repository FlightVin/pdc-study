"""The six Phase 2 anchors (mta-spec §4): network, augmentation, targets, loss, acting values.

Interface used by the training loop:
    a = anchors.make(cfg)                 # cfg: AnchorConfig, dict, or any object with matching attributes
    params = a.init(rng)
    loss, metrics = a.loss_fn(params, target_params, batch, aug_key, cfg)
    q = a.act_values(params, obs, task)   # (B, 18) acting-head means
    means = a.head_means(params, obs, task)   # {head name: (B, 18)}
    norms = a.head_grad_norms(params, target_params, batch, aug_key)   # optional, every N updates (see below)

Batch (all arrays on device): obs0, obs1, obs3 uint8 (B, 84, 84, 4); act0 int (B,); task int (B,);
rew float (B, 3) normalised rewards r~_t..r~_{t+2}; done float (B, 3) d_t..d_{t+2}.

Head names: anchors 1–4 "main"; PDC anchors "base", "L1".."L<L>". The acting head is "main" or "base".

Metrics of loss_fn (scalars): "loss/total"; per head h: "loss/h" (CE, quantile Huber or squared error, batch mean),
"q_pred/h" (head mean at (s_0, a_0)), "q_target/h" (mean of the target), "gnorm_feat/h" (L2 norm of the gradient of
head h's loss w.r.t. the shared torso output h_0 (B, 512); cheap, every update; off with feat_grad_norms=False);
anchor 4 also "loss_surrogate/main" (the differentiated surrogate; its value is not a loss).

Per-head gradient norms w.r.t. ALL shared parameters (encoder, embedding, torso) come from head_grad_norms(): one
forward, then one trunk backward per head (run sequentially with lax.map to bound memory). Cost about
(number of heads) x (one trunk backward): about 9 backwards for the PDC anchors at L = 8. Call it every N updates
(e.g. N = 1000); the GPU test prints its measured time.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import optax

from . import heads as H
from . import losses as LS
from .net import HeadSpec, Network

_NAMES = {"hl": 1, "hlgauss": 1, "hl_gauss": 1, "c51": 2, "qr": 3, "c51_precond": 4, "c51p": 4,
          "pdc_hl_c51": 5, "pdc_c51": 5, "pdc_mse_qr": 6, "pdc_qr": 6,
          "twohot": 7, "two_hot": 7}


@dataclasses.dataclass(frozen=True)
class AnchorConfig:
    """Anchor settings; defaults are the centre values of mta-spec §2–§4."""

    anchor: int = 1                 # 1..6 (mta-spec §4 table) or a family name
    m: int = 101                    # atoms / bins
    M: int = 200                    # quantiles
    L: int = 8                      # PDC levels
    sigma_per_bin: float = 0.75     # HL-Gauss sigma in bin widths
    gamma: float = 0.99
    kappa: float = 1.0              # quantile Huber threshold
    channels: tuple = (128, 256, 256)
    n_tasks: int = 26
    embed_dim: int = 32
    width: int = 512
    depth: int = 1
    n_actions: int = 18
    augment: bool = True            # DrQ random shift (pad 4, edge replicate, random crop)
    pad: int = 4
    feat_grad_norms: bool = True    # cheap per-head gradient norms w.r.t. the torso output, every update
    dtype: str = "float32"          # "float64" only for CPU tests
    level_n: int = 1                # PDC levels: 1-step backups (design default); 3 = the base's 3-step window (owner H7)
    net: str = "impala"             # "impala" (Group A, study 2) | "nature" (Group B, study 3 project.md §5.2)
    conv_impl: str = "lax"          # Group B convolutions: "lax" | "patch" (same function)

    def __post_init__(self):
        assert self.net in ("impala", "nature"), self.net
        assert int(self.level_n) in (1, 3), f"level_n must be 1 or 3, got {self.level_n}"
        a = self.anchor
        if isinstance(a, str):
            a = int(a) if a.isdigit() else _NAMES[a.lower()]
        object.__setattr__(self, "anchor", int(a))
        object.__setattr__(self, "channels", tuple(int(c) for c in self.channels))
        assert 1 <= self.anchor <= 7, self.anchor


def coerce_config(cfg) -> AnchorConfig:
    """AnchorConfig from an AnchorConfig, a dict, or any object with (a subset of) the AnchorConfig attributes."""
    if isinstance(cfg, AnchorConfig):
        return cfg
    names = [f.name for f in dataclasses.fields(AnchorConfig)]
    if isinstance(cfg, dict):
        kw = {k: cfg[k] for k in names if k in cfg}
    else:
        kw = {k: getattr(cfg, k) for k in names if hasattr(cfg, k)}
    return AnchorConfig(**kw)


def head_specs(cfg: AnchorConfig) -> tuple:
    """The head set of an anchor (mta-spec §4 table). The first spec is the acting head."""
    fam = LS.FAMILIES[cfg.anchor]
    if fam == "hl":
        return (HeadSpec("main", "categorical", cfg.m, "bins"),)
    if fam in ("c51", "c51_precond", "twohot"):
        return (HeadSpec("main", "categorical", cfg.m, "atoms"),)
    if fam == "qr":
        return (HeadSpec("main", "quantile", cfg.M),)
    if fam == "pdc_hl_c51":
        return (HeadSpec("base", "categorical", cfg.m, "bins"),) + tuple(
            HeadSpec(f"L{k}", "categorical", cfg.m, "atoms") for k in range(1, cfg.L + 1))
    if fam == "pdc_mse_qr":
        return (HeadSpec("base", "scalar", 1),) + tuple(
            HeadSpec(f"L{k}", "quantile", cfg.M) for k in range(1, cfg.L + 1))
    raise ValueError(fam)


def random_shift(obs: jnp.ndarray, key, pad: int = 4) -> jnp.ndarray:
    """DrQ random shift (mta-spec §3): pad `pad` pixels (edge replicate), random H x W crop, per observation.

    obs (B, H, W, C) uint8 -> (B, H, W, C) uint8. Offsets are uniform on {0..2 pad}^2, independent per observation.
    """
    B, Hh, W, C = obs.shape
    padded = jnp.pad(obs, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    offs = jax.random.randint(key, (B, 2), 0, 2 * pad + 1)

    def crop(img, o):
        return jax.lax.dynamic_slice(img, (o[0], o[1], 0), (Hh, W, C))

    return jax.vmap(crop)(padded, offs)


class Anchor:
    """One anchor: its network, head set, targets and loss (mta-spec §2–§4). All methods are pure and jit-able."""

    def __init__(self, cfg):
        self.cfg = coerce_config(cfg)
        c = self.cfg
        self.family = LS.FAMILIES[c.anchor]
        self.pdc = self.family.startswith("pdc")
        self.specs = head_specs(c)
        self.acting = self.specs[0].name
        self.dtype = jnp.dtype(c.dtype)
        self.net = Network(self.specs, channels=c.channels, n_tasks=c.n_tasks, embed_dim=c.embed_dim,
                           width=c.width, depth=c.depth, n_actions=c.n_actions, dtype=self.dtype, net=c.net,
                           conv_impl=c.conv_impl)
        self.c_m = H.precond_scale(c.m) if self.family == "c51_precond" else None
        self.sigma = H.hl_sigma(c.m, c.sigma_per_bin)

    # ---------------------------------------------------------------- network
    def init(self, rng) -> dict:
        return self.net.init(rng)

    def head_means(self, params, obs, task) -> dict:
        """{head name: (B, A)} head means for every head (mta-spec §4)."""
        out = self.net.apply(params, obs, task)
        return {s.name: LS.head_mean(s, out[s.name]) for s in self.specs}

    def act_values(self, params, obs, task) -> jnp.ndarray:
        """(B, A) means of the acting head (main, or the PDC base)."""
        spec = self.specs[0]
        return LS.head_mean(spec, self.net.apply(params, obs, task)[spec.name])

    # ---------------------------------------------------------------- targets
    def augment(self, batch, aug_key):
        """Augmented (obs0, obs1, obs3), each with an independent random shift; identity if augment=False."""
        k0, k1, k3 = jax.random.split(aug_key, 3)
        obs = (batch["obs0"], batch["obs1"], batch["obs3"])
        if not self.cfg.augment:
            return obs
        return tuple(random_shift(o, k, self.cfg.pad) for o, k in zip(obs, (k0, k1, k3)))

    def _targets(self, params, target_params, batch, obs1, obs3) -> dict:
        p_sg = jax.lax.stop_gradient(params)
        t_sg = jax.lax.stop_gradient(target_params)
        task = batch["task"]
        rew = batch["rew"].astype(self.dtype)
        done = batch["done"].astype(self.dtype)
        if self.pdc:  # one online and one target forward on [s_1; s_3]
            B = obs1.shape[0]
            obs13 = jnp.concatenate([obs1, obs3], axis=0)
            task13 = jnp.concatenate([task, task], axis=0)
            on = self.net.apply(p_sg, obs13, task13)
            tg = self.net.apply(t_sg, obs13, task13)
            on1 = {k: v[:B] for k, v in on.items()}
            on3 = {k: v[B:] for k, v in on.items()}
            tg1 = {k: v[:B] for k, v in tg.items()}
            tg3 = {k: v[B:] for k, v in tg.items()}
        else:
            on1 = tg1 = None
            on3 = self.net.apply(p_sg, obs3, task)
            tg3 = self.net.apply(t_sg, obs3, task)
        return LS.compute_targets(self.family, self.specs, on1, on3, tg1, tg3, rew, done, self.cfg.gamma,
                                  self.cfg.sigma_per_bin, level_n=self.cfg.level_n)

    def targets(self, params, target_params, batch, aug_key) -> dict:
        """The targets loss_fn uses for this batch and aug_key (for tests and diagnostics)."""
        _, obs1, obs3 = self.augment(batch, aug_key)
        return self._targets(params, target_params, batch, obs1, obs3)

    def _head_loss(self, spec, x_all, act0, target) -> dict:
        return LS.head_loss(self.family, spec, x_all, act0, target, self.c_m, self.cfg.kappa)

    # ---------------------------------------------------------------- loss
    def loss_fn(self, params, target_params, batch, aug_key, cfg=None):
        """(loss, metrics). loss = sum over heads of the batch-mean head loss, weight 1 (mta-spec §4).

        `cfg` is accepted for interface compatibility; the config bound at make() is used.
        """
        obs0, obs1, obs3 = self.augment(batch, aug_key)
        tgt = self._targets(params, target_params, batch, obs1, obs3)
        act0 = batch["act0"]
        h0 = self.net.features(params, obs0, batch["task"])
        out0 = self.net.heads(params, h0)
        total = jnp.zeros((), self.dtype)
        metrics = {}
        for s in self.specs:
            r = self._head_loss(s, out0[s.name], act0, tgt[s.name])
            total = total + jnp.mean(r["opt"])
            metrics[f"loss/{s.name}"] = jnp.mean(r["loss"])
            metrics[f"q_pred/{s.name}"] = jnp.mean(r["pred"])
            metrics[f"q_target/{s.name}"] = jnp.mean(r["target"])
            if self.family == "c51_precond":
                metrics[f"loss_surrogate/{s.name}"] = jnp.mean(r["opt"])
        if self.cfg.feat_grad_norms:
            metrics.update(self._feat_grad_norms(params, h0, act0, tgt))
        metrics["loss/total"] = total
        return total, metrics

    def _head_loss_on_h(self, spec, head_params, h, act0, tgt):
        out = self.net.heads(head_params, h)
        return jnp.mean(self._head_loss(spec, out[spec.name], act0, tgt[spec.name])["opt"])

    def _feat_grad_norms(self, params, h0, act0, tgt) -> dict:
        """||d loss_h / d h_0|| per head, with h_0 the shared torso output (B, width). No gradient flows."""
        p_sg = jax.lax.stop_gradient(params)
        h_sg = jax.lax.stop_gradient(h0)
        out = {}
        for s in self.specs:
            g = jax.grad(lambda hh, s=s: self._head_loss_on_h(s, p_sg, hh, act0, tgt))(h_sg)
            out[f"gnorm_feat/{s.name}"] = jnp.sqrt(jnp.sum(g * g))
        return out

    def head_grad_norms(self, params, target_params, batch, aug_key) -> dict:
        """{"gnorm_shared/h": ||grad of head h's loss w.r.t. the shared (trunk) parameters||} per head.

        Uses the same augmentation and targets as loss_fn for the same aug_key. Cost: see the module docstring.
        """
        obs0, obs1, obs3 = self.augment(batch, aug_key)
        tgt = self._targets(params, target_params, batch, obs1, obs3)
        act0, task = batch["act0"], batch["task"]

        def feats(trunk):
            return self.net.features({"trunk": trunk, "heads": params["heads"]}, obs0, task)

        h0, vjp = jax.vjp(feats, params["trunk"])
        cots = jnp.stack([jax.grad(lambda hh, s=s: self._head_loss_on_h(s, params, hh, act0, tgt))(h0)
                          for s in self.specs])

        def norm_one(c):
            (g,) = vjp(c)
            return optax.global_norm(g)

        norms = jax.lax.map(norm_one, cots)
        return {f"gnorm_shared/{s.name}": norms[i] for i, s in enumerate(self.specs)}


def make(cfg) -> Anchor:
    """Build an anchor from a config (AnchorConfig, dict, or object with AnchorConfig attributes)."""
    return Anchor(cfg)


# -------------------------------------------------------------------- optimiser helpers (mta-spec §2)
def make_optimizer(lr: float, weight_decay: float = 1e-4, eps: float = 1.5e-4):
    """AdamW (weight decay 1e-4 [BRC], Adam eps 1.5e-4 [DrQ], betas 0.9/0.999), no gradient clipping."""
    return optax.adamw(learning_rate=lr, b1=0.9, b2=0.999, eps=eps, weight_decay=weight_decay)


def polyak(target_params, params, tau: float = 5e-3):
    """target <- (1 - tau) target + tau online (mta-spec §2; after every gradient update)."""
    return jax.tree_util.tree_map(lambda t, o: (1.0 - tau) * t + tau * o, target_params, params)


def make_update(anchor: Anchor, optimizer, tau: float = 5e-3):
    """One gradient update + Polyak step: (params, target_params, opt_state, batch, aug_key) -> (..., metrics)."""

    def update(params, target_params, opt_state, batch, aug_key):
        (_, metrics), grads = jax.value_and_grad(anchor.loss_fn, has_aux=True)(params, target_params, batch, aug_key)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        target_params = polyak(target_params, params, tau)
        metrics = dict(metrics, grad_norm=optax.global_norm(grads))
        return params, target_params, opt_state, metrics

    return update
