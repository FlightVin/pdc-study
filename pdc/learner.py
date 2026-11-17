"""Packed value learners: every (arm, seed) learner of one game is updated in one compiled call.

Arms with the same head structure form a family and are vmapped; per-learner settings (target type, lr, Adam eps,
acting head, controls) are arrays. Spec: slurm-agentic-engineering/context/pdc-spec.md §2-§4.
"""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from pdc import losses as LS
from pdc.nets import QNet

GAMMA = 0.99
N_LEVELS = 4
TB1 = (6.25e-5, 1.5e-4)        # DQN+Adam (Tab. B.1)
TB2 = (2.5e-4, 3.125e-4)       # C51 / two-hot / HL-Gauss (Tab. B.2, B.3)
QR1 = (5e-5, 3.125e-4)         # QR-DQN-1 (Dabney et al. 2018)

CAT_TWOHOT, CAT_HL, CAT_C51 = 0, 1, 2


@dataclass(frozen=True)
class Arm:
    name: str
    base: str            # scalar | cat | qr
    levels: str          # none | cat | qr
    cat_type: int = 0    # for a cat base: twohot / hl / c51
    lr: float = TB1[0]
    eps: float = TB1[1]
    act_rand: int = 0    # 0: base head acts; 1: random head (base + levels)
    level_sg: int = 0    # control: stop-gradient between level heads and trunk
    dup: int = 0         # control: every level gets the level-1 target (l1x4)

    @property
    def family(self):
        return (self.base, self.levels)


def _pdc(base, lev, act, **kw):
    b = ("scalar", 0, TB1) if base == "mse" else ("cat", CAT_HL, TB2)
    name = f"pdc-{base}-{lev}-{act}" + kw.pop("suffix", "")
    return Arm(name, b[0], "cat" if lev == "c51" else "qr", b[1], b[2][0], b[2][1], int(act == "rand"), **kw)


ARMS = {a.name: a for a in [
    Arm("mse", "scalar", "none", 0, *TB1),
    Arm("twohot", "cat", "none", CAT_TWOHOT, *TB2),
    Arm("hlgauss", "cat", "none", CAT_HL, *TB2),
    Arm("c51", "cat", "none", CAT_C51, *TB2),
    Arm("qr", "qr", "none", 0, *QR1),
] + [_pdc(b, l, a) for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")] + [
    _pdc("mse", "c51", "base", level_sg=1, suffix="-sg"),
    _pdc("mse", "c51", "base", dup=1, suffix="-l1x4"),
]}
REQUIRED_ARMS = ["mse", "twohot", "hlgauss", "c51", "qr"] + [
    f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")]


# ----------------------------------------------------------------------------- per-learner maths

def head_means(out, cat_type):
    """[H, B, A] means: index 0 = base, 1..L = levels. cat_type selects the base support (HL centres or atoms)."""
    base = out["base"]
    if base.shape[-1] == 1:
        m0 = base[..., 0]
    elif base.shape[-1] == LS.NATOMS:
        sup = jnp.where(cat_type == CAT_HL, LS.HL_CENTRES, LS.ATOMS)
        m0 = jax.nn.softmax(base) @ sup
    else:
        m0 = base.mean(-1)
    ms = [m0]
    lev = out["lev"]
    if lev is not None:
        lm = (jax.nn.softmax(lev) @ LS.ATOMS) if lev.shape[-1] == LS.NATOMS else lev.mean(-1)   # [B, L, A]
        ms += [lm[:, k] for k in range(lev.shape[1])]
    return jnp.stack(ms)


def td_loss(net, params, tparams, batch, h, cfg):
    """Sum of all head losses for one learner, mean over the batch. h: head index that picks a' (0 = base)."""
    s, a, r, d, s2 = batch["s"], batch["a"], batch["r"], batch["d"], batch["s2"]
    B = s.shape[0]
    bi = jnp.arange(B)
    tout = net.apply(tparams, s2)
    tout = jax.tree_util.tree_map(jax.lax.stop_gradient, tout)
    mt = head_means(tout, cfg["cat_type"])                          # [H, B, A]
    a2 = jnp.argmax(mt[h], axis=-1)                                 # bootstrap action from the acting head
    disc = GAMMA * (1.0 - d)
    y = r + disc * mt[0][bi, a2]                                    # base target (scalar)

    out = net.apply(params, s, cfg["level_sg"])
    base = out["base"][bi, a]                                       # [B, W0]
    W0 = base.shape[-1]
    if W0 == 1:
        lb = 0.5 * (base[:, 0] - y) ** 2
    elif W0 == LS.NATOMS:
        pn = jax.nn.softmax(tout["base"][bi, a2])                   # [B, K]
        t_two = jax.vmap(LS.twohot)(y)
        t_hl = jax.vmap(LS.hl_gauss)(y)
        t_c51 = jax.vmap(LS.c51_target)(r, disc, pn)
        ct = cfg["cat_type"]
        tgt = jnp.where(ct == CAT_TWOHOT, t_two, jnp.where(ct == CAT_HL, t_hl, t_c51))
        lb = jax.vmap(LS.cross_entropy)(tgt, base)
    else:
        T = r[:, None] + disc[:, None] * tout["base"][bi, a2]       # [B, M]
        lb = jax.vmap(LS.quantile_huber)(base, T)
    loss = lb
    lev = out["lev"]
    if lev is not None:
        L = lev.shape[1]
        lev_a = lev[bi, :, a]                                       # [B, L, W]
        tlev = tout["lev"][bi, :, a2]                               # [B, L, W]
        dup = cfg["dup"]
        if lev.shape[-1] == LS.NATOMS:
            t1 = jax.vmap(LS.twohot)(y)                             # level 1: sharp encoding of the base target
            ts = [t1]
            for k in range(1, L):
                tk = jax.vmap(LS.c51_target)(r, disc, jax.nn.softmax(tlev[:, k - 1]))
                ts.append(jnp.where(dup > 0.5, t1, tk))
            for k in range(L):
                loss = loss + jax.vmap(LS.cross_entropy)(ts[k], lev_a[:, k])
        else:
            loss = loss + jax.vmap(LS.quantile_huber)(lev_a[:, 0], y[:, None])          # level 1: the sample y
            for k in range(1, L):
                Tk = r[:, None] + disc[:, None] * tlev[:, k - 1]
                lk = jax.vmap(LS.quantile_huber)(lev_a[:, k], Tk)
                l1 = jax.vmap(LS.quantile_huber)(lev_a[:, k], y[:, None])
                loss = loss + jnp.where(dup > 0.5, l1, lk)
    qsa = head_means(out, cfg["cat_type"])[0][bi, a]
    return loss.mean(), dict(loss=loss.mean(), q=qsa.mean(), base_loss=lb.mean())


def adam_step(params, grads, opt, lr, eps, b1=0.9, b2=0.999):
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, opt["v"], grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, dict(t=t, m=m, v=v)


# ----------------------------------------------------------------------------- packed families

@dataclass
class Family:
    key: tuple
    idx: list                      # global learner indices
    arms: list
    net: QNet = None
    params: dict = None
    tparams: dict = None
    opt: dict = None
    cfg: dict = field(default_factory=dict)


class Packed:
    """All learners of one job. learners: list of (arm_name, seed)."""

    def __init__(self, learners, n_actions, obs_shape=(84, 84, 4)):
        self.learners = learners
        self.n = len(learners)
        self.A = n_actions
        fams = {}
        for i, (an, sd) in enumerate(learners):
            arm = ARMS[an]
            fams.setdefault(arm.family, Family(arm.family, [], []))
            fams[arm.family].idx.append(i)
            fams[arm.family].arms.append(arm)
        self.fams = list(fams.values())
        dummy = jnp.zeros((1,) + obs_shape, jnp.uint8)
        for f in self.fams:
            f.net = QNet(n_actions, f.key[0], f.key[1], N_LEVELS)
            keys = jnp.stack([jax.random.PRNGKey(learners[i][1]) for i in f.idx])   # same seed -> same trunk init
            f.params = jax.vmap(lambda k: f.net.init(k, dummy))(keys)
            f.tparams = f.params
            zeros = jax.tree_util.tree_map(jnp.zeros_like, f.params)
            f.opt = dict(t=jnp.zeros(len(f.idx), jnp.int32), m=zeros, v=zeros)
            f.cfg = {k: jnp.array([getattr(a, k) for a in f.arms], jnp.float32 if k in ("lr", "eps") else jnp.int32)
                     for k in ("cat_type", "lr", "eps", "act_rand", "level_sg", "dup")}
            f.cfg["level_sg"] = f.cfg["level_sg"].astype(jnp.float32)
            f.cfg["dup"] = f.cfg["dup"].astype(jnp.float32)
            f.H = 1 + (N_LEVELS if f.key[1] != "none" else 0)
        self._update = jax.jit(self._update_impl)
        self._act = jax.jit(self._act_impl)
        self._feat = jax.jit(self._feat_impl)

    # -- state as a pytree so jit can donate / carry it
    def state(self):
        return [dict(params=f.params, tparams=f.tparams, opt=f.opt) for f in self.fams]

    def set_state(self, st):
        for f, s in zip(self.fams, st):
            f.params, f.tparams, f.opt = s["params"], s["tparams"], s["opt"]

    def _update_impl(self, st, batch, key):
        """batch: dict of arrays with leading learner axis [n, B, ...] in global order."""
        new, metrics = [], [None] * len(self.fams)
        for fi, (f, s) in enumerate(zip(self.fams, st)):
            ix = np.array(f.idx)
            b = {k: v[ix] for k, v in batch.items()}
            ks = jax.random.split(jax.random.fold_in(key, fi), len(f.idx))
            H = f.H

            def one(p, tp, o, bb, k, cfg):
                h = jnp.where(cfg["act_rand"] == 1, jax.random.randint(k, (), 0, H), 0)
                (l, m), g = jax.value_and_grad(td_loss, argnums=1, has_aux=True)(f.net, p, tp, bb, h, cfg)
                p2, o2 = adam_step(p, g, o, cfg["lr"], cfg["eps"])
                m["h"] = h
                return p2, o2, m

            p2, o2, m = jax.vmap(one)(s["params"], s["tparams"], s["opt"], b, ks, f.cfg)
            new.append(dict(params=p2, tparams=s["tparams"], opt=o2))
            metrics[fi] = m
        return new, metrics

    def update(self, batch, key):
        st, m = self._update(self.state(), batch, key)
        self.set_state(st)
        return m

    def sync_targets(self):
        for f in self.fams:
            f.tparams = f.params

    def _act_impl(self, st, obs, heads):
        """obs [n, 84, 84, 4]; heads [n] int (acting head per learner). Returns greedy actions [n] and means."""
        acts = jnp.zeros((self.n,), jnp.int32)
        for f, s in zip(self.fams, st):
            ix = np.array(f.idx)

            def one(p, o, h, ct):
                out = f.net.apply(p, o[None])
                m = head_means(out, ct)[:, 0]                       # [H, A]
                return jnp.argmax(m[jnp.minimum(h, f.H - 1)])

            a = jax.vmap(one)(s["params"], obs[ix], heads[ix], f.cfg["cat_type"])
            acts = acts.at[ix].set(a.astype(jnp.int32))
        return acts

    def act(self, obs, heads):
        return self._act(self.state(), obs, heads)

    def _feat_impl(self, st, obs):
        """obs [n, B, 84,84,4] -> phi [n, B, 512], all head means [n, H_max, B, A] (H padded to 5 with nan)."""
        phis = [None] * self.n
        means = [None] * self.n
        for f, s in zip(self.fams, st):
            ix = np.array(f.idx)

            def one(p, o, ct):
                out = f.net.apply(p, o)
                m = head_means(out, ct)
                m = jnp.concatenate([m, jnp.full((1 + N_LEVELS - m.shape[0],) + m.shape[1:], jnp.nan)], 0)
                return out["phi"], m

            ph, m = jax.vmap(one)(s["params"], obs[ix], f.cfg["cat_type"])
            for j, i in enumerate(f.idx):
                phis[i], means[i] = ph[j], m[j]
        return jnp.stack(phis), jnp.stack(means)

    def features(self, obs):
        return self._feat(self.state(), obs)

    def n_heads(self):
        out = np.zeros(self.n, np.int32)
        for f in self.fams:
            out[f.idx] = f.H
        return out
