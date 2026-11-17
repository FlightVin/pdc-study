"""Packed value learners: every (arm, seed) learner of one game is updated in one compiled call.

Arms share two head-superset families (pdc/nets.py) and are vmapped; per-learner settings (base head type, levels
on/off, lr, Adam eps, acting head, controls) are arrays. Spec: slurm-agentic-engineering/context/pdc-spec.md §2-§4.
"""
from dataclasses import dataclass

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

B_MSE, B_TWOHOT, B_HL, B_C51, B_QR = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class Arm:
    name: str
    family: str          # C | Q
    base: int            # B_* above
    has_lev: int
    lr: float
    eps: float
    act_rand: int = 0    # 0: base head acts; 1: random head among base + 4 levels
    level_sg: int = 0    # control: stop-gradient between level heads and trunk
    dup: int = 0         # control: every level gets the level-1 target (l1x4)


def _pdc(base, lev, act, suffix="", **kw):
    b, (lr, eps) = (B_MSE, TB1) if base == "mse" else (B_HL, TB2)
    return Arm(f"pdc-{base}-{lev}-{act}{suffix}", "C" if lev == "c51" else "Q", b, 1, lr, eps,
               int(act == "rand"), **kw)


ARMS = {a.name: a for a in [
    Arm("mse", "C", B_MSE, 0, *TB1),
    Arm("twohot", "C", B_TWOHOT, 0, *TB2),
    Arm("hlgauss", "C", B_HL, 0, *TB2),
    Arm("c51", "C", B_C51, 0, *TB2),
    Arm("qr", "Q", B_QR, 0, *QR1),
] + [_pdc(b, l, a) for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")] + [
    _pdc("mse", "c51", "base", "-sg", level_sg=1),
    _pdc("mse", "c51", "base", "-l1x4", dup=1),
]}
REQUIRED_ARMS = ["mse", "twohot", "hlgauss", "c51", "qr"] + [
    f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")]


# ----------------------------------------------------------------------------- per-learner maths

def head_means(out, base):
    """[1 + L, B, A] means: index 0 = base head (chosen by `base`), 1..L = levels."""
    sm = jax.nn.softmax(out["cat0"])
    m_atoms, m_hl = sm @ LS.ATOMS, sm @ LS.HL_CENTRES
    m_qr = out["qr0"].mean(-1) if "qr0" in out else out["q0"]
    m0 = jnp.where(base == B_MSE, out["q0"],
                   jnp.where(base == B_HL, m_hl, jnp.where(base == B_QR, m_qr, m_atoms)))
    lev = out["lev"]
    lm = (jax.nn.softmax(lev) @ LS.ATOMS) if lev.shape[-1] == LS.NATOMS else lev.mean(-1)    # [B, L, A]
    return jnp.concatenate([m0[None], jnp.moveaxis(lm, 1, 0)], 0)


def td_loss(net, params, tparams, batch, h, cfg):
    """Sum of the arm's head losses for one learner, mean over the batch. h: head that picks a' (0 = base)."""
    s, a, r, d, s2 = batch["s"], batch["a"], batch["r"], batch["d"], batch["s2"]
    B = s.shape[0]
    bi = jnp.arange(B)
    base = cfg["base"]
    tout = jax.tree_util.tree_map(jax.lax.stop_gradient, net.apply(tparams, s2))
    mt = head_means(tout, base)                                     # [H, B, A]
    a2 = jnp.argmax(mt[h], axis=-1)                                 # bootstrap action from the acting head
    disc = GAMMA * (1.0 - d)
    y = r + disc * mt[0][bi, a2]                                    # scalar target of the base head

    out = net.apply(params, s, cfg["level_sg"])
    # base head losses (all computed; the arm's one is selected)
    l_mse = 0.5 * (out["q0"][bi, a] - y) ** 2
    cat = out["cat0"][bi, a]
    t_cat = jnp.where(base == B_TWOHOT, jax.vmap(LS.twohot)(y),
                      jnp.where(base == B_HL, jax.vmap(LS.hl_gauss)(y),
                                jax.vmap(LS.c51_target)(r, disc, jax.nn.softmax(tout["cat0"][bi, a2]))))
    l_cat = jax.vmap(LS.cross_entropy)(t_cat, cat)
    lb = jnp.where(base == B_MSE, l_mse, l_cat)
    if "qr0" in out:
        T = r[:, None] + disc[:, None] * tout["qr0"][bi, a2]        # [B, M]
        l_qr = jax.vmap(LS.quantile_huber)(out["qr0"][bi, a], T)
        lb = jnp.where(base == B_QR, l_qr, lb)
    # level heads
    lev_a = out["lev"][bi, :, a]                                    # [B, L, W]
    tlev = tout["lev"][bi, :, a2]                                   # [B, L, W]
    L = lev_a.shape[1]
    dup = cfg["dup"]
    ll = jnp.zeros_like(lb)
    if lev_a.shape[-1] == LS.NATOMS:
        t1 = jax.vmap(LS.twohot)(y)                                 # level 1: sharp encoding of the base target
        for k in range(L):
            tk = t1 if k == 0 else jnp.where(dup > 0.5, t1,
                                             jax.vmap(LS.c51_target)(r, disc, jax.nn.softmax(tlev[:, k - 1])))
            ll = ll + jax.vmap(LS.cross_entropy)(tk, lev_a[:, k])
    else:
        ll = ll + jax.vmap(LS.quantile_huber)(lev_a[:, 0], y[:, None])          # level 1: the sample y
        for k in range(1, L):
            lk = jax.vmap(LS.quantile_huber)(lev_a[:, k], r[:, None] + disc[:, None] * tlev[:, k - 1])
            l1 = jax.vmap(LS.quantile_huber)(lev_a[:, k], y[:, None])
            ll = ll + jnp.where(dup > 0.5, l1, lk)
    loss = lb + jnp.where(cfg["has_lev"] == 1, ll, 0.0)
    qsa = head_means(out, base)[0][bi, a]
    return loss.mean(), dict(loss=loss.mean(), q=qsa.mean())


def adam_step(params, grads, opt, lr, eps, b1=0.9, b2=0.999):
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, opt["v"], grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, dict(t=t, m=m, v=v)


def build_stacks(frames, off, stack):
    """frames [B, stack+1, 84, 84] (entries idx-stack+1 .. idx+1), off [B] -> s, s2 [B, 84, 84, stack] with
    frames before the episode start zeroed (Dopamine convention)."""
    k = jnp.arange(stack)
    m_s = off[:, None] >= (stack - 1 - k)[None]
    m_s2 = jnp.minimum(off + 1, stack - 1)[:, None] >= (stack - 1 - k)[None]
    s = frames[:, :stack] * m_s[:, :, None, None].astype(jnp.uint8)
    s2 = frames[:, 1:] * m_s2[:, :, None, None].astype(jnp.uint8)
    return jnp.moveaxis(s, 1, -1), jnp.moveaxis(s2, 1, -1)


# ----------------------------------------------------------------------------- packed families

CFG_KEYS = ("base", "has_lev", "lr", "eps", "act_rand", "level_sg", "dup")
FLOAT_KEYS = ("lr", "eps", "level_sg", "dup")


class Packed:
    """All learners of one job. learners: list of (arm_name, seed)."""

    def __init__(self, learners, n_actions, stack=4):
        self.learners, self.n, self.A, self.stack = learners, len(learners), n_actions, stack
        self.fams = []
        for fam in ("C", "Q"):
            idx = [i for i, (an, _) in enumerate(learners) if ARMS[an].family == fam]
            if not idx:
                continue
            arms = [ARMS[learners[i][0]] for i in idx]
            net = QNet(n_actions, fam, N_LEVELS)
            dummy = jnp.zeros((1, 84, 84, stack), jnp.uint8)
            keys = jnp.stack([jax.random.PRNGKey(learners[i][1]) for i in idx])   # same seed -> same init
            params = jax.vmap(lambda k: net.init(k, dummy))(keys)
            zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
            cfg = {k: jnp.array([getattr(a, k) for a in arms], jnp.float32 if k in FLOAT_KEYS else jnp.int32)
                   for k in CFG_KEYS}
            self.fams.append(dict(name=fam, idx=np.array(idx), net=net, cfg=cfg, arms=arms,
                                  H=np.array([1 + N_LEVELS * a.has_lev for a in arms])))
            setattr(self, f"st_{fam}", dict(params=params, tparams=params,
                                            opt=dict(t=jnp.zeros(len(idx), jnp.int32), m=zeros, v=zeros)))
        self._update = jax.jit(self._update_impl, donate_argnums=(0,))
        self._act = jax.jit(self._act_impl)
        self._feat = jax.jit(self._feat_impl)
        self._sync = jax.jit(lambda st: [dict(params=s["params"], tparams=s["params"], opt=s["opt"]) for s in st],
                             donate_argnums=(0,))

    def state(self):
        return [getattr(self, f"st_{f['name']}") for f in self.fams]

    def set_state(self, st):
        for f, s in zip(self.fams, st):
            setattr(self, f"st_{f['name']}", s)

    def n_heads(self):
        out = np.zeros(self.n, np.int32)
        for f in self.fams:
            out[f["idx"]] = f["H"]
        return out

    def _update_impl(self, st, batch, key):
        """batch (global learner order): frames [n,B,stack+1,84,84] u8, off [n,B], a [n,B], r [n,B], d [n,B]."""
        new, metrics = [], []
        for fi, (f, s) in enumerate(zip(self.fams, st)):
            ix = f["idx"]
            fr, off = batch["frames"][ix], batch["off"][ix]
            sb, s2b = jax.vmap(lambda x, o: build_stacks(x, o, self.stack))(fr, off)
            b = dict(s=sb, s2=s2b, a=batch["a"][ix], r=batch["r"][ix], d=batch["d"][ix])
            ks = jax.random.split(jax.random.fold_in(key, fi), len(ix))
            H = jnp.asarray(f["H"])
            net = f["net"]

            def one(p, tp, o, bb, k, cfg, hmax):
                h = jnp.where(cfg["act_rand"] == 1, jax.random.randint(k, (), 0, hmax), 0)
                (_, m), g = jax.value_and_grad(td_loss, argnums=1, has_aux=True)(net, p, tp, bb, h, cfg)
                p2, o2 = adam_step(p, g, o, cfg["lr"], cfg["eps"])
                m["h"] = h
                return p2, o2, m

            p2, o2, m = jax.vmap(one)(s["params"], s["tparams"], s["opt"], b, ks, f["cfg"], H)
            new.append(dict(params=p2, tparams=s["tparams"], opt=o2))
            metrics.append(m)
        return new, metrics

    def update(self, batch, key):
        st, m = self._update(self.state(), batch, key)
        self.set_state(st)
        return m

    def sync_targets(self):
        self.set_state(self._sync(self.state()))

    def _act_impl(self, st, obs, heads):
        """obs [n, 84, 84, stack]; heads [n] (acting head per learner) -> greedy actions [n]."""
        acts = jnp.zeros((self.n,), jnp.int32)
        for f, s in zip(self.fams, st):
            ix = f["idx"]
            net = f["net"]

            def one(p, o, h, base):
                m = head_means(net.apply(p, o[None]), base)[:, 0]   # [H, A]
                return jnp.argmax(m[h])

            acts = acts.at[ix].set(jax.vmap(one)(s["params"], obs[ix], heads[ix], f["cfg"]["base"]).astype(jnp.int32))
        return acts

    def act(self, obs, heads):
        return self._act(self.state(), obs, heads)

    def _feat_impl(self, st, obs):
        """obs [n, B, 84,84,stack] -> phi [n, B, 512], head means [n, 1+L, B, A] (levels NaN where absent)."""
        phis = jnp.zeros(obs.shape[:2] + (512,))
        means = jnp.zeros((self.n, 1 + N_LEVELS, obs.shape[1], self.A))
        for f, s in zip(self.fams, st):
            ix = f["idx"]
            net = f["net"]

            def one(p, o, base, hl):
                out = net.apply(p, o)
                m = head_means(out, base)
                m = jnp.where((jnp.arange(1 + N_LEVELS) < 1 + N_LEVELS * hl)[:, None, None], m, jnp.nan)
                return out["phi"], m

            ph, m = jax.vmap(one)(s["params"], obs[ix], f["cfg"]["base"], f["cfg"]["has_lev"])
            phis, means = phis.at[ix].set(ph), means.at[ix].set(m)
        return phis, means

    def features(self, obs):
        return self._feat(self.state(), obs)
