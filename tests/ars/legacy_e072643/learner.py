"""Jitted learner: action values, one Adam update, and training-minibatch diagnostics (project.md §6, §9, §11).

Reference path. Behavior per source_audit.md §5–§6: the target network both selects (argmax of expected values)
and evaluates the next action; terminal mask m = 1 - terminal; stop-gradient on targets; batch-mean softmax
cross-entropy on the taken action's logits; Adam (lr 2.5e-4, eps 3.125e-4), no clipping, FP32.
"""
import functools

import jax
import jax.numpy as jnp
import optax

from . import targets as T
from .network import ClassificationNetwork

jax.config.update("jax_default_matmul_precision", "highest")

PARAM_LAYERS = ("conv1", "conv2", "conv3", "fc", "out")


class Learner:
    def __init__(self, cfg, num_actions):
        self.cfg = cfg
        self.net = ClassificationNetwork(num_actions=num_actions, num_atoms=cfg.num_atoms)
        self.tx = optax.adam(cfg.learning_rate, b1=cfg.adam_b1, b2=cfg.adam_b2, eps=cfg.adam_eps)
        if cfg.method == "c51":
            self.values = T.c51_support(cfg.num_atoms, cfg.v_min, cfg.v_max)
        else:
            self.values = T.hl_centers(cfg.num_atoms, cfg.v_min, cfg.v_max)
        self.support = T.c51_support(cfg.num_atoms, cfg.v_min, cfg.v_max)
        self.q_values = jax.jit(self._q_values)
        self.train_step = jax.jit(self._train_step, static_argnames=("diag", "heavy"))

    def init(self, key, obs_shape=(84, 84, 4)):
        params = self.net.init(key, jnp.zeros((1,) + obs_shape, jnp.uint8))["params"]
        return {"online": params, "target": params, "opt": self.tx.init(params)}

    def _q_values(self, params, states):
        probs = jax.nn.softmax(self.net.apply({"params": params}, states), axis=-1)
        return jnp.sum(probs * self.values, axis=-1)

    # ---------------------------------------------------------------- targets
    def _targets(self, target_params, next_states, r_scaled, terminal):
        cfg = self.cfg
        logits_t = self.net.apply({"params": target_params}, next_states)        # [B, A, N]
        probs_t = jax.nn.softmax(logits_t, axis=-1)
        q_t = jnp.sum(probs_t * self.values, axis=-1)                              # [B, A]
        a_star = jnp.argmax(q_t, axis=-1)
        m = 1.0 - terminal.astype(jnp.float32)
        aux = {"q_next_max": jnp.max(q_t, axis=-1)}
        if cfg.method == "c51":
            p_next = jnp.take_along_axis(probs_t, a_star[:, None, None], axis=1)[:, 0]   # [B, N]
            shifted = r_scaled[:, None] + cfg.gamma * m[:, None] * self.support[None, :]
            labels = T.c51_project(shifted, p_next, self.support)
            aux.update(shifted=shifted, p_next=p_next,
                       scalar_target=jnp.sum(shifted * p_next, axis=-1))
        else:
            y = r_scaled + cfg.gamma * m * jnp.max(q_t, axis=-1)
            labels = T.hl_gauss_probs(y, cfg.hl_sigma, cfg.num_atoms, cfg.v_min, cfg.v_max)
            aux.update(scalar_target=y)
        return jax.lax.stop_gradient(labels), jax.tree_util.tree_map(jax.lax.stop_gradient, aux)

    # ---------------------------------------------------------------- update
    def _train_step(self, state, batch, alpha, diag=False, heavy=False):
        s, a, r_raw, s2, term = batch
        r_scaled = alpha * r_raw                                    # one scale snapshot per minibatch
        labels, aux = self._targets(state["target"], s2, r_scaled, term)

        def loss_fn(p):
            logits = self.net.apply({"params": p}, s)
            chosen = jnp.take_along_axis(logits, a[:, None, None], axis=1)[:, 0]   # [B, N]
            ce = -jnp.sum(labels * jax.nn.log_softmax(chosen, axis=-1), axis=-1)
            return jnp.mean(ce), (logits, chosen)

        (loss, (logits, chosen)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state["online"])
        updates, opt = self.tx.update(grads, state["opt"], state["online"])
        new_online = optax.apply_updates(state["online"], updates)
        new_state = {"online": new_online, "target": state["target"], "opt": opt}
        metrics = {"loss": loss}
        if diag:
            metrics.update(self._diag(state["online"], grads, updates, logits, chosen, labels, aux,
                                      r_raw, r_scaled, alpha, heavy))
        return new_state, metrics

    def sync_target(self, state):
        return {"online": state["online"], "target": state["online"], "opt": state["opt"]}

    # ------------------------------------------------------------ diagnostics
    def _diag(self, params, grads, updates, logits, chosen, labels, aux, r_raw, r_scaled, alpha, heavy):
        cfg = self.cfg
        qs = jnp.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        d = {}
        d["r_raw_q"] = jnp.quantile(r_raw, qs)
        d["r_scaled_q"] = jnp.quantile(r_scaled, qs)
        d["alpha"] = alpha
        d["scalar_target_q"] = jnp.quantile(aux["scalar_target"], qs)
        probs = jax.nn.softmax(logits, axis=-1)
        q = jnp.sum(probs * self.values, axis=-1)                      # [B, A]
        d["q_pred_q"] = jnp.quantile(q, qs)
        qsorted = jnp.sort(q, axis=-1)
        d["action_gap_q"] = jnp.quantile(qsorted[:, -1] - qsorted[:, -2], qs)
        pc = jax.nn.softmax(chosen, axis=-1)
        d["pred_entropy_mean"] = jnp.mean(-jnp.sum(pc * jnp.log(jnp.clip(pc, 1e-30)), -1))
        d["target_entropy_mean"] = jnp.mean(-jnp.sum(labels * jnp.log(jnp.clip(labels, 1e-30)), -1))
        d["pred_mass_first_mean"], d["pred_mass_last_mean"] = jnp.mean(pc[:, 0]), jnp.mean(pc[:, -1])
        d["target_mass_first_mean"], d["target_mass_last_mean"] = jnp.mean(labels[:, 0]), jnp.mean(labels[:, -1])
        d["label_mass_sum_maxabs_err"] = jnp.max(jnp.abs(jnp.sum(labels, -1) - 1.0))
        tgt_mean_after = jnp.sum(labels * self.values, -1)
        if cfg.method == "c51":
            sh, pn = aux["shifted"], aux["p_next"]
            d["c51_mass_below"] = jnp.mean(jnp.sum(pn * (sh < cfg.v_min), -1))
            d["c51_mass_above"] = jnp.mean(jnp.sum(pn * (sh > cfg.v_max), -1))
            before = aux["scalar_target"]
            err = tgt_mean_after - before
            d["c51_target_mean_before_q"] = jnp.quantile(before, qs)
            d["c51_target_mean_after_q"] = jnp.quantile(tgt_mean_after, qs)
            d["c51_proj_err_signed_mean"], d["c51_proj_err_abs_mean"] = jnp.mean(err), jnp.mean(jnp.abs(err))
            d["c51_proj_err_q"] = jnp.quantile(err, qs)
        else:
            y = aux["scalar_target"]
            below, above = y < cfg.v_min, y > cfg.v_max
            d["hl_frac_below"], d["hl_frac_above"] = jnp.mean(below), jnp.mean(above)
            # Mean excess over the out-of-interval targets on each side; NaN (logged as null) when there are none.
            d["hl_excess_below_mean"] = jnp.where(below.sum() > 0, jnp.sum(jnp.where(below, cfg.v_min - y, 0.0))
                                                  / jnp.maximum(below.sum(), 1), jnp.nan)
            d["hl_excess_above_mean"] = jnp.where(above.sum() > 0, jnp.sum(jnp.where(above, y - cfg.v_max, 0.0))
                                                  / jnp.maximum(above.sum(), 1), jnp.nan)
            d["hl_count_below"], d["hl_count_above"] = below.sum(), above.sum()
            err = tgt_mean_after - y
            d["hl_enc_err_signed_mean"], d["hl_enc_err_abs_mean"] = jnp.mean(err), jnp.mean(jnp.abs(err))
            d["hl_enc_err_q"] = jnp.quantile(err, qs)
            d["hl_label_nonfinite"] = jnp.sum(~jnp.isfinite(labels))
            d["hl_scalar_clip_count"] = jnp.array(0)      # no clamp exists in this implementation
        # gradients (before Adam), parameters, Adam updates; per layer and global
        def norms(tree):
            out = {}
            for layer in PARAM_LAYERS:
                leaves = jax.tree_util.tree_leaves(tree[layer])
                sq = sum(jnp.sum(jnp.square(x)) for x in leaves)
                n = sum(x.size for x in leaves)
                out[layer] = (jnp.sqrt(sq), jnp.sqrt(sq / n))
            sq = sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(tree))
            n = sum(x.size for x in jax.tree_util.tree_leaves(tree))
            out["all"] = (jnp.sqrt(sq), jnp.sqrt(sq / n))
            return out
        gn, pn_, un = norms(grads), norms(params), norms(updates)
        for k in gn:
            d[f"grad_l2/{k}"], d[f"grad_rms/{k}"] = gn[k]
            d[f"param_l2/{k}"] = pn_[k][0]
            d[f"update_l2/{k}"] = un[k][0]
            # Convention: ratio is NaN (missing) when the parameter norm is exactly 0.
            d[f"update_ratio/{k}"] = jnp.where(pn_[k][0] > 0, un[k][0] / jnp.where(pn_[k][0] > 0, pn_[k][0], 1.0),
                                               jnp.nan)
        d["nonfinite/grads"] = sum(jnp.sum(~jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(grads))
        d["nonfinite/params"] = sum(jnp.sum(~jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(params))
        d["nonfinite/loss_inputs"] = jnp.sum(~jnp.isfinite(logits)) + jnp.sum(~jnp.isfinite(labels))
        if heavy:
            hq = jnp.array([0.5, 0.9, 0.99, 0.999])
            for layer in PARAM_LAYERS + ("all",):
                g = jnp.concatenate([jnp.abs(x).ravel() for x in jax.tree_util.tree_leaves(
                    grads if layer == "all" else grads[layer])])
                u = jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(
                    updates if layer == "all" else updates[layer])])
                d[f"heavy/grad_abs_q/{layer}"] = jnp.quantile(g, hq)
                d[f"heavy/grad_abs_max/{layer}"] = jnp.max(g)
                d[f"heavy/grad_zero_frac/{layer}"] = jnp.mean(g == 0)
                d[f"heavy/grad_nonfinite_frac/{layer}"] = jnp.mean(~jnp.isfinite(g))
                d[f"heavy/update_std/{layer}"] = jnp.std(u)
            d["heavy/logit_std_mean"] = jnp.mean(jnp.std(logits, axis=-1))
            d["heavy/logit_range_mean"] = jnp.mean(jnp.max(logits, -1) - jnp.min(logits, -1))
        return d
