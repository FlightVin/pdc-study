"""Jitted learner: action values, one Adam update, and training-minibatch diagnostics (project.md §6, §9, §11).

Reference path. Behavior per source_audit.md §5–§6: the target network both selects (argmax of expected values)
and evaluates the next action; terminal mask m = 1 - terminal; stop-gradient on targets; batch-mean softmax
cross-entropy on the taken action's logits; Adam (lr 2.5e-4, eps 3.125e-4), no clipping, FP32.

PDC (extension §4): logits [B, A, H, N] with head 0 = HL-Gauss base (decoded with HL-Gauss bin centers) and heads 1..L
= C51 levels (decoded with C51 atoms). Mean acting uses the online base mean only (_q_values). Training behavior
(upper-tail amendment) goes through behavior_scores / behavior_actions: "mean" = _q_values exactly; "upper_tail" =
C51 U_rho(Z) or PDC Q0 + beta*(U_rho(Z_k) - mu(Z_k)). Targets and evaluation never use behavior scores.
The target base selects one bootstrap action a* = argmax_a Q0_target(s', a) shared by all heads.
Targets: y = r + gamma*m*Q0_target(s', a*);
t0 = H(y); t1 = Pi_C(delta_y); t_k = Pi_C(sum_j p_{k-1,target}(j|s', a*) delta_{r + gamma*m*z_j}) for k >= 2 (one
fused projection over [B*(L-1), N]). Loss = L_base + pdc_aux_weight * sum_k L_k (per-head batch-mean CE on the taken
action); one Adam step.
"""
import functools

import jax
import jax.numpy as jnp
import optax

from . import targets as T
from .network import LN_NAMES, ClassificationNetwork, PDCNetwork, pdc_head_names

jax.config.update("jax_default_matmul_precision", "highest")

PARAM_LAYERS = ("conv1", "conv2", "conv3", "fc", "out")
TRUNK_LAYERS = ("conv1", "conv2", "conv3", "fc")
LN_LAYERS = tuple(LN_NAMES.values())          # ("ln1", "ln2", "ln3", "ln_fc"), arch "layernorm" only
LN_VAR_NEAR_ZERO = 1e-6                       # threshold for the near-zero input-variance frequency
UT_MASS_TOL = 1e-5                            # tolerance on |sum w - rho| and |sum p - 1| (review P2.3; audit UT-M1)


def is_head(name):
    return name == "out" or name.startswith("level")


def ln_activation_stats(ln_feats):
    """LayerNorm activation statistics (amendment §11) from feats["ln"] = {layer: (pre-LN, post-LN pre-ReLU)}.
    Statistics are over all normalized vectors (one per observation and spatial location). Returns jnp scalars."""
    qs = jnp.array([0.05, 0.5, 0.95])
    d = {}
    for layer, (pre, post) in ln_feats.items():
        k = f"ln/{LN_NAMES[layer]}"
        c = pre.shape[-1]
        x, z = pre.reshape(-1, c), post.reshape(-1, c)
        var = jnp.var(x, axis=-1)                                          # population variance per vector
        norm = jnp.sqrt(jnp.sum(jnp.square(x), axis=-1))
        d[f"{k}/pre_mean"], d[f"{k}/pre_std"] = jnp.mean(x), jnp.std(x)
        d[f"{k}/pre_vec_std_q"] = jnp.quantile(jnp.sqrt(var), qs)         # per-vector scale spread
        d[f"{k}/pre_vec_norm_q"] = jnp.quantile(norm, qs)                  # magnitude spread across vectors
        d[f"{k}/near_zero_var_frac"] = jnp.mean(var < LN_VAR_NEAR_ZERO)
        d[f"{k}/post_mean"], d[f"{k}/post_std"] = jnp.mean(z), jnp.std(z)
        d[f"{k}/post_neg_frac"] = jnp.mean(z < 0)
        d[f"{k}/relu_zero_frac"] = jnp.mean(z <= 0)                        # post-ReLU zero fraction
        d[f"{k}/nonfinite_pre"] = jnp.sum(~jnp.isfinite(x))
        d[f"{k}/nonfinite_post"] = jnp.sum(~jnp.isfinite(z))
    return d


class Learner:
    def __init__(self, cfg, num_actions):
        self.cfg = cfg
        if cfg.arch not in ("plain", "layernorm"):
            raise ValueError(f"unknown arch {cfg.arch!r}")
        ln = LN_LAYERS if cfg.arch == "layernorm" else ()
        self.trunk_layers = TRUNK_LAYERS + ln                                # shared parameters (all heads)
        if cfg.method in ("c51", "hlgauss"):
            self.net = ClassificationNetwork(num_actions=num_actions, num_atoms=cfg.num_atoms, arch=cfg.arch)
            self.layers = PARAM_LAYERS + ln                                  # plain: exactly PARAM_LAYERS
        elif cfg.method == "pdc":
            self.net = PDCNetwork(num_actions=num_actions, num_atoms=cfg.num_atoms, num_levels=cfg.pdc_levels,
                                  arch=cfg.arch)
            self.layers = self.trunk_layers + pdc_head_names(cfg.pdc_levels)  # "out" = base head, then level1..L
        else:
            raise ValueError(f"unknown method {cfg.method!r}")
        self.tx = optax.adam(cfg.learning_rate, b1=cfg.adam_b1, b2=cfg.adam_b2, eps=cfg.adam_eps)
        if cfg.method == "c51":
            self.values = T.c51_support(cfg.num_atoms, cfg.v_min, cfg.v_max)
        elif cfg.method in ("hlgauss", "pdc"):         # PDC: decoding vector of the base head (head 0) only
            self.values = T.hl_centers(cfg.num_atoms, cfg.v_min, cfg.v_max)
        self.support = T.c51_support(cfg.num_atoms, cfg.v_min, cfg.v_max)
        # upper_tail_mean needs ascending atoms; descending atoms would silently give the lower tail (audit UT-M2).
        assert bool(jnp.all(jnp.diff(self.support) > 0)), "C51 support must be strictly increasing"
        if cfg.method == "pdc":
            # Per-head decoding vectors [H, N]: row 0 = HL-Gauss bin centers (base), rows 1..L = C51 atoms (levels).
            self.head_values = jnp.stack([self.values] + [self.support] * cfg.pdc_levels)
        self.q_values = jax.jit(self._q_values)
        # Training behavior scores (upper-tail amendment §8): separate from q_values, which stays the mean API used
        # by bootstrap selection (inside _targets, target network) and by main evaluation.
        self.behavior_scores = jax.jit(self._behavior_scores)
        self.behavior_and_mean = jax.jit(self._behavior_and_mean)
        self.behavior_actions = jax.jit(self._behavior_actions)
        self.q_values_head = jax.jit(self._q_values_head, static_argnames=("head",))
        self.train_step = jax.jit(self._train_step, static_argnames=("diag", "heavy"))

    def init(self, key, obs_shape=(84, 84, 4)):
        params = self.net.init(key, jnp.zeros((1,) + obs_shape, jnp.uint8))["params"]
        return {"online": params, "target": params, "opt": self.tx.init(params)}

    @staticmethod
    def param_counts(params):
        """Total, shared-trunk (conv1..fc, plus ln1..ln_fc for "layernorm") and per-head parameter counts."""
        size = lambda t: int(sum(x.size for x in jax.tree_util.tree_leaves(t)))
        trunk = sum(size(v) for k, v in params.items() if not is_head(k))
        heads = {k: size(v) for k, v in params.items() if is_head(k)}
        return {"total": size(params), "trunk": trunk, "heads": heads}

    def _q_values(self, params, states):
        """Action values used for acting and bootstrap selection: the base head's mean for PDC."""
        logits = self.net.apply({"params": params}, states)
        if self.cfg.method == "pdc":
            logits = logits[:, :, 0]                                    # base head only [B, A, N]
        probs = jax.nn.softmax(logits, axis=-1)
        return jnp.sum(probs * self.values, axis=-1)

    def _q_values_head(self, params, states, head):
        """PDC only: mean of one head (0 = base with HL-Gauss centers, k >= 1 = level k with C51 atoms). [B, A]"""
        if self.cfg.method != "pdc":
            raise ValueError("q_values_head is defined for PDC only")
        assert 0 <= head <= self.cfg.pdc_levels, head
        probs = jax.nn.softmax(self.net.apply({"params": params}, states)[:, :, head], axis=-1)
        return jnp.sum(probs * self.head_values[head], axis=-1)

    # ------------------------------------------------------- behavior scores (upper-tail amendment §5, §6, §8)
    def ut_parts(self, logits, beta, rho, level):
        """Upper-tail behavior quantities from ONLINE logits (c51 [B, A, N]; pdc [B, A, H, N]). Returns a dict with
        score S, the mean action value q (C51: mu; PDC: base mean Q0 on HL-Gauss centers), U, mu (of the distribution
        whose tail is used), wsum = sum_j w_j and probs of that distribution.
        C51: S = U at beta = 1 (amendment §6: S_C51 = U_rho(Z)); otherwise S = mu + beta*(U - mu) (TEST-ONLY beta).
        PDC: S = Q0 + beta*(U_rho(Z_k) - mu(Z_k)), Z_k = head index `level` decoded on the C51 atoms.
        No clipping or projection of S. Raises for methods without an upper-tail rule."""
        cfg = self.cfg
        if cfg.method == "c51":
            probs = jax.nn.softmax(logits, axis=-1)                                  # [B, A, N]
            u, mu, wsum = T.upper_tail_mean(probs, self.support, rho)
            q = mu
            score = u if float(beta) == 1.0 else mu + beta * (u - mu)
        elif cfg.method == "pdc":
            if not 1 <= int(level) <= cfg.pdc_levels:
                raise ValueError(f"PDC behavior level {level} outside 1..{cfg.pdc_levels}")
            q = jnp.sum(jax.nn.softmax(logits[:, :, 0], axis=-1) * self.values, axis=-1)   # Q0 [B, A]
            probs = jax.nn.softmax(logits[:, :, int(level)], axis=-1)                     # Z_k [B, A, N]
            u, mu, wsum = T.upper_tail_mean(probs, self.support, rho)
            score = q + beta * (u - mu)
        else:
            raise ValueError(f"no upper-tail behavior rule for method {cfg.method!r}")
        return {"score": score, "q": q, "U": u, "mu": mu, "wsum": wsum, "probs": probs}

    def _behavior_scores(self, params, states):
        """Training behavior scores [B, A] from the ONLINE parameters. behavior "mean" returns exactly _q_values (the
        same computation), so control actions are unchanged. Never used for targets or evaluation."""
        cfg = self.cfg
        if cfg.behavior == "mean":
            return self._q_values(params, states)
        if cfg.behavior != "upper_tail":
            raise ValueError(f"unknown behavior {cfg.behavior!r}")
        logits = self.net.apply({"params": params}, states)
        return self.ut_parts(logits, cfg.ut_beta, cfg.ut_rho, cfg.pdc_behavior_level)["score"]

    def _behavior_and_mean(self, params, states):
        """(S, Q_mean) [B, A] from ONE forward pass. behavior "mean": both are exactly _q_values."""
        cfg = self.cfg
        if cfg.behavior == "mean":
            q = self._q_values(params, states)
            return q, q
        if cfg.behavior != "upper_tail":
            raise ValueError(f"unknown behavior {cfg.behavior!r}")
        parts = self.ut_parts(self.net.apply({"params": params}, states), cfg.ut_beta, cfg.ut_rho,
                              cfg.pdc_behavior_level)
        return parts["score"], parts["q"]

    def _behavior_actions(self, params, states):
        """(argmax_a S, argmax_a Q_mean) [B] int32 from ONE forward pass (first-index tie-breaking)."""
        s, q = self._behavior_and_mean(params, states)
        return jnp.argmax(s, axis=-1).astype(jnp.int32), jnp.argmax(q, axis=-1).astype(jnp.int32)

    def ut_summary(self, parts, rho):
        """Upper-tail diagnostics (amendment §11) over (batch, action) from ut_parts. Undefined values are NaN.

        Per state, with a_S = argmax S, a_m = argmax Q_mean, a_2 = second-best mean action, bonus b = S - Q_mean
        (C51 at beta = 1: U - mu; PDC: beta * (U_k - mu_k)):
          sacrifice (= mean-value gap at the choice) = Q_mean(a_m) - Q_mean(a_S)       (0 when the actions agree)
          bonus_advantage = b(a_S) - b(a_m)                                          (0 when the actions agree)
          bonus_over_top2_gap = (b(a_S) - b(a_2)) / (Q_mean(a_m) - Q_mean(a_2)), only for states with a positive
                                top1 - top2 gap (NaN otherwise; quantiles NaN when no such state).
        Mass checks: mass_violation_count = rows (state, action) with |sum w - rho| > UT_MASS_TOL or
        |sum p - 1| > UT_MASS_TOL. w >= 0 and w <= p hold by construction (min/max form on softmax probabilities),
        so ut/w_min can only reveal non-finite values, not a negative weight."""
        cfg = self.cfg
        qs = jnp.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        s, q, u, mu, probs = parts["score"], parts["q"], parts["U"], parts["mu"], parts["probs"]
        prem = u - mu
        spacing = (cfg.v_max - cfg.v_min) / (cfg.num_atoms - 1)                # 0.4 in production
        d = {"ut/q_mean_q": jnp.quantile(q, qs), "ut/mu_q": jnp.quantile(mu, qs), "ut/U_q": jnp.quantile(u, qs),
             "ut/premium_q": jnp.quantile(prem, qs), "ut/score_q": jnp.quantile(s, qs),
             "ut/premium_over_spacing_q": jnp.quantile(prem / spacing, qs), "ut/atom_spacing": jnp.float32(spacing)}
        order = jnp.argsort(q, axis=-1)                                           # ascending mean values
        qsorted = jnp.take_along_axis(q, order, axis=-1)
        top2_gap = qsorted[:, -1] - qsorted[:, -2]
        d["ut/mean_gap_q"] = jnp.quantile(top2_gap, qs)                           # top1 - top2 of Q_mean
        d["ut/premium_range_q"] = jnp.quantile(jnp.max(prem, -1) - jnp.min(prem, -1), qs)
        a_s, a_m = jnp.argmax(s, axis=-1), jnp.argmax(q, axis=-1)
        a_2 = order[:, -2]
        at = lambda x, a: jnp.take_along_axis(x, a[:, None], axis=1)[:, 0]
        changed = a_s != a_m
        n_changed = jnp.sum(changed)
        sac = jnp.max(q, axis=-1) - at(q, a_s)                                    # mean-value sacrifice
        bonus = s - q
        badv = at(bonus, a_s) - at(bonus, a_m)
        d["ut/frac_changed"] = jnp.mean(changed)
        d["ut/n_changed"] = n_changed
        d["ut/sacrifice_mean"] = jnp.mean(sac)
        d["ut/sacrifice_q"] = jnp.quantile(sac, qs)
        d["ut/sacrifice_changed_mean"] = jnp.where(
            n_changed > 0, jnp.sum(jnp.where(changed, sac, 0.0)) / jnp.maximum(n_changed, 1), jnp.nan)
        d["ut/sacrifice_changed_max"] = jnp.where(n_changed > 0, jnp.max(jnp.where(changed, sac, -jnp.inf)), jnp.nan)
        d["ut/bonus_advantage_q"] = jnp.quantile(badv, qs)
        d["ut/bonus_advantage_changed_mean"] = jnp.where(
            n_changed > 0, jnp.sum(jnp.where(changed, badv, 0.0)) / jnp.maximum(n_changed, 1), jnp.nan)
        pos = top2_gap > 0
        ratio = (at(bonus, a_s) - at(bonus, a_2)) / jnp.where(pos, top2_gap, 1.0)
        d["ut/bonus_over_top2_gap_q"] = jnp.nanquantile(jnp.where(pos, ratio, jnp.nan), qs)
        d["ut/n_positive_top2_gap"] = jnp.sum(pos)
        w = T.upper_tail_weights(probs, rho)
        werr = jnp.abs(parts["wsum"] - rho)
        perr = jnp.abs(jnp.sum(probs, -1) - 1.0)
        d["ut/mass_err_max"] = jnp.max(werr)                                      # |sum w - rho|
        d["ut/w_min"] = jnp.min(w)                                                # >= 0 by construction
        d["ut/prob_sum_err_max"] = jnp.max(perr)
        d["ut/mass_violation_count"] = jnp.sum((werr > UT_MASS_TOL) | (perr > UT_MASS_TOL))
        d["ut/mass_first_mean"], d["ut/mass_last_mean"] = jnp.mean(probs[..., 0]), jnp.mean(probs[..., -1])
        d["ut/nonfinite_score"] = jnp.sum(~jnp.isfinite(s))
        if cfg.method == "pdc":
            diff = mu - q                                                         # level-k mean - base mean
            d["ut/level_minus_base_q"] = jnp.quantile(diff, qs)
            d["ut/level_minus_base_mean"] = jnp.mean(diff)
        return d

    def head_means(self, probs):
        """PDC: probs [..., H, N] -> per-head means [..., H], each head decoded with its own value vector."""
        return jnp.sum(probs * self.head_values, axis=-1)

    # ---------------------------------------------------------------- targets
    def _targets(self, target_params, next_states, r_scaled, terminal):
        cfg = self.cfg
        if cfg.method == "pdc":
            probs_t = jax.nn.softmax(self.net.apply({"params": target_params}, next_states), axis=-1)  # [B, A, H, N]
            labels, aux = self._pdc_targets(probs_t, r_scaled, terminal)
            return jax.lax.stop_gradient(labels), jax.tree_util.tree_map(jax.lax.stop_gradient, aux)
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
        elif cfg.method == "hlgauss":
            y = r_scaled + cfg.gamma * m * jnp.max(q_t, axis=-1)
            labels = T.hl_gauss_probs(y, cfg.hl_sigma, cfg.num_atoms, cfg.v_min, cfg.v_max)
            aux.update(scalar_target=y)
        else:
            raise ValueError(f"unknown method {cfg.method!r}")
        return jax.lax.stop_gradient(labels), jax.tree_util.tree_map(jax.lax.stop_gradient, aux)

    def _pdc_targets(self, probs_t, r_scaled, terminal):
        """PDC targets from the TARGET network's probabilities at s' (extension §4.5).

        probs_t [B, A, H, N] (head 0 base, heads 1..L levels); r_scaled [B] (= alpha * r_raw); terminal [B].
        Returns labels [B, H, N] and preprojection diagnostics. The caller applies stop_gradient.
        """
        cfg = self.cfg
        b, n, lv = probs_t.shape[0], cfg.num_atoms, cfg.pdc_levels
        q0_t = jnp.sum(probs_t[:, :, 0] * self.values, axis=-1)                    # [B, A] target base means
        a_star = jnp.argmax(q0_t, axis=-1)                                          # common bootstrap action
        m = 1.0 - terminal.astype(jnp.float32)
        q0_star = jnp.take_along_axis(q0_t, a_star[:, None], axis=1)[:, 0]
        y = r_scaled + cfg.gamma * m * q0_star                                      # shared scalar target
        t0 = T.hl_gauss_probs(y, cfg.hl_sigma, n, cfg.v_min, cfg.v_max)             # base: H(y)
        t1 = T.c51_project(y[:, None], jnp.ones((b, 1), jnp.float32), self.support)  # level 1: Pi_C(delta_y)
        shifted = r_scaled[:, None] + cfg.gamma * m[:, None] * self.support[None, :]   # [B, N] locations, levels >= 2
        # Preprojection summaries per level [B, L]: level 1 is the unit point mass at y.
        below, above, before = (y < cfg.v_min)[:, None].astype(jnp.float32), \
            (y > cfg.v_max)[:, None].astype(jnp.float32), y[:, None]
        if lv > 1:
            p_star = jnp.take_along_axis(probs_t, a_star[:, None, None, None], axis=1)[:, 0]   # [B, H, N] at a*
            p_prev = p_star[:, 1:lv]                                                # target levels 1..L-1
            sh = jnp.broadcast_to(shifted[:, None, :], (b, lv - 1, n))
            tk = T.c51_project(sh.reshape(b * (lv - 1), n), p_prev.reshape(b * (lv - 1), n),
                               self.support).reshape(b, lv - 1, n)                  # one fused projection
            levels = jnp.concatenate([t1[:, None], tk], axis=1)                     # [B, L, N]
            below = jnp.concatenate([below, jnp.sum(p_prev * (sh < cfg.v_min), -1)], axis=1)
            above = jnp.concatenate([above, jnp.sum(p_prev * (sh > cfg.v_max), -1)], axis=1)
            before = jnp.concatenate([before, jnp.sum(p_prev * sh, -1)], axis=1)
        else:
            levels = t1[:, None]
        labels = jnp.concatenate([t0[:, None], levels], axis=1)                     # [B, H, N]
        aux = {"q_next_max": jnp.max(q0_t, axis=-1), "scalar_target": y, "a_star": a_star,
               "pre_mass_below": below, "pre_mass_above": above, "pre_mean": before}
        return labels, aux

    # ---------------------------------------------------------------- update
    def _pdc_head_losses(self, p, s, a, labels):
        """PDC per-head batch-mean CE on the taken action. labels [B, H, N]. Returns ([H], logits, chosen)."""
        logits = self.net.apply({"params": p}, s)                                      # [B, A, H, N]
        chosen = jnp.take_along_axis(logits, a[:, None, None, None], axis=1)[:, 0]     # [B, H, N]
        ce = -jnp.sum(labels * jax.nn.log_softmax(chosen, axis=-1), axis=-1)           # [B, H]
        return jnp.mean(ce, axis=0), logits, chosen

    def _train_step(self, state, batch, alpha, diag=False, heavy=False):
        s, a, r_raw, s2, term = batch
        r_scaled = alpha * r_raw                                    # one scale snapshot per minibatch
        labels, aux = self._targets(state["target"], s2, r_scaled, term)
        pdc = self.cfg.method == "pdc"

        if pdc:
            def loss_fn(p):
                head_losses, logits, chosen = self._pdc_head_losses(p, s, a, labels)
                total = head_losses[0] + self.cfg.pdc_aux_weight * jnp.sum(head_losses[1:])
                return total, (logits, chosen, head_losses)
        else:
            def loss_fn(p):
                logits = self.net.apply({"params": p}, s)
                chosen = jnp.take_along_axis(logits, a[:, None, None], axis=1)[:, 0]   # [B, N]
                ce = -jnp.sum(labels * jax.nn.log_softmax(chosen, axis=-1), axis=-1)
                return jnp.mean(ce), (logits, chosen, None)

        (loss, (logits, chosen, head_losses)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state["online"])
        updates, opt = self.tx.update(grads, state["opt"], state["online"])
        new_online = optax.apply_updates(state["online"], updates)
        new_state = {"online": new_online, "target": state["target"], "opt": opt}
        metrics = {"loss": loss}
        if pdc:
            metrics.update(loss_base=head_losses[0], loss_aux_sum=jnp.sum(head_losses[1:]), loss_total=loss)
        if diag:
            metrics.update(self._diag(state["online"], grads, updates, logits, chosen, labels, aux,
                                      r_raw, r_scaled, alpha, heavy, s))
            if pdc:
                metrics.update(self._pdc_diag(state["online"], chosen, labels, aux, head_losses, s, a, heavy))
            if self.cfg.behavior == "upper_tail":
                # Upper-tail runs only (control key sets stay the legacy ones): behavior quantities on the training
                # batch from the same online forward pass as the loss; read-only, no effect on the update.
                cfg = self.cfg
                metrics.update(self.ut_summary(self.ut_parts(jax.lax.stop_gradient(logits), cfg.ut_beta, cfg.ut_rho,
                                                             cfg.pdc_behavior_level), cfg.ut_rho))
        return new_state, metrics

    def sync_target(self, state):
        return {"online": state["online"], "target": state["online"], "opt": state["opt"]}

    # ------------------------------------------------------------ diagnostics
    def _diag(self, params, grads, updates, logits, chosen, labels, aux, r_raw, r_scaled, alpha, heavy, s=None):
        """Diagnostics shared by all methods. For PDC, the value/target/HL-Gauss keys describe the base head (head 0)
        under the standalone HL-Gauss key names; per-head keys are added by _pdc_diag."""
        cfg = self.cfg
        all_logits, all_labels = logits, labels
        if cfg.method == "pdc":
            logits, chosen, labels = logits[:, :, 0], chosen[:, 0], labels[:, 0]   # base head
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
        d["label_mass_sum_maxabs_err"] = jnp.max(jnp.abs(jnp.sum(all_labels, -1) - 1.0))   # PDC: all heads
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
        elif cfg.method in ("hlgauss", "pdc"):            # PDC: the base head's HL-Gauss target and encoding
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
        else:
            raise ValueError(f"unknown method {cfg.method!r}")
        # gradients (before Adam), parameters, Adam updates; per layer and global
        def norms(tree):
            out = {}
            for layer in self.layers:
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
        d["nonfinite/loss_inputs"] = jnp.sum(~jnp.isfinite(all_logits)) + jnp.sum(~jnp.isfinite(all_labels))
        if heavy:
            hq = jnp.array([0.5, 0.9, 0.99, 0.999])
            for layer in self.layers + ("all",):
                g = jnp.concatenate([jnp.abs(x).ravel() for x in jax.tree_util.tree_leaves(
                    grads if layer == "all" else grads[layer])])
                u = jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(
                    updates if layer == "all" else updates[layer])])
                d[f"heavy/grad_abs_q/{layer}"] = jnp.quantile(g, hq)
                d[f"heavy/grad_abs_max/{layer}"] = jnp.max(g)
                d[f"heavy/grad_zero_frac/{layer}"] = jnp.mean(g == 0)
                d[f"heavy/grad_nonfinite_frac/{layer}"] = jnp.mean(~jnp.isfinite(g))
                d[f"heavy/update_std/{layer}"] = jnp.std(u)
            # For PDC these two legacy keys average all 9 heads (kept unchanged so a key never changes meaning inside a
            # run); the base-head values are under heavy/pdc/base_* (audit A, finding A3; metrics.md).
            d["heavy/logit_std_mean"] = jnp.mean(jnp.std(all_logits, axis=-1))
            d["heavy/logit_range_mean"] = jnp.mean(jnp.max(all_logits, -1) - jnp.min(all_logits, -1))
            if cfg.method == "pdc":
                base_logits = all_logits[:, :, 0]
                d["heavy/pdc/base_logit_std_mean"] = jnp.mean(jnp.std(base_logits, axis=-1))
                d["heavy/pdc/base_logit_range_mean"] = jnp.mean(jnp.max(base_logits, -1) - jnp.min(base_logits, -1))
        if cfg.arch == "layernorm":
            # Affine parameters (amendment §11): distributions and gain/bias gradient and Adam-update norms.
            # Per-module totals are also in grad_l2/<ln>, param_l2/<ln>, update_l2/<ln> above.
            aq = jnp.array([0.0, 0.05, 0.5, 0.95, 1.0])
            for ln in LN_LAYERS:
                for prm in ("gain", "bias"):
                    k = f"ln/{ln}/{prm}"
                    d[f"{k}_q"] = jnp.quantile(params[ln][prm], aq)
                    d[f"{k}_mean"] = jnp.mean(params[ln][prm])
                    d[f"{k}_grad_l2"] = jnp.sqrt(jnp.sum(jnp.square(grads[ln][prm])))
                    d[f"{k}_update_l2"] = jnp.sqrt(jnp.sum(jnp.square(updates[ln][prm])))
                    d[f"{k}_nonfinite"] = jnp.sum(~jnp.isfinite(params[ln][prm])) + jnp.sum(
                        ~jnp.isfinite(grads[ln][prm]))
            if heavy:
                # Activation statistics on the same training batch and parameters (one extra forward pass, heavy
                # cadence only; no RNG; does not affect the update).
                _, feats = self.net.apply({"params": params}, s, return_features=True)
                d.update({f"heavy/{k}": v for k, v in ln_activation_stats(feats["ln"]).items()})
        return d

    def _pdc_diag(self, params, chosen, labels, aux, head_losses, s, a, heavy):
        """PDC per-head diagnostics (extension §7). Keys "pdc/base/..." (head 0) and "pdc/level<k>/..." (head k).
        Output-head gradient/parameter/update norms are the per-layer keys of _diag ("out" = base, "level<k>").
        Heavy: shared-trunk gradients of the base loss, of each level loss and of the summed level loss (unweighted),
        computed by a VJP on the same batch, labels and parameters as the update; no update, no RNG. Group "trunk" =
        all shared parameters (conv1..fc, plus ln1..ln_fc for arch "layernorm"); for "layernorm" also "trunk_wb"
        (conv/dense only) and "trunk_ln" (LayerNorm gain/bias only).
        A cosine or ratio whose denominator norm is exactly 0 is NaN (undefined)."""
        cfg = self.cfg
        lv = cfg.pdc_levels
        d = {}           # loss_base, loss_aux_sum, loss_total (= loss) are in the step metrics (_train_step)
        ent = lambda p: -jnp.sum(p * jnp.log(jnp.clip(p, 1e-30)), -1)
        pc = jax.nn.softmax(chosen, axis=-1)                                  # [B, H, N]
        mean = self.head_means(pc)                                            # [B, H] chosen-action means
        spread = jnp.sqrt(jnp.sum(pc * jnp.square(self.head_values - mean[..., None]), -1))   # [B, H]
        tmean = self.head_means(labels)                                       # [B, H] target means
        pent, tent = ent(pc), ent(labels)
        for h in range(lv + 1):
            k = "pdc/base" if h == 0 else f"pdc/level{h}"
            d[f"{k}/loss"] = head_losses[h]
            d[f"{k}/expected_value"] = jnp.mean(mean[:, h])
            d[f"{k}/target_mean"] = jnp.mean(tmean[:, h])
            d[f"{k}/entropy"] = jnp.mean(pent[:, h])
            d[f"{k}/target_entropy"] = jnp.mean(tent[:, h])
            d[f"{k}/spread"] = jnp.mean(spread[:, h])
            d[f"{k}/pred_mass_first"], d[f"{k}/pred_mass_last"] = jnp.mean(pc[:, h, 0]), jnp.mean(pc[:, h, -1])
            d[f"{k}/target_mass_first"] = jnp.mean(labels[:, h, 0])
            d[f"{k}/target_mass_last"] = jnp.mean(labels[:, h, -1])
            if h >= 1:
                diff = mean[:, h] - mean[:, 0]                                # same (s, a) inputs
                d[f"{k}/minus_base_mean"], d[f"{k}/minus_base_abs_mean"] = jnp.mean(diff), jnp.mean(jnp.abs(diff))
                d[f"{k}/pre_mass_below"] = jnp.mean(aux["pre_mass_below"][:, h - 1])
                d[f"{k}/pre_mass_above"] = jnp.mean(aux["pre_mass_above"][:, h - 1])
                chg = tmean[:, h] - aux["pre_mean"][:, h - 1]                 # projected minus preprojection mean
                d[f"{k}/proj_change_signed_mean"], d[f"{k}/proj_change_abs_mean"] = jnp.mean(chg), jnp.mean(
                    jnp.abs(chg))
        d["pdc/label_nonfinite"] = jnp.sum(~jnp.isfinite(labels))
        if heavy:
            trunk = {k: params[k] for k in self.trunk_layers}             # incl. LayerNorm affine parameters
            heads = {k: v for k, v in params.items() if k not in self.trunk_layers}
            f = lambda tr: self._pdc_head_losses({**heads, **tr}, s, a, labels)[0]          # [H]
            _, vjp = jax.vjp(f, trunk)
            hh = lv + 1
            cot = jnp.concatenate([jnp.eye(hh, dtype=jnp.float32),
                                   jnp.concatenate([jnp.zeros((1, 1)), jnp.ones((1, lv))], axis=1)], axis=0)
            g = jax.vmap(vjp)(cot)[0]                      # rows: base, level1..L, summed levels
            rows = lambda layers: jnp.concatenate(
                [x.reshape(hh + 1, -1) for k in layers for x in jax.tree_util.tree_leaves(g[k])], axis=1)
            groups = {"trunk": self.trunk_layers}          # full shared trunk (conv/dense + LN affine)
            if cfg.arch == "layernorm":
                groups.update(trunk_wb=TRUNK_LAYERS, trunk_ln=LN_LAYERS)   # conv/dense only; LN affine only
            names = ["base"] + [f"level{k}" for k in range(1, lv + 1)] + ["aux_sum"]
            for grp, layers in groups.items():
                flat = rows(layers)
                nrm = jnp.sqrt(jnp.sum(jnp.square(flat), axis=1))             # [H+1]
                dots = flat @ flat[0]                                         # with the base gradient
                for i, nm in enumerate(names):
                    d[f"heavy/pdc/{grp}_grad_l2/{nm}"] = nrm[i]
                    if i > 0:
                        d[f"heavy/pdc/{grp}_grad_ratio/{nm}"] = jnp.where(nrm[0] > 0, nrm[i] / jnp.where(
                            nrm[0] > 0, nrm[0], 1.0), jnp.nan)
                        ok = (nrm[0] > 0) & (nrm[i] > 0)
                        d[f"heavy/pdc/{grp}_grad_cos/{nm}"] = jnp.where(ok, dots[i] / jnp.where(
                            ok, nrm[0] * nrm[i], 1.0), jnp.nan)
        return d
