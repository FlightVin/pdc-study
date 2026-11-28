"""Resolved run configuration. Every value is fixed by project.md §6–§10; see source_audit.md."""
import dataclasses
import hashlib
import json

ORIGINAL_GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")          # the completed 10M study (milestone e072643)
NEW_GAMES = ("Pong", "SpaceInvaders", "MsPacman", "Frostbite")            # added by the 50M extension (not preregistered)
GAMES = ORIGINAL_GAMES + NEW_GAMES
METHODS = ("c51", "hlgauss", "pdc")
SEEDS = (1, 2)       # scope amendment 2026-11-28: seeds 1 and 2 only (seed 3 cancelled before any run started)
ARCHS = ("plain", "layernorm")   # scope amendment §1, §5
BEHAVIORS = ("mean", "upper_tail")   # upper-tail amendment §1, §9: "mean" = existing mean-greedy controls
UPPER_TAIL_METHODS = ("c51", "pdc")  # no HL-Gauss upper-tail condition (amendment §1)

# Evaluation schedule in training agent steps (env transitions).
# Through 10M: the completed study's 19 points (project.md §10). After 10M (extension §7): every 1M from 11M through
# 45M, then every 250K from 45.25M through 50M.
EVAL_POINTS_10M = ([0, 250_000, 500_000] + [m * 1_000_000 for m in range(1, 9)]
                   + [8_000_000 + k * 250_000 for k in range(1, 9)])
assert EVAL_POINTS_10M[-1] == 10_000_000 and len(EVAL_POINTS_10M) == 19
EVAL_POINTS = (EVAL_POINTS_10M + [m * 1_000_000 for m in range(11, 46)]
               + [45_000_000 + k * 250_000 for k in range(1, 21)])
assert EVAL_POINTS[-1] == 50_000_000 and len(EVAL_POINTS) == 19 + 35 + 20 and len(set(EVAL_POINTS)) == len(EVAL_POINTS)
# 100-episode evaluations per sticky mode: 10M (milestone; seed list "final", as in the completed study) and 50M
# (final model; a fresh disjoint seed list "final50m").
FINAL_EVAL_POINTS = {10_000_000: "final", 50_000_000: "final50m"}


@dataclasses.dataclass(frozen=True)
class Config:
    game: str
    method: str            # "c51", "hlgauss" or "pdc"
    seed: int
    arch: str = "plain"    # "plain" (validated network) or "layernorm" (4 LayerNorm modules in the trunk; amendment §5)
    # Training behavior policy (upper-tail amendment §3-§6): "mean" = epsilon-greedy on the mean (controls);
    # "upper_tail" = epsilon-greedy on S (C51: mu + beta*(U_rho - mu); PDC: Q0 + beta*(U_rho(Z_k) - mu(Z_k))).
    # beta, rho, k are fixed (1, 0.5, 4); other values are TEST-ONLY. Never used for targets or evaluation.
    behavior: str = "mean"
    ut_beta: float = 1.0
    ut_rho: float = 0.5
    pdc_behavior_level: int = 4
    total_env_steps: int = 50_000_000     # training agent steps (transitions), warm-up included (extension §1)
    # Learning (§6)
    gamma: float = 0.99
    update_horizon: int = 1
    replay_capacity: int = 1_000_000
    min_replay_history: int = 20_000
    batch_size: int = 32
    update_period: int = 4
    target_update_period: int = 8_000
    learning_rate: float = 0.00025
    adam_eps: float = 0.0003125
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    epsilon_train: float = 0.01
    epsilon_decay_period: int = 250_000
    epsilon_eval: float = 0.001
    num_atoms: int = 51
    v_min: float = -10.0
    v_max: float = 10.0
    hl_sigma_ratio: float = 0.75
    # PDC (extension §4): HL-Gauss base head 0 + pdc_levels C51 level heads; loss = base + pdc_aux_weight * sum(levels).
    # pdc_aux_weight is 1.0 in production; 0.0 is a TEST-ONLY configuration (§5 gate), never a production condition.
    pdc_levels: int = 8
    pdc_aux_weight: float = 1.0
    # Environment (§7)
    sticky_train: float = 0.25
    frame_skip: int = 4
    stack_size: int = 4
    screen_size: int = 84
    max_episode_steps: int = 27_000
    # Normalization (§8)
    norm_numerator: float = 8.0
    norm_gamma: float = 0.99
    norm_floor: float = 1.0
    # Evaluation (§10)
    eval_episodes: int = 10
    final_eval_episodes: int = 100
    eval_sticky_modes: tuple = (0.25, 0.0)
    # Diagnostics (§11)
    diag_every_updates: int = 1_000
    diag_heavy_every_updates: int = 10_000
    probe_every_env_steps: int = 250_000
    # Checkpointing (§13)
    ckpt_every_env_steps: int = 250_000
    ckpt_every_seconds: int = 1_800
    ckpt_generations: int = 2

    def __post_init__(self):
        assert self.game in GAMES, self.game
        assert self.method in METHODS, self.method
        assert self.pdc_levels >= 1
        assert self.arch in ARCHS, self.arch
        assert self.behavior in BEHAVIORS, self.behavior
        if self.behavior == "upper_tail":
            assert self.method in UPPER_TAIL_METHODS, f"no upper-tail condition for {self.method}"
            assert 0.0 < self.ut_rho <= 1.0 and 1 <= self.pdc_behavior_level <= self.pdc_levels

    @property
    def run_id(self) -> str:
        # Plain runs keep the completed study's run-id scheme (legacy paths unchanged); LayerNorm runs add "-ln".
        arch = "" if self.arch == "plain" else "-ln"
        beh = "" if self.behavior == "mean" else "-ut"
        return f"ars-{self.method}{arch}{beh}-{self.game.lower()}-s{self.seed}"

    @property
    def hl_sigma(self) -> float:
        return self.hl_sigma_ratio * (self.v_max - self.v_min) / self.num_atoms

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if self.method != "pdc":            # PDC keys exist only in PDC configurations
            d.pop("pdc_levels"), d.pop("pdc_aux_weight")
        if self.arch == "plain":            # plain hashes are unchanged by the architecture amendment
            d.pop("arch")
        if self.behavior == "mean":         # control hashes are unchanged by the upper-tail amendment
            for k in ("behavior", "ut_beta", "ut_rho", "pdc_behavior_level"):
                d.pop(k)
        elif self.method != "pdc":
            d.pop("pdc_behavior_level")
        d["eval_points"] = EVAL_POINTS
        d["final_eval_points"] = {str(k): v for k, v in FINAL_EVAL_POINTS.items()}
        d["run_id"] = self.run_id
        d["hl_sigma"] = self.hl_sigma
        return d

    def legacy_10m_dict(self) -> dict:
        """The completed study's resolved configuration (code 52a714b) for this game/method/seed: the same fields with
        the 10M horizon and its 19-point schedule. Its hash must equal the hash stored in that study's checkpoints;
        migration.py uses this to prove every shared setting is unchanged."""
        assert is_continuation(self)
        d = dataclasses.asdict(dataclasses.replace(self, total_env_steps=10_000_000))
        d.pop("pdc_levels"), d.pop("pdc_aux_weight"), d.pop("arch")
        for k in ("behavior", "ut_beta", "ut_rho", "pdc_behavior_level"):
            d.pop(k)
        d["eval_points"] = EVAL_POINTS_10M
        d["run_id"] = self.run_id
        d["hl_sigma"] = self.hl_sigma
        return d

    def config_hash(self) -> str:
        """Hash of the resolved configuration (excluding nothing; test overrides change it)."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def production_configs():
    """The 160 runs: 96 mean-behavior controls (8 games x 3 methods x 2 architectures x seeds 1-2; scope amendment §1)
    + 64 upper-tail runs (8 games x {c51, pdc} x 2 architectures x seeds 1-2; upper-tail amendment §1)."""
    controls = [Config(game=g, method=m, seed=s, arch=a) for g in GAMES for m in METHODS for a in ARCHS for s in SEEDS]
    upper = [Config(game=g, method=m, seed=s, arch=a, behavior="upper_tail")
             for g in GAMES for m in UPPER_TAIL_METHODS for a in ARCHS for s in SEEDS]
    return controls + upper


def is_continuation(cfg) -> bool:
    """The 16 completed 10M runs that continue to 50M (extension §1, §6)."""
    return (cfg.method in ("c51", "hlgauss") and cfg.game in ORIGINAL_GAMES and cfg.seed in (1, 2)
            and cfg.arch == "plain" and cfg.behavior == "mean")


def legacy_hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def seed_key(*parts) -> int:
    """Deterministic 63-bit integer from labelled parts (independent RNG streams per purpose)."""
    h = hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
