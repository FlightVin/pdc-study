"""Resolved run configuration. Every value is fixed by project.md §6–§10; see source_audit.md."""
import dataclasses
import hashlib
import json

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")
METHODS = ("c51", "hlgauss")
SEEDS = (1, 2)

# Evaluation schedule (project.md §10), in training agent steps (env transitions).
EVAL_POINTS = ([0, 250_000, 500_000] + [m * 1_000_000 for m in range(1, 9)]
               + [8_000_000 + k * 250_000 for k in range(1, 9)])
assert EVAL_POINTS[-1] == 10_000_000 and len(EVAL_POINTS) == 19


@dataclasses.dataclass(frozen=True)
class Config:
    game: str
    method: str            # "c51" or "hlgauss"
    seed: int
    total_env_steps: int = 10_000_000     # training agent steps (transitions), warm-up included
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

    @property
    def run_id(self) -> str:
        return f"ars-{self.method}-{self.game.lower()}-s{self.seed}"

    @property
    def hl_sigma(self) -> float:
        return self.hl_sigma_ratio * (self.v_max - self.v_min) / self.num_atoms

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["eval_points"] = EVAL_POINTS
        d["run_id"] = self.run_id
        d["hl_sigma"] = self.hl_sigma
        return d

    def config_hash(self) -> str:
        """Hash of the resolved configuration (excluding nothing; test overrides change it)."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def production_configs():
    return [Config(game=g, method=m, seed=s) for g in GAMES for m in METHODS for s in SEEDS]


def seed_key(*parts) -> int:
    """Deterministic 63-bit integer from labelled parts (independent RNG streams per purpose)."""
    h = hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
