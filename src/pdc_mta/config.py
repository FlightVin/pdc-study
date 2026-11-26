"""Run configuration of the Phase 2 training loop (mta-spec §1–§6; project.md §6.1, §6.8).

One `Config` holds every setting of one run (or of K packed runs that share all shapes). The anchor fields use the
attribute names that `anchors.coerce_config` reads (anchor, m, M, L, sigma_per_bin, gamma, kappa, channels, n_tasks,
embed_dim, width, depth, n_actions, augment, pad, feat_grad_norms, dtype), so the same object is passed to
`anchors.make(cfg)` and to `loss_fn(..., cfg)`.

Status tags follow mta-spec: [owner] [sketch] [BRC] [DrQ] [default].
"""
from __future__ import annotations

import dataclasses
import json

# mta-spec §1: the 26 games; task id t in 0..25 follows this order.
GAMES = (
    "Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
    "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
    "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown",
)

# Anchor names accepted on the command line (mta-spec §4 table; the names of losses.FAMILIES).
# Study 3 (project.md §13): evaluation after 25k, 50k, ..., 500k (every 25k) and 550k, ..., 1.25M (every 50k).
# Amendment A4 (2026-11-26 17:22): Group A trains 250k steps (its points <= 250k: every 25k, 10 points); Group B
# trains 10M steps: the 35 points through 1.25M, then every 250k from 1.5M through 10M (35 more; 70 in total).
# Points beyond a run's --steps are dropped (Config.eval_points).
DMS_EVAL_POINTS = (tuple(range(25_000, 500_001, 25_000)) + tuple(range(550_000, 1_250_001, 50_000))
                   + tuple(range(1_500_000, 10_000_001, 250_000)))
assert len(DMS_EVAL_POINTS) == 70 and DMS_EVAL_POINTS[0] == 25_000 and DMS_EVAL_POINTS[34] == 1_250_000
assert DMS_EVAL_POINTS[-1] == 10_000_000

NETS = ("impala", "nature")          # Group A (study-2 network) / Group B (study-1 Nature-DQN network)
EVAL_SCHEDULES = ("every", "dms")    # study 2: every eval_every steps and at the end / study 3: DMS_EVAL_POINTS

# Owner amendment A2 (2026-11-26): every study-3 evaluation point evaluates the same frozen model twice.
# condition -> sticky-action probability of the evaluation pools (None = the training value cfg.sticky = 0.25).
EVAL_CONDITIONS = {"sticky_on": None, "sticky_off": 0.0}   # sticky_on is the primary condition


def condition_sticky(cfg, condition) -> float:
    """Sticky-action probability of an evaluation condition (None: no condition, the study-2 single evaluation)."""
    if condition is None:
        return float(cfg.sticky)
    v = EVAL_CONDITIONS[condition]
    return float(cfg.sticky if v is None else v)


ANCHORS = ("hl", "c51", "qr", "c51_precond", "pdc_hl_c51", "pdc_mse_qr", "twohot")
PDC_ANCHORS = ("pdc_hl_c51", "pdc_mse_qr")


@dataclasses.dataclass(frozen=True)
class Config:
    # ---- anchor (mta-spec §4; names as in anchors.AnchorConfig) ----
    anchor: str = "c51"
    m: int = 101                       # atoms / bins [sketch centre]
    M: int = 200                       # quantiles [sketch centre]
    L: int = 8                         # PDC levels [sketch centre]
    sigma_per_bin: float = 0.75        # HL-Gauss sigma in bin widths [sketch centre]
    kappa: float = 1.0                 # quantile Huber threshold
    vmin: float = -10.0                # support [owner: +-8 inside +-10]
    vmax: float = 10.0
    # ---- network (mta-spec §2; study 3 project.md §5) ----
    net: str = "impala"                # "impala" (Group A, study 2) | "nature" (Group B, study-1 DQN network)
    conv_impl: str = "lax"             # Group B convolutions: "lax" (nn.Conv) | "patch" (patches + GEMM; same function)
    channels: tuple = (128, 256, 256)
    n_tasks: int = 26
    embed_dim: int = 32
    width: int = 512
    depth: int = 1                    # one Dense-512 -> LN -> ReLU block (sketch §1, BRC Fig. 14; audit 3 row 36)
    n_actions: int = 18
    augment: bool = True               # DrQ random shift [DrQ]
    pad: int = 4
    feat_grad_norms: bool = False      # off in the training update (costs 100-275 ms/update); see gradnorm_every
    dtype: str = "float32"
    # ---- optimiser (mta-spec §2) ----
    lr: float = 1e-4                   # grid {3e-5, 1e-4, 3e-4} (H1 C5)
    weight_decay: float = 1e-4         # AdamW [BRC]
    adam_eps: float = 1.5e-4           # [DrQ]
    tau: float = 5e-3                  # Polyak, after every gradient update [BRC, R-P15]
    # ---- data, targets, schedule (mta-spec §3) ----
    gamma: float = 0.99                # [BRC, R-P4]
    n_step: int = 3                    # main head / PDC base
    level_n: int = 1                   # PDC levels: 1-step backups (design default); 3 = base's 3-step window (owner H7)
    batch_size: int = 256
    per_game: int = 9                  # stratified: 9 per game + (batch - 9*26) extra games without replacement [R-P9]
    utd: int = 2                       # updates per joint step [BRC]
    learning_starts: int = 1600        # joint steps [DrQ min_replay_history]
    replay_capacity: int = 100_000     # transitions per game [BRC]
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 5000        # linear after learning_starts [sketch, DrQ]
    eps_eval: float = 0.001            # [DrQ]
    reward_scale: float = 8.0          # r~ = r * 8 / max(Gbar, 1e-3) [BRC Eq. 2-3, owner]
    gbar_floor: float = 1.0             # DECISIONS 2026-11-20 01:1x: floor 1 (no 8000x transient while Gbar = 0)
    gbar_init: float = 1.0             # Gbar before the first completed segment
    sample_candidates: int = 8         # uniform candidates per sample; the first valid one is used (replay.py)
    # ---- environment (mta-spec §1) ----
    games: tuple = GAMES
    frame_skip: int = 4
    sticky: float = 0.25               # [owner]
    noop_max: int = 1
    max_episode_steps: int = 27_000    # agent steps; truncation (d = 0, bootstrap kept)
    env_threads: int = 1               # envpool threads per (run, game) pool
    # ---- run length, evaluation, diagnostics (mta-spec §5-§6) ----
    steps: int = 100_000               # agent steps per game = joint steps [R-P8]
    eval_every: int = 50_000           # evaluation at every multiple and at the end
    eval_games: int = 10               # games per task, eps = 0.001
    eval_max_steps: int = 27_000
    eval_schedule: str = "every"       # "every" (study 2) | "dms" (study 3: the points of DMS_EVAL_POINTS <= steps)
    eval_conditions: tuple = ()        # () = one evaluation per point (study 2); study 3 (A2): sticky_on, sticky_off
    eval_points_override: tuple = ()   # TEST ONLY: explicit evaluation steps (replaces the schedule)
    eval_all_heads: bool = False       # PDC: also act with every level head, at the final evaluation point only
    probe_windows: int = 2000          # horizon check: windows of L + 1 states per game (project.md §6.8)
    horizon_every: int = 0             # extra horizon-check points (joint steps; 0 = only at evaluation points)
    diag_every: int = 1000             # joint steps (2,000 updates): per-task loss and gradient norm
    gradnorm_every: int = 1000         # updates (= 500 joint steps at UTD 2): per-head gradient norms, own jit
    # ---- logging and checkpoints (project.md §6.8) ----
    log_every: int = 1000              # joint steps per curve bin
    flush_secs: float = 600.0          # write the compact files at least this often
    ckpt_every: int = 10_000           # joint steps between periodic checkpoints (when --ckpt is set)
    ckpt_keep: int = 1                 # recovery checkpoints retained (study 3: 2; project.md §12)
    ckpt_secs: float = 0.0             # wall seconds between extra checkpoints (0 = off; study 3: 1800)
    ckpt_at_eval: bool = False         # also checkpoint at every evaluation point (study 3)
    milestones: bool = False           # online parameters at every evaluation point -> <ckpt>/milestones (study 3)
    ckpt_compress_level: int = 1       # zlib level of the compressed replay frames
    fused: bool = True                 # one jit for action selection + updates (see train.py "Step modes")

    def __post_init__(self):
        assert self.anchor in ANCHORS, f"anchor must be one of {ANCHORS}, got {self.anchor!r}"
        assert self.net in NETS, f"net must be one of {NETS}, got {self.net!r}"
        assert self.conv_impl in ("lax", "patch"), self.conv_impl
        assert self.eval_schedule in EVAL_SCHEDULES, self.eval_schedule
        assert self.ckpt_keep >= 1, self.ckpt_keep
        object.__setattr__(self, "eval_points_override", tuple(int(x) for x in self.eval_points_override))
        object.__setattr__(self, "eval_conditions", tuple(self.eval_conditions))
        assert all(c in EVAL_CONDITIONS for c in self.eval_conditions), self.eval_conditions
        assert len(set(self.eval_conditions)) == len(self.eval_conditions), self.eval_conditions
        object.__setattr__(self, "channels", tuple(int(c) for c in self.channels))
        object.__setattr__(self, "games", tuple(self.games))
        G = len(self.games)
        assert self.n_tasks == G, (self.n_tasks, G)
        extra = self.batch_size - self.per_game * G
        assert 0 <= extra <= G, f"batch {self.batch_size} needs 0 <= batch - per_game*G <= G, got {extra}"
        assert self.replay_capacity >= 8, self.replay_capacity

    # ------------------------------------------------------------------ derived
    @property
    def n_games(self) -> int:
        return len(self.games)

    @property
    def extra_per_batch(self) -> int:
        return self.batch_size - self.per_game * self.n_games

    @property
    def pdc(self) -> bool:
        return self.anchor in PDC_ANCHORS

    def epsilon(self, t: int) -> float:
        """Training epsilon at joint step t (0-based): 1.0 before learning starts, then linear to 0.01 over 5,000."""
        if t < self.learning_starts:
            return float(self.eps_start)
        frac = min(1.0, (t - self.learning_starts) / max(1, self.eps_decay_steps))
        return float(self.eps_start + frac * (self.eps_end - self.eps_start))

    def eval_points(self) -> list:
        """Joint-step counts after which an evaluation runs.

        "every" (study 2): every multiple of eval_every below steps, and steps. "dms" (study 3, project.md §13): the
        points of DMS_EVAL_POINTS that are <= steps (A4: 10 at 250k for Group A, 70 at 10M for Group B). A TEST-ONLY override replaces both.
        """
        if self.eval_points_override:
            return sorted(p for p in self.eval_points_override if p <= self.steps)
        if self.eval_schedule == "dms":
            assert len(DMS_EVAL_POINTS) == 70
            return [p for p in DMS_EVAL_POINTS if p <= self.steps]
        pts = list(range(self.eval_every, self.steps, self.eval_every)) if self.eval_every > 0 else []
        return pts + [self.steps]

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["channels"] = list(self.channels)
        d["games"] = list(self.games)
        d["eval_points_override"] = list(self.eval_points_override)
        d["eval_conditions"] = list(self.eval_conditions)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def from_dict(d: dict) -> Config:
    names = {f.name for f in dataclasses.fields(Config)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
    return Config(**kw)


def shape_key(cfg: Config) -> tuple:
    """Fields that must match for runs to be packed with vmap (identical shapes and code paths)."""
    d = cfg.to_dict()
    d.pop("lr")
    return tuple(sorted((k, json.dumps(v)) for k, v in d.items()))
