"""ale-py environment that reproduces the envpool training preprocessing (mta-spec §1; project.md §6.7 item 2).

Training uses `envpool.make(f"{G}-v5", frame_skip=4, gray_scale=True, img_height=84, img_width=84, stack_num=1,
noop_max=1, repeat_action_probability=0.25, full_action_space=True, use_fire_reset=False, episodic_life=False,
reward_clip=False, max_episode_steps=27000)` (envpool 0.8.4 default `use_inter_area_resize=True`) and builds its own
4-frame stack. This module reproduces envpool's `Reset`/`Step` (envpool `atari_env.h`) with `ale_py.ALEInterface`,
because the diagnostic needs `cloneState`/`restoreState`, which envpool does not expose:

- ALE runs with frame_skip 1 and `repeat_action_probability` inside ALE (sticky actions per emulator frame).
- Reset: `reset_game()`, then one no-op frame (envpool noop_max=1 draws 0 extra no-ops and adds one); if that frame
  ends the game, `reset_game()` again. The observation is the current screen (no max-pool).
- Step: up to 4 frames with the same action; stop early at game over. The screens of frames 3 and 4 go to two
  buffers; only when all 4 frames ran is buffer 0 replaced in place by max(buffer 0, buffer 1). Buffer 0 is then
  resized to 84x84 with cv2 INTER_AREA. (If the game ends in frame 1 or 2, buffer 0 still holds the previous step's
  image, exactly as in envpool.)
- Our 4-frame stack (mta-spec §1): channel-last uint8 (84, 84, 4), oldest frame at index 0, newest at index 3,
  zero-padded at the start of each game, NOT reset at a life loss.
- Life loss: lives decreased during the step -> d = 1, the game continues. Game over -> d = 1 and reset.
  Time limit: 27,000 agent steps -> truncation (d = 0).

Sticky actions and saved states. `cloneState()` (include_rng=False) holds neither the sticky-action RNG nor the
"previous action" that a sticky frame repeats (both stay with the ALE instance; checked in
tests/pmt/diag/test_diag_env.py). `restore()` therefore primes the instance's previous action with the agent's last
action before it restores the state, so the first frame after a restore repeats that action with probability 0.25,
as it would have in the original episode.
"""
from __future__ import annotations

import re
from typing import NamedTuple

import cv2
import numpy as np
from ale_py import ALEInterface, ALEState, LoggerMode, roms

ALEInterface.setLoggerMode(LoggerMode.Error)

# mta-spec §1: the 26 games; task id t = index in this tuple.
GAMES = (
    "Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
    "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
    "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown",
)
N_ACTIONS = 18
FRAME_SKIP = 4
MAX_EPISODE_STEPS = 27_000
STICKY = 0.25
OBS_HW = 84
STACK = 4
SCREEN_HW = (210, 160)
PRIME_FRAMES = 20   # P(the primed action never took hold) = 0.25**20 ~ 1e-12


def task_id(game: str) -> int:
    """Task index of a game in the mta-spec §1 order."""
    return GAMES.index(game)


def rom_id(game: str) -> str:
    """CamelCase game name -> ALE/envpool ROM id ("MsPacman" -> "ms_pacman", "UpNDown" -> "up_n_down")."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", game).lower()


def rom_path(game: str) -> str:
    """Path of the ale-py ROM (byte-identical to envpool's copy for the games checked; see the tests)."""
    return str(roms.get_rom_path(rom_id(game)))


def make_ale(game: str, seed: int, sticky: float = STICKY) -> ALEInterface:
    """A fresh ALE instance: frame_skip 1, sticky actions inside ALE, seeded RNG. Costs about 0.1 s (loadROM)."""
    ale = ALEInterface()
    ale.setInt("random_seed", int(seed) & 0x7FFFFFFF)
    ale.setFloat("repeat_action_probability", float(sticky))
    ale.setInt("frame_skip", 1)
    ale.loadROM(rom_path(game))
    return ale


class StepResult(NamedTuple):
    reward: float      # raw game reward summed over the frames of the step
    life_loss: bool    # lives decreased during the step (d = 1, the game continues)
    game_over: bool    # d = 1, the caller resets
    truncated: bool    # 27,000-step limit reached (d = 0); never set when max_episode_steps is None


class AtariEnv:
    """One Atari game with the envpool training preprocessing (module docstring).

    Args:
        game: CamelCase name from GAMES.
        seed: ALE random seed (drives the sticky-action stream only).
        sticky: repeat_action_probability (0.25 in training and evaluation; 0 for the equivalence check).
        max_episode_steps: truncation limit in agent steps; None disables it (used by rollouts, see rollouts.py).
        stack_out: optional uint8 (84, 84, 4) array to hold the frame stack (for example a shared-memory slot).
        ale: an existing ALE instance for this game (its seed and sticky setting are kept).
    """

    def __init__(self, game: str, seed: int = 0, sticky: float = STICKY,
                 max_episode_steps: int | None = MAX_EPISODE_STEPS, stack_out: np.ndarray | None = None,
                 ale: ALEInterface | None = None):
        self.game = game
        self.sticky = float(sticky)
        self.max_episode_steps = max_episode_steps
        self.ale = ale if ale is not None else make_ale(game, seed, sticky)
        self.action_set = self.ale.getLegalActionSet()
        assert len(self.action_set) == N_ACTIONS, len(self.action_set)
        self._buf = (np.zeros(SCREEN_HW, np.uint8), np.zeros(SCREEN_HW, np.uint8))  # envpool maxpool_buf_[0], [1]
        self._small = np.zeros((OBS_HW, OBS_HW), np.uint8)
        if stack_out is None:
            stack_out = np.zeros((OBS_HW, OBS_HW, STACK), np.uint8)
        assert stack_out.shape == (OBS_HW, OBS_HW, STACK) and stack_out.dtype == np.uint8
        self.stack = stack_out
        # Fast exact shift: on a little-endian machine the 4 frames of one pixel form one uint32 with frame 0 in
        # the lowest byte, so "drop frame 0, move frames 1..3 down, put the new frame at 3" is u >> 8 | new << 24.
        # (A strided slice copy of the channel-last stack costs about 75 us per step; this costs a few us.)
        self._u32 = None
        if (np.little_endian and stack_out.flags.c_contiguous
                and stack_out.__array_interface__["data"][0] % 4 == 0):
            self._u32 = stack_out.view(np.uint32).reshape(OBS_HW, OBS_HW)
            self._tmp32 = np.zeros((OBS_HW, OBS_HW), np.uint32)
        self.lives = 0
        self.steps = 0          # agent steps since the last reset
        self.prev_action = 0    # the agent's last action (index into the 18-action set)

    # ------------------------------------------------------------------------------------------------------------
    def _push(self, zero: bool) -> None:
        cv2.resize(self._buf[0], (OBS_HW, OBS_HW), dst=self._small, interpolation=cv2.INTER_AREA)
        if zero:
            self.stack[...] = 0
            self.stack[:, :, -1] = self._small
        elif self._u32 is not None:
            u, t = self._u32, self._tmp32
            t[...] = self._small
            t <<= 24
            u >>= 8
            u |= t
        else:
            self.stack[:, :, :-1] = self.stack[:, :, 1:]
            self.stack[:, :, -1] = self._small

    def frame(self) -> np.ndarray:
        """The newest preprocessed 84x84 frame (a view into the stack)."""
        return self.stack[:, :, -1]

    def reset(self) -> np.ndarray:
        """envpool Reset with noop_max=1 and no fire reset. Returns the stack [0, 0, 0, first frame]."""
        ale = self.ale
        ale.reset_game()
        ale.act(self.action_set[0])
        if ale.game_over():
            ale.reset_game()
        ale.getScreenGrayscale(self._buf[0])
        self._push(zero=True)
        self.lives = ale.lives()
        self.steps = 0
        self.prev_action = 0
        return self.stack

    def step(self, action: int) -> StepResult:
        """One agent step (envpool Step). Updates the stack in place."""
        ale = self.ale
        act = self.action_set[int(action)]
        reward = 0
        done = False
        n = 0
        for k in range(FRAME_SKIP):
            reward += ale.act(act)
            n += 1
            done = ale.game_over()
            skip_id = FRAME_SKIP - k
            if skip_id <= 2:
                ale.getScreenGrayscale(self._buf[2 - skip_id])
            if done:
                break
        if n == FRAME_SKIP:
            np.maximum(self._buf[0], self._buf[1], out=self._buf[0])
        self._push(zero=False)
        self.steps += 1
        lives = ale.lives()
        life_loss = lives < self.lives
        self.lives = lives
        self.prev_action = int(action)
        truncated = (not done) and self.max_episode_steps is not None and self.steps >= self.max_episode_steps
        return StepResult(float(reward), bool(life_loss), bool(done), bool(truncated))

    # ------------------------------------------------------------------------------------------------------------
    def clone(self) -> bytes:
        """Serialised emulator state (no RNG, no previous action; see the module docstring)."""
        return bytes(self.ale.cloneState().serialize())

    def restore(self, state: bytes, stack: np.ndarray, lives: int, prev_action: int, steps: int = 0) -> None:
        """Put this instance at a saved state: emulator state, frame stack, lives, step count, previous action.

        With sticky actions on, the instance's own "previous action" is first set to `prev_action` by acting it
        for PRIME_FRAMES frames on the saved state, which is then restored again. The instance's sticky RNG is
        not touched by restoreState, so each instance keeps its own stream.
        """
        st = ALEState(state)
        ale = self.ale
        ale.restoreState(st)
        if self.sticky > 0.0:
            a = self.action_set[int(prev_action)]
            for _ in range(PRIME_FRAMES):
                ale.act(a)
            ale.restoreState(st)
        self.stack[...] = stack
        self.lives = int(lives)
        self.steps = int(steps)
        self.prev_action = int(prev_action)
