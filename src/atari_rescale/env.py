"""Atari environment reproducing Dopamine's gym-v0 + AtariPreprocessing behavior on ale_py directly.

Reference (behavioral, not copied): dopamine/discrete_domains/atari_lib.py at 485ea99, lines 69-103 and 332-519.
- Sticky actions via ALE repeat_action_probability (applied per emulator frame).
- Frame skip 4; raw rewards summed over the skipped frames; no clipping; stop early on game over.
- Grayscale of the last two frames (steps 2 and 3), elementwise max, cv2 INTER_AREA resize to 84x84, uint8.
- Reset: reset_game(); current frame and a zero frame are max-pooled (no no-op starts, no FIRE).
- Minimal action set. Life loss is reported (for normalization segments) but is never a TD terminal.
"""
import hashlib

import cv2
import numpy as np

cv2.setNumThreads(1)


def _rom_path(game: str) -> str:
    from ale_py import roms
    name = game[0].lower() + game[1:]
    snake = "".join("_" + c.lower() if c.isupper() else c for c in game).lstrip("_")
    if hasattr(roms, "get_rom_path"):
        for cand in (snake, name, game):
            try:
                p = roms.get_rom_path(cand)
                if p:
                    return str(p)
            except Exception:  # noqa: BLE001 - try the next spelling
                pass
    return str(getattr(roms, game))


def rom_md5(game: str) -> str:
    with open(_rom_path(game), "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


class AtariEnv:
    """One ALE instance. step() returns (obs, raw_reward, game_over, life_lost)."""

    def __init__(self, game: str, seed: int, sticky: float, frame_skip: int = 4, screen_size: int = 84):
        from ale_py import ALEInterface, LoggerMode
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.game, self.frame_skip, self.screen_size = game, frame_skip, screen_size
        self.ale = ALEInterface()
        self.ale.setInt("random_seed", int(seed) % (2 ** 31 - 1))
        self.ale.setFloat("repeat_action_probability", float(sticky))
        self.ale.setInt("frame_skip", 1)
        self.ale.setBool("color_averaging", False)
        self.ale.loadROM(_rom_path(game))
        self.actions = np.asarray(self.ale.getMinimalActionSet())
        h, w = self.ale.getScreenDims()
        self._buf = np.zeros((2, h, w), np.uint8)
        self.lives = 0
        self.frames = 0      # emulator frames executed (all episodes)
        self.frame_stats = None   # optional RewardStats fed with every emulator-frame reward

    @property
    def num_actions(self) -> int:
        return len(self.actions)

    def action_meanings(self):
        from ale_py import Action
        return [a.name if hasattr(a, "name") else Action(int(a)).name for a in self.actions]

    def _obs(self) -> np.ndarray:
        np.maximum(self._buf[0], self._buf[1], out=self._buf[0])
        return cv2.resize(self._buf[0], (self.screen_size, self.screen_size), interpolation=cv2.INTER_AREA)

    def reset(self) -> np.ndarray:
        self.ale.reset_game()
        self.lives = self.ale.lives()
        self.ale.getScreenGrayscale(self._buf[0])
        self._buf[1].fill(0)
        return self._obs()

    def step(self, action_index: int):
        a = self.actions[action_index]
        reward = 0.0
        game_over = False
        fs = self.frame_stats
        for t in range(self.frame_skip):
            fr = self.ale.act(a)
            reward += fr
            if fs is not None:
                fs.add(float(fr))
            self.frames += 1
            game_over = self.ale.game_over()
            if t >= self.frame_skip - 2:
                self.ale.getScreenGrayscale(self._buf[t - (self.frame_skip - 2)])
            if game_over:
                break
        new_lives = self.ale.lives()
        life_lost = new_lives < self.lives
        self.lives = new_lives
        return self._obs(), float(reward), game_over, life_lost

    # Exact mid-episode checkpointing (emulator state including the sticky-action RNG).
    def get_state(self) -> dict:
        import pickle
        st = self.ale.cloneState(include_rng=True)
        return {"ale": pickle.dumps(st),
                "buf": self._buf.copy(), "lives": self.lives, "frames": self.frames}

    def set_state(self, d: dict, warm_steps: int = 8):
        """Restore an exact emulator state. ale_py 0.12.1 leaves some emulator state uninitialized until the first
        frames after reset (observed for Qbert: restoring into a just-reset emulator diverges; restoring after any
        stepping is exact). So step the fresh emulator first; restoreState then overwrites everything it carries.
        Exactness is tested for all four games in tests/ars/test_env.py."""
        import pickle
        self.ale.reset_game()
        for _ in range(warm_steps):
            self.ale.act(self.actions[0])
        self.ale.restoreState(pickle.loads(d["ale"]))
        self._buf[...] = d["buf"]
        self.lives, self.frames = int(d["lives"]), int(d["frames"])
