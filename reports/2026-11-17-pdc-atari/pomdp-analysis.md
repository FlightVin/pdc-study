# Step 4(a) — Where Atari is not Markov, and what that predicts (draft, 2026-11-17 00:40)

**Input.** Our agents see a stack of the last four preprocessed frames: 84×84 grey, each the pixel-wise maximum of
the last two emulator frames of a 4-frame action repeat. Anything that this input does not determine is hidden.

1. **Velocity and the frame stack.** One frame shows positions, not motion. Four frames show motion over the last
   12 emulator frames. Breakout depends most on this: the ball's direction and speed exist only across frames. With
   a stack of one frame (our manipulation), the ball's direction is hidden.
2. **Sticky actions.** With probability 0.25 per emulator frame, the emulator repeats the previous executed action
   instead of the chosen one. The executed action is not observed. Only its effect, for example the paddle's
   displacement, appears in later frames. The return therefore varies with an unobserved coin flip at every step.
3. **Flicker and frame pooling.** Some games draw sprites on alternate frames. The maximum over two frames removes
   most flicker inside one action repeat, so flicker matters little here.
4. **Hidden timers and off-screen state.** Enemy spawns in Seaquest and Asterix come from emulator state (timers,
   random number generator) that the screen does not show. Breakout's ball speed-up is shown only through motion.
   The RAM probes (F2) measure how much of the 128-byte RAM the features encode linearly.
5. **The 27,000-step limit.** Time since the episode start is not observed. We keep the bootstrap at a time-limit
   truncation, so the value target does not treat truncation as a terminal. The limit binds only for agents that
   stall (for example, never launching the ball in Breakout).
6. **Reward clipping.** Learning uses rewards clipped to [−1, 1]. Breakout's bricks are worth 1, 4 or 7 points, and
   Seaquest's and Asterix's rewards differ by event; all become +1. The critic learns the value of clipped rewards,
   while the reported score is unclipped. A critic can rank actions differently from the score.

**Which of our games it matters for.** Breakout: velocity (1) and sticky actions (2), strongly. Seaquest and Asterix:
hidden spawn state (4) and clipping (6). Qbert: sticky actions (2) and clipping (6); its movement is in discrete hops,
so a single frame carries more of the state.

**What the vault's result predicts.** Note 13 §7 found that a critic's loss changes what an agent knows only when
the loss trains a memory. Our agents have no learned memory: the input is a fixed four-frame window. By note 13
§7.1, case 2 ("input insufficient and fixed"), every critic then fits the same targets as functions of the same
input. A distributional critic can represent the spread caused by hidden variables, but an agent that acts on the
mean reads the same number. Predictions for this study:
- P-a. No critic makes a variable outside the four-frame window decodable (F2: executed action beyond its visible
  effect; future life loss). Differences in F1–F3 can only reflect how the trunk organises information that is in the
  input.
- P-b. Under frame stack 1, all critics lose the ball's velocity equally; no critic's advantage over `mse` should grow
  (registered as R7).
- P-c. Without sticky actions the return is less random, so a loss that fits a distribution has less to fit. The
  paper (§5.2.1(b), Figure 15, 60 games, 200M frames) reports that HL-Gauss and MSE perform comparably without sticky
  actions, and that both outperform C51 there.
These predictions are tested by the manipulation (Figure 7) and the probes (Figure 5).
