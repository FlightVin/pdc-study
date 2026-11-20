# VINEETH-TODO: exploration with PDC — assumptions, where exploration comes in, next steps

Purpose: one page on the exploration idea in the professor's note. It covers what the idea assumes, how exploration
should enter the agent, and what to do next. The derivations, examples and evidence are in
[initial-pondering-on-exploration.md](initial-pondering-on-exploration.md). Written 2026-11-19. Nothing here has
been run.

## 1. The note and our current read

> "Explorer and exploitative (dist vs mean) – uses argmax of distribution (top-N); IQL style."

Current read (reading 1, not yet confirmed by the professor): keep the PDC critic as the draft trains it, and act with
two rules.
- **Exploiter:** take the best of N actions drawn from the policy, scored by the base critic's mean Q⁰. This is what
  OGPO does now.
- **Explorer:** take the best of N actions drawn from the policy, scored by the mean of the top share of PDC level k.

The alternative (reading 2) puts an IQL expectile into the training target instead. See the exploration note §4–§6.

## 2. What we assume

| assumption | why the idea needs it | multi-task Atari | toy task B (1-D sketch §8) | OGPO-style continuous control |
|---|---|---|---|---|
| transitions are deterministic | then a level's spread is the policy's indecision, not luck, so its upper part is optimism over choices ("IQL style") | **no**: sticky actions, hidden state in the frame stack | yes | expected for a deterministic simulator with state input; check per task |
| the policy is stochastic and supplies N sampled next actions | it creates the spread | **no**: greedy a′ under double Q-learning | yes | yes (flow policy) |
| the spread is large enough to resolve | otherwise the explorer acts exactly like the exploiter | unknown | measured exactly | **failed once**: note 09 measured at most a third of an atom spacing |
| the critic learns plain means | keeps errors from compounding through the targets | yes | yes | yes |

## 3. How exploration should come in

1. **Only through acting.** The explorer collects the data. The exploiter is evaluated. The critic's training does
   not change. Optimism inside the training targets compounds errors to about b / (1 − γ) and inflates values
   (exploration note §3.9).
2. **Over actions only.** The upper statistic must reflect which actions the policy might take, never lucky
   transitions. In the draft's world this holds by construction. In a random world, take the upper statistic over the
   Q⁰ values of sampled next actions, not over a level's raw spread (exploration note §3.7, §4.4).
3. **Know what it can do.** The level spread shrinks when the policy commits, not when data arrives. So reading 1
   is improvement with a k-step look-ahead. It can help the policy **commit** to a good option it already knows. It
   cannot help **discover** a reward the agent has never seen, because the spread carries no information about
   unvisited states.
4. **Discovery needs an epistemic bonus**, one that shrinks with data: ensemble disagreement (as in OAC and BRO) or
   counts. An option to test later, not a result: score the explorer by the top-share mean of level k plus
   β × ensemble disagreement, so it covers both commitment and discovery.
5. **Reading 2 only with safeguards:** a moderate τ (IQL uses 0.7–0.9), a minimum over an ensemble, and value-bias
   logging.

## 4. To do

- [ ] **Ask the professor** the six questions in the exploration note §10. The two that matter most: does
      "distribution" mean a PDC level or the policy's action distribution? Is the optimism only in acting?
- [ ] **Run the toy first** (1-D sketch §8, after go-ahead): the spread check, then the control comparison
      (discovery time and commitment time), then choice or luck (task B2).
- [ ] **Review how the explorer toy tasks are sketched**, later:
      [`next_1d_task_pdc_sketch.md`](next_1d_task_pdc_sketch.md) §8 (tasks, agents including an oracle explorer,
      measurements, the exact spread table, predictions and how to read the outcomes).
- [ ] **If the toy is positive:** test in a deterministic continuous-control task with a stochastic actor and a
      sparse reward (exploration note §9, step 2).
- [ ] **Keep multi-task Atari for the six-critic comparison.** Do not use it as the first test of exploration. If it
      is tested there later, use sampled next actions and the action-only statistic.
- [ ] **Choose between reading 1 and reading 2** only after the professor answers.
