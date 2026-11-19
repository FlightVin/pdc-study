# STATE — pdc-study (updated 2026-11-18 17:26 EST)

## Objective
Does a distributional (C51, QR) or pseudo-distributional critic (PDC) improve DQN-style and OGPO-style flow
actor–critic agents on Atari, and does any gain come from better features? Online only (A2). Lead game Breakout
(A3), then Qbert, Seaquest, Asterix. Pong is the canary only.

## Established
- Spec of every head, target and loss: `context/pdc-spec.md` v1 (from note 13 §2, note 08 §3, acx.py, paper App. A).
- Paper settings verified against the PDF: Tab. B.1 (DQN+Adam), B.2 (C51/two-hot lr 2.5e-4, ε 3.125e-4), B.3 (σ/ς 0.75).
- Step 2 and Step 3 code pass 39 unit tests (d4591eb). Step 2 ran end to end on Pong (canary, 13 arms, 1M replay).
- Scale fixed: 5M frames, 3 seeds, 2 processes per GPU (DECISIONS 00:20). ~3.5 h per process.
- HL-Gauss as written in the paper is biased inward within ~3σ of the support edge (mean 9.73 at y = 10). No clip
  inside the reachable target range (|y| ≤ 10.71); a guard clip at ±11 only prevents 0/0 outside it.
- No final results. Predictions R1–R8 are registered in `state/DECISIONS.md`.
- Step 3 Design A failed its gate (02:35): Pong at random for σ 0.5 and 1.0; the actor froze (ratio dev 0.0).
  Primary is now Design B (passenger actor beside an unchanged Step 2 learner), pre-registered fallback.

## Uncertain
- Effective `general` lanes: the account's `normal` QOS allows 8 GPUs per user; other jobs on this account held
  5 at 23:18. A3 grants 4 from 01:00, but Slurm may give fewer.
- Cause of the Design A freeze: likely the hard clip of the latent mean (zero gradient at the bound); unverified.
- Whether the passenger actor (with a bound loss) extracts a useful policy from the critic's values.

## Recent evidence — Breakout Step 2 FINAL (13 × 3; one game; FINDINGS 06:00)
- Eval means: pdc-hlg-* 53–65, hlgauss 63, twohot 47, pdc-mse-qr-* 28–39, qr 28, mse 23, c51 19.5,
  pdc-mse-c51-rand 15.5, pdc-mse-c51-base 8.3.
- PDC on MSE base: QR levels help (6/6 pairs), C51 levels hurt (6/6) and inflate value (bias +1.3 to +4.1).
- Stack-1 + sticky (3 seeds): every arm lower; hlgauss and pdc-hlg-c51-base highest.
- Probes (FINDINGS 05:58, 08:35; two state sets): reward- and life-loss-5-ahead R² track score (ρ 0.84–0.97);
  srank does not on Breakout but does on Seaquest/Asterix (FINDINGS 00:47); F1 order depends on the state set; RAM unusable.
## Recent evidence — Qbert Step 2, Breakout Step 3, no-sticky manipulation FINAL (FINDINGS 13:29)
- Qbert: HL-Gauss > MSE 3/3; base factor +0.040 HNS; C51 levels on MSE base lower 6/6; rand head helps (unlike
  Breakout); eval read unusable for ranking (repeated path). pdc-mse-c51-base inflates value on both games.
- Breakout Step 3 (Design B): flow actor SDE-N1 ≈ critic greedy (−0.7, ρ 0.93); critic effects carry over.
- No sticky actions: HL-Gauss − mse gap 61.5 (sticky 39.9; stack 1 3.7). Step 3 probes repeat Step 2 (FINDINGS 13:50).
- Asterix Step 2 FINAL (FINDINGS 17:35): HL-Gauss > MSE 3/3; rand head helps 11/12; pdc-mse-c51-base near random, bias +6.98.
- Step 3 all games (FINDINGS 01:02): SDE − greedy −0.7/+284.5/−53.3/+24.4, ρ 0.93/0.55/0.94/0.61 (B/Q/S/A);
  Asterix: actor favours hlgauss over mse 3/3, critic greedy the reverse 3/3.
- Seaquest Step 2 FINAL (FINDINGS 19:05): HL-Gauss base > MSE base 12/12; pdc-hlg-c51-* best; pdc-mse-c51-base lowest, bias +8.85 (fails on all 4 games).
## Decisions (and why) — details in state/DECISIONS.md
- Packing: one job = one GPU, 2 processes (13 learners each; 18 for the manipulation); 5M frames; ~5.1 h per process.
- Replay 1M per learner in host RAM (frames stored once). Per-learner RNG streams seeded by seed → paired arms.
- `rand` head drawn from base + 4 levels (PROJECT §5 over acx.py). QR-DQN-1: 200 quantiles, κ 1, lr 5e-5.
- Lead game Breakout (owner's suggestion; dense reward, 4 actions, velocity only across frames).
- Budget (A5, 2026-11-19): ≤ 8 `general` + ≤ 24 `preempt` GPUs (account limits, shared with the other agent), ≤ 30 CPU cores.

## Blockers
- None blocking. Fair share still ~0 (36), but `general` jobs rank ~8,900 and start; `preempt` (~2,600) gives no
  estimate. Breakout complete 13:47 (+227 min). Step 2 all games done 18:56 (+296 min; sacct). Forecast (01:02): Step 3 DONE 01:00;
  P4 minimum DONE 03:38 (sacct). Report COMPLETE 12:57: report.md (1e14e18) unchanged;
  addendum A1–A6 + manifest (78 runs) + audit passes 1–3 pushed 2298eee. No job running or pending.

## Next actions
0. ALL MINIMUMS MET: Step 2 18:56, Step 3 01:00, probes 01:11, Asterix manipulation 03:38 (FINDINGS 03:41: lead
   widens under stack 1, reverses without sticky — opposite to Breakout). Final report pushed 1e14e18
   (audit.md, §9 certification).
1. x-ctrl DONE 06:05, harvested (FINDINGS 06:10): -sg removes the pdc-mse-c51-base harm and inflation (3/3, bias
   at mse level) → the deficit comes through the trunk. l1x4 worse 3/3 (training, bias). One game.
2. x-lr DONE 07:19 (FINDINGS 07:22): HL-Gauss > MSE at both lrs 3/3 (training), but +1.7 at the MSE lr vs +20.8 at
   the HL-Gauss lr; most of the reported +35.1 is lr. Eval: no clear attribution (2/3). Breakout only.
   Addendum pushed ef9200f (audited; at the MSE lr the gap is within run-to-run noise).
3. x-lr all four games DONE 09:04 (FINDINGS 09:06): the HL-Gauss > MSE win depends on the lr — at the MSE lr
   5/12 pairs (loses 3/3 on Qbert and Asterix), at the HL-Gauss lr 12/12. Four-game rule (DECISIONS 07:24) fails.
   Addendum (A1–A5) audited twice and pushed 5911160 (09:10). No job running. 
4. x-lrp DONE (FINDINGS 12:47): HL-Gauss base 15/24 at MSE's lr (rule fails), 23/24 at its own → depends on the lr.
   Addendum A6 audited (pass 3: 94 items, 93 match, 1 cannot verify; 7 objections taken) and pushed 2298eee.
5. Report revision A4 (owner) pushed 003961c (17:26): §2.1, §5.1 merge, Figures 1–2 new, 4 and 6 redrawn. Its audit found
   the Asterix human score error (7127.7 = Alien; correct 8503.3): fixed, all HNS numbers recomputed (FINDINGS 17:22).
6. Open question if work resumes: does any base-loss gain survive a per-arm lr tune (more than two lrs)?
3. Interim 2 pushed 13:29 (c62fa67). Next: final report + audit + certification after Step 3 on all games.
