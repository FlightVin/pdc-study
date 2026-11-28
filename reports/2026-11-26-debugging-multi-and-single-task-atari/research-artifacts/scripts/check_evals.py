"""Audit study-3 evaluation records (amendment A2) independently of the project code.

Run: ssh babel python3 - < RA/scripts/check_evals.py
For every run directory and every (eval point, condition) it checks: 10 episodes 0..9, the sticky value
(0.25 / 0.0), eps 0.001, terminations (game over, or truncation at the 27,000-step cap, which is counted
in the problems column as cap_truncations=N without failing the point), and the evaluation seed recomputed from the protocol formula
(1200000000 + 1000003*seed + 10007*game_index + 100*eval_index + 50*c) mod (2^31-1) + episode.
Prints CSV: run,eval_index,eval_step,condition,episodes,mean_score,ok,problems
"""
import glob, json, os

GAMES = ("Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
         "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
         "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown")
POINTS = (list(range(25_000, 500_001, 25_000)) + list(range(550_000, 1_250_001, 50_000))
          + list(range(1_500_000, 10_000_001, 250_000)))
STICKY = {"sticky_on": (0, 0.25), "sticky_off": (1, 0.0)}

print("run,eval_index,eval_step,condition,episodes,mean_score,ok,problems")
for d in sorted(glob.glob(os.path.expanduser("~/ae-pdc/results/dms-*/*/dms-*/s*-lr*"))):
    run = d.split("/")[-2]
    f = os.path.join(d, "eval_episodes.jsonl")
    if not os.path.exists(f):
        continue
    rows = [json.loads(l) for l in open(f) if l.strip()]
    keys = sorted({(r["eval_index"], r["condition"]) for r in rows})
    for ei, cond in keys:
        E = [r for r in rows if r["eval_index"] == ei and r["condition"] == cond]
        c, sticky = STICKY[cond]
        probs = []
        step = E[0]["eval_step"]
        if POINTS[ei] != step:
            probs.append("step!=schedule")
        if sorted(r["episode"] for r in E) != list(range(10)):
            probs.append("episodes!=0..9")
        if any(r["sticky"] != sticky for r in E):
            probs.append("sticky")
        if any(r["eps"] != 0.001 for r in E):
            probs.append("eps")
        # Valid endings: game over, or truncation exactly at the protocol's 27,000-step episode cap (project.md §7).
        if any(not (r["termination"] == "game_over" or (r["termination"] == "truncation" and r["length"] == 27_000))
               for r in E):
            probs.append("termination")
        ncap = sum(r["termination"] == "truncation" for r in E)
        for r in E:
            base = (1_200_000_000 + 1_000_003 * r["run_seed"] + 10_007 * GAMES.index(r["game"]) + 100 * ei
                    + 50 * c) % (2**31 - 1)
            if r["eval_env_seed"] != base + r["episode"]:
                probs.append("seed")
                break
        mean = sum(r["score"] for r in E) / len(E)
        note = [f"cap_truncations={ncap}"] if ncap else []
        print(f"{run},{ei},{step},{cond},{len(E)},{mean:.2f},{int(not probs)},{'|'.join(probs + note)}")
