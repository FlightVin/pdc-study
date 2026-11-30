"""Dopamine-matched training metric (owner comparison instruction 2026-11-30): mean raw return of the training episodes
that ended in the last Dopamine iteration, i.e. env steps in (49,750,000, 50,000,000] = the last 1M frames. Training
episodes use epsilon 0.01 (and, for upper-tail runs, the upper-tail behavior). Standard library only; read-only.

Usage (compute node): python -I train_last_iteration.py --manifest run_manifest.json --runs RUNS --out FILE.csv
"""
import argparse, csv, json, os, statistics

LO, HI = 49_750_000, 50_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for r in json.load(open(a.manifest))["runs"]:
        if r["phase"] != 1:
            continue
        d = os.path.join(a.runs, r["run_id"])
        done = os.path.exists(os.path.join(d, "TRAIN_DONE"))
        rets = []
        if done:
            with open(os.path.join(d, "metrics", "episodes.jsonl")) as f:
                for line in f:
                    if not line.endswith("\n"):
                        continue
                    e = json.loads(line)
                    if LO < e["env_steps"] <= HI:
                        rets.append(e["return_raw"])
        rows.append(dict(run_id=r["run_id"], game=r["game"], method=r["method"], arch=r["arch"], behavior=r["behavior"],
                         seed=r["seed"], train_done=done, n_episodes=len(rets),
                         mean_train_return_last_iter=statistics.fmean(rets) if rets else None))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("runs", len(rows), "done", sum(r["train_done"] for r in rows), "min episodes", min((r["n_episodes"] for r in rows if r["train_done"]), default=None))


if __name__ == "__main__":
    main()
