"""Sidecar W&B uploader for the ARS 50M extension (study "arx"; incident I-X5, owner approval 2026-11-28).

Purpose: mirror each run's metric files to W&B (project RL-experiments/pdc-study, the earlier studies' project) without
touching training. Fresh code: it does not import, copy or adapt src/pdc_mta, and it does not import atari_rescale.

Safety (no effect on running work):
- Run directories and the 10M milestone are opened READ-ONLY. Nothing is written, moved, locked or renamed there.
  All uploader state lives under <arx>/wandb_sync/ (outside <arx>/runs, which the recovery and retention code scan).
- Only records that can never be discarded are uploaded. Restore truncates metric logs back to the restored
  checkpoint and quarantines later evaluations (recovery.py). The cut is therefore at most the OLDER of a run's two
  newest COMPLETE checkpoint generations. It is also at most the newest evaluation point whose evaluation, and every
  earlier one, is DONE in both sticky modes. So each W&B row is final when sent.
- W&B step = env steps. One log call per distinct env step, in strictly increasing order. A pass killed mid-upload
  (preemption) re-sends from its saved state on the next pass. Measured 2026-11-28 20:57 (wandb 0.31.1, forge server,
  throwaway run, deleted): a resumed run that re-sends existing steps OVERWRITES those rows in place and creates no
  duplicate rows; run.step reads 0 after resume. Re-sent rows are final, so the overwrite writes identical values.

Sources per run (env_steps <= cut):
- eval/sticky{0.25,0.00}/*: per evaluation point: mean, std, median, min, max of the raw return, n, mean length.
  Continuations take points <= 10M from the read-only milestone (<ars>/runs/<id>/eval) and later points from arx.
- train/*: numeric scalars of metrics/train_diag.jsonl (lists skipped; nested dicts flattened with "/").
- episodes/*: behavior-policy training episodes in 250K-step windows: return_raw mean/max/count, length mean,
  best_so_far. Labelled as behavior-policy returns (analysis_plan.md §1).
- reward_stats/*, coverage/*: numeric leaves (first_reward_events -> reward_values_seen count).
Continuations' metric logs already include their 0-10M history (copied at migration, byte-identical prefix).
"""
import argparse
import fcntl
import glob
import json
import math
import os
import re
import statistics
import sys
import time

GEN_RE = re.compile(r"^gen-(\d{10})$")
EVAL_RE = re.compile(r"^eval-(\d{10})-sticky(0\.25|0\.00)\.jsonl$")
STICKY = ("0.25", "0.00")
EP_WINDOW = 250_000
MILESTONE_HORIZON = 10_000_000


def read_jsonl(path):
    """Complete, parseable lines only (a line being written has no newline yet and is skipped)."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r") as fh:
        for line in fh:
            if not line.endswith("\n"):
                break
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


def numeric_leaves(d, prefix, out, depth=0):
    for k, v in d.items():
        key = f"{prefix}/{k}"
        if isinstance(v, bool):
            out[key] = int(v)
        elif isinstance(v, (int, float)):
            out[key] = v              # NaN/inf kept as-is: a nonfinite value must stay visible, never dropped
        elif isinstance(v, dict) and depth < 3:
            numeric_leaves(v, key, out, depth + 1)
    return out


def run_finished(run_dir):
    """True when the trainer and evaluator both wrote their final markers (TRAIN_DONE and EVAL_DONE)."""
    return all(os.path.exists(os.path.join(run_dir, f)) for f in ("TRAIN_DONE", "EVAL_DONE"))


def checkpoint_cut(run_dir):
    """Older of the two newest COMPLETE generations (None if fewer than one complete generation). A finished run
    (TRAIN_DONE and EVAL_DONE) never restores again, so its newest COMPLETE generation is final and is the cut."""
    ck = os.path.join(run_dir, "ckpt")
    steps = []
    if os.path.isdir(ck):
        for name in os.listdir(ck):
            m = GEN_RE.match(name)
            if m and os.path.exists(os.path.join(ck, name, "COMPLETE")):
                steps.append(int(m.group(1)))
    steps.sort(reverse=True)
    if not steps:
        return None
    if run_finished(run_dir):
        return steps[0]
    return steps[1] if len(steps) > 1 else steps[0]


def eval_points_done(eval_dir):
    """{point: {sticky: path}} for points whose file has a .DONE marker."""
    pts = {}
    if not os.path.isdir(eval_dir):
        return pts
    for name in os.listdir(eval_dir):
        m = EVAL_RE.match(name)
        if m and os.path.exists(os.path.join(eval_dir, name + ".DONE")):
            pts.setdefault(int(m.group(1)), {})[m.group(2)] = os.path.join(eval_dir, name)
    return pts


def eval_sources(run_dir, milestone_dir, is_continuation):
    arx = eval_points_done(os.path.join(run_dir, "eval"))
    if not is_continuation:
        return arx
    ms = eval_points_done(os.path.join(milestone_dir, "eval")) if milestone_dir else {}
    merged = {p: v for p, v in ms.items() if p <= MILESTONE_HORIZON}
    merged.update({p: v for p, v in arx.items() if p > MILESTONE_HORIZON})
    return merged


def eval_cut(points, schedule):
    """Newest scheduled point P such that every scheduled point <= P is DONE in both sticky modes (None if none)."""
    cut = None
    for p in schedule:
        if p in points and all(s in points[p] for s in STICKY):
            cut = p
        else:
            break
    return cut


def eval_row(path, sticky):
    rows = read_jsonl(path)
    r = [float(x["return_raw"]) for x in rows]
    if not r:
        return {}
    pre = f"eval/sticky{sticky}"
    return {f"{pre}/return_mean": statistics.fmean(r), f"{pre}/return_std": statistics.pstdev(r),
            f"{pre}/return_median": statistics.median(r), f"{pre}/return_min": min(r), f"{pre}/return_max": max(r),
            f"{pre}/n": len(r), f"{pre}/length_mean": statistics.fmean(float(x["length"]) for x in rows)}


def collect(run_dir, milestone_dir, entry, schedule):
    """Return (cut, {env_step: merged row}) of all final records <= cut."""
    cont = entry.get("kind") == "continuation"
    cuts = [checkpoint_cut(run_dir), eval_cut(eval_sources(run_dir, milestone_dir, cont), schedule)]
    if any(c is None for c in cuts):
        return None, {}
    cut = min(cuts)
    rows = {}

    def add(step, d):
        if step <= cut and d:
            rows.setdefault(int(step), {}).update(d)

    for p, files in eval_sources(run_dir, milestone_dir, cont).items():
        for s in STICKY:
            if s in files:
                add(p, eval_row(files[s], s))
    met = os.path.join(run_dir, "metrics")
    for r in read_jsonl(os.path.join(met, "train_diag.jsonl")):
        if "env_steps" in r:
            add(r["env_steps"], numeric_leaves({k: v for k, v in r.items() if k != "env_steps"}, "train", {}))
    windows, best = {}, -math.inf
    for r in read_jsonl(os.path.join(met, "episodes.jsonl")):
        w = (int(r["env_steps"]) - 1) // EP_WINDOW + 1          # window (k-1)*250K < s <= k*250K, logged at k*250K
        windows.setdefault(w * EP_WINDOW, []).append(r)
    for end in sorted(windows):
        if end > cut:
            break
        eps = windows[end]
        ret = [float(e["return_raw"]) for e in eps]
        best = max(best, max(ret))
        add(end, {"episodes/return_raw_mean": statistics.fmean(ret), "episodes/return_raw_max": max(ret),
                  "episodes/count": len(ret), "episodes/length_mean": statistics.fmean(float(e["length"]) for e in eps),
                  "episodes/best_so_far": best})
    for r in read_jsonl(os.path.join(met, "reward_stats.jsonl")):
        if "env_steps" in r:
            d = {k: v for k, v in r.items() if k != "env_steps"}
            add(r["env_steps"], numeric_leaves(d, "reward_stats", {}))
    for r in read_jsonl(os.path.join(met, "coverage.jsonl")):
        if "env_steps" in r:
            d = {k: v for k, v in r.items() if k not in ("env_steps", "first_reward_events", "proxy")}
            out = numeric_leaves(d, "coverage", {})
            if isinstance(r.get("first_reward_events"), dict):
                out["coverage/reward_values_seen"] = len(r["first_reward_events"])
            add(r["env_steps"], out)
    return cut, rows


def code_commits(run_dir):
    return [s.get("git_commit") for s in read_jsonl(os.path.join(run_dir, "code_segments.jsonl"))]


class StateStore:
    def __init__(self, root):
        self.dir = os.path.join(root, "state")
        os.makedirs(self.dir, exist_ok=True)

    def load(self, run_id):
        p = os.path.join(self.dir, run_id + ".json")
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
        return {"next_step": 0, "logged_rows": 0, "dirty": False}

    def save(self, run_id, st):
        p = os.path.join(self.dir, run_id + ".json")
        tmp = p + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(st, fh, indent=1)
        os.replace(tmp, p)


def make_settings(wandb):
    """W&B settings; system-stats sampling off where the installed version supports it (the uploader's own CPU use
    is not run telemetry)."""
    base = dict(init_timeout=180, silent=True, console="off")
    try:
        return wandb.Settings(**base, x_disable_stats=True)
    except Exception:  # noqa: BLE001
        return wandb.Settings(**base)


def sync_run(wandb, entry, run_dir, milestone_dir, schedule, store, args, log=print):
    rid = entry["run_id"]
    st = store.load(rid)
    if st.get("dirty"):
        # An earlier pass ended after logging began (e.g. preemption). Re-sending is safe: W&B overwrites re-sent
        # steps in place (no duplicate rows), and the re-sent rows carry identical final values.
        log(f"{rid}: note: previous pass did not finish cleanly; resuming from W&B's current step")
    cut, rows = collect(run_dir, milestone_dir, entry, schedule)
    if cut is None:
        log(f"{rid}: nothing final yet")
        return "empty"
    todo = [s for s in sorted(rows) if s >= st["next_step"]]
    if not todo:
        log(f"{rid}: up to date (cut {cut})")
        return "current"
    if args.dry_run:
        log(f"{rid}: DRY RUN would log {len(todo)} rows, steps {todo[0]}..{todo[-1]} (cut {cut})")
        return "dry"
    cfg = {k: v for k, v in entry.items() if k != "config"}
    cfg.update({f"config/{k}": v for k, v in entry.get("config", {}).items()})
    cfg["code_commits"] = code_commits(run_dir)
    tags = [entry["method"], entry["arch"], entry["behavior"], entry["game"], f"s{entry['seed']}",
            f"phase{entry['phase']}", entry["kind"]]
    kw = dict(project=args.project, entity=args.entity, group=args.group, name=rid, id=args.id_prefix + rid,
              resume="allow", config=cfg, tags=tags, job_type=entry["kind"], dir=args.wandb_dir,
              settings=make_settings(wandb))
    run = wandb.init(**kw)
    st["dirty"] = True                       # set before the first log; cleared only after a clean finish
    store.save(rid, st)
    try:
        run.define_metric("env_steps")
        run.define_metric("*", step_metric="env_steps")
        start = max(st["next_step"], int(getattr(run, "step", 0) or 0))
        st["resume_step_seen"] = int(getattr(run, "step", 0) or 0)
        n = 0
        for s in todo:
            if s < start:
                continue
            run.log({**rows[s], "env_steps": s}, step=s)
            n += 1
        run.summary["sync/cut_env_steps"] = cut
        run.summary["sync/time"] = time.time()
        run.finish()
    except BaseException:
        log(f"{rid}: FAILED during upload; state left dirty")
        raise
    st.update(next_step=todo[-1] + 1, logged_rows=st["logged_rows"] + n, dirty=False, cut=cut, time=time.time(),
              url=getattr(run, "url", None))
    store.save(rid, st)
    log(f"{rid}: logged {n} rows, steps {todo[0]}..{todo[-1]} (cut {cut})")
    return "logged"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--arx", default=os.environ.get("ARX"))
    ap.add_argument("--ars", default=os.environ.get("ARS"))
    ap.add_argument("--phases", default="1", help="comma list of phases to sync (phase 2 only after its launch)")
    ap.add_argument("--runs", default="", help="comma list of run ids (default: all of the selected phases)")
    ap.add_argument("--project", default="pdc-study")
    ap.add_argument("--entity", default="RL-experiments")
    ap.add_argument("--group", default="arx")
    ap.add_argument("--id-prefix", default="arx-")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--loop-minutes", type=float, default=0, help="repeat every N minutes (0: one pass)")
    ap.add_argument("--max-hours", type=float, default=0, help="stop looping after this many hours")
    args = ap.parse_args(argv)
    root = os.path.join(args.arx, "wandb_sync")
    os.makedirs(root, exist_ok=True)
    args.wandb_dir = os.path.join(root, "wandb")
    os.makedirs(args.wandb_dir, exist_ok=True)
    lockf = open(os.path.join(root, "sync.lock"), "a+")
    try:
        fcntl.lockf(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another uploader holds wandb_sync/sync.lock; exiting")
        return 0
    with open(args.manifest) as fh:
        man = json.load(fh)
    schedule = sorted(int(p) for p in man["eval_points"])
    phases = {int(p) for p in args.phases.split(",") if p}
    want = {r for r in args.runs.split(",") if r}
    entries = [e for e in man["runs"] if e["phase"] in phases and (not want or e["run_id"] in want)]
    wandb = None
    if not args.dry_run:
        os.environ.setdefault("WANDB_SILENT", "true")
        import wandb as _wb
        wandb = _wb
    store = StateStore(root)
    t0 = time.time()
    while True:
        print(time.strftime("%Y-%m-%d %H:%M:%S %Z"), f"pass over {len(entries)} runs", flush=True)
        for e in entries:
            run_dir = os.path.join(args.arx, "runs", e["run_id"])
            if not os.path.isdir(run_dir):
                continue
            ms = os.path.join(args.ars, "runs", e["run_id"]) if args.ars else None
            try:
                sync_run(wandb, e, run_dir, ms, schedule, store, args)
            except Exception as ex:  # noqa: BLE001  (one run's failure must not stop the others)
                print(f"{e['run_id']}: ERROR {type(ex).__name__}: {str(ex)[:300]}", flush=True)
            sys.stdout.flush()
        if not args.loop_minutes or (args.max_hours and time.time() - t0 > args.max_hours * 3600):
            return 0
        time.sleep(args.loop_minutes * 60)


if __name__ == "__main__":
    sys.exit(main())
