"""Study-3 packing benchmark (brief dms-core item 8; project.md §11): K packed single-game learners on one GPU.

For each K: a fresh process runs the real trainer (train.Trainer, fused mode, study-3 settings: one game, batch 256,
utd 2, replay 100k, production diagnostics cadence) with learning_starts lowered (TEST setting) so that learning starts
early; it warms up for --warm joint steps (compilation included), then times --steps joint steps. Prints one JSON line
per K: joint steps/s per learner (each joint step advances every learner by one agent step), aggregate agent steps/s,
optimiser updates/s (all learners), peak GPU memory (jax memory_stats), host RSS. With --eval-first (default on),
the first K of the list also runs, after the timed window, one study-3 evaluation point (owner amendment A2: 10
episodes under sticky_on and 10 under sticky_off, eps 0.001, 27,000-step cap) and reports its wall time per condition.
The policy is the briefly trained one, so episode lengths (and wall time) differ from those of a trained agent.

  python scripts/study3/bench.py --net nature --anchor c51 --K 1,2,4,8
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def one(a) -> dict:
    sys.path[:0] = [os.path.join(REPO, "src"), REPO]
    from pdc_mta import config as C
    from pdc_mta import logging_utils as LU
    from pdc_mta import train as TR

    import jax

    K = a.one
    total = a.warm + a.steps
    ev = dict(eval_schedule="dms", eval_points_override=(total,), eval_conditions=("sticky_on", "sticky_off"),
              eval_games=10, eval_max_steps=27_000) if a.with_eval else \
        dict(eval_every=10 ** 9, eval_games=1, eval_max_steps=10)
    cfg = C.Config(anchor=a.anchor, net=a.net, conv_impl=a.conv_impl, games=(a.game,), n_tasks=1, per_game=256,
                   steps=total, learning_starts=a.learning_starts, log_every=a.warm, probe_windows=8, **ev)
    assert a.steps % a.warm == 0, "--steps must be a multiple of --warm (bin boundaries)"
    with tempfile.TemporaryDirectory() as tmp:
        tr = TR.Trainer(cfg, list(range(1, K + 1)), out=tmp, wandb_mode="disabled", max_gpu_used_gb=None)
        r = tr.run()
        curve = [json.loads(x) for x in open(os.path.join(tmp, tr.runs[0].tag, "curve.jsonl"))]
        evals = [json.loads(x) for x in open(os.path.join(tmp, tr.runs[0].tag, "eval.jsonl"))]
    timed = [c for c in curve if c["t0"] >= a.warm]
    n = sum(c["step"] - c["t0"] for c in timed)
    secs = sum((c["step"] - c["t0"]) / c["sps"] for c in timed)
    sps = n / secs
    gpu = LU.gpu_mem_gb()
    return dict(net=a.net, anchor=a.anchor, conv_impl=a.conv_impl, K=K, game=a.game,
                device=jax.devices()[0].device_kind, timed_steps=n, timed_seconds=round(secs, 2),
                steps_per_s_per_learner=round(sps, 2), agent_steps_per_s_aggregate=round(K * sps, 2),
                updates_per_s=round(K * cfg.utd * sps, 1), peak_gpu_gb=gpu.get("peak"), gpu_in_use_gb=gpu.get("in_use"),
                host_rss_gb=round(LU.host_rss_gb(), 3), host_peak_gb=round(LU.host_peak_gb(), 3),
                hours_per_1p25M=round(1_250_000 / sps / 3600, 1), status=r["status"],
                env_s_per_step=timed[-1]["time"]["env"], wait_s_per_step=timed[-1]["time"]["wait"],
                eval_per_condition=({e["condition"]: dict(seconds=e["seconds"], mean_length=sum(e["length"][0]) / 10,
                                                          truncated=sum(e["truncated"][0]), mean_score=e["mean"][0])
                                     for e in evals} if a.with_eval else None))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--net", default="impala", choices=("impala", "nature"))
    p.add_argument("--anchor", default="c51", choices=("hl", "c51", "pdc_hl_c51"))
    p.add_argument("--K", default="1", help="comma list of learners per GPU")
    p.add_argument("--game", default="Breakout")
    p.add_argument("--conv-impl", default="lax", choices=("lax", "patch"))
    p.add_argument("--warm", type=int, default=1000, help="warm-up joint steps (compilation)")
    p.add_argument("--steps", type=int, default=1000, help="timed joint steps (a multiple of --warm)")
    p.add_argument("--learning-starts", type=int, default=200, help="TEST setting: start learning early")
    p.add_argument("--no-eval-first", action="store_true", help="skip the evaluation timing for the first K")
    p.add_argument("--one", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--with-eval", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one is not None:
        print("BENCH " + json.dumps(one(a)), flush=True)
        return
    for j, K in enumerate([int(x) for x in a.K.split(",")]):
        cmd = [sys.executable, os.path.abspath(__file__), "--one", str(K)] + [
            x for kv in (("--net", a.net), ("--anchor", a.anchor), ("--game", a.game), ("--conv-impl", a.conv_impl),
                         ("--warm", a.warm), ("--steps", a.steps), ("--learning-starts", a.learning_starts))
            for x in (kv[0], str(kv[1]))] + (["--with-eval"] if j == 0 and not a.no_eval_first else [])
        pr = subprocess.run(cmd, capture_output=True, text=True)
        lines = [x[6:] for x in pr.stdout.splitlines() if x.startswith("BENCH ")]
        if pr.returncode != 0 or not lines:
            print(json.dumps(dict(net=a.net, anchor=a.anchor, K=K, error=(pr.stdout + pr.stderr)[-1500:])), flush=True)
        else:
            print(lines[0], flush=True)


if __name__ == "__main__":
    main()
