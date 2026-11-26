"""Logging of Phase 2 runs (mta-spec §5–§6; project.md §6.8): compact files, W&B, and the numeric summaries.

Files under `--out` (= $AE_RESULTS in jobs), one directory per run (`<out>/<tag>/`), together well under 1.5 MB:
    config.json      full configuration, commit, seeds, W&B id/mode
    curve.jsonl      one line per bin of `log_every` joint steps (training returns of games ended in the bin, Gbar,
                     losses, throughput, memory)
    episodes.jsonl   one line per completed training game: [step, task, raw return, length, "over" | "trunc"]
    eval.jsonl       one line per evaluation point (scores, value bias, horizon check, task embedding, counters)
    eval_episodes.jsonl  one line per evaluation episode (study 3, project.md §13): seeds, score, length, termination
    diag_update.jsonl    per evaluation point: parameter change over the first training step after it, per module
    summary.json     training score (mean raw score of games that ended in the last 10 % of steps), HNS, IQM
The files are appended and flushed at every write, so a harvest of a running or preempted job brings a partial run
home. W&B is the permanent record; it never receives the key from this code (environment or ~/.netrc only).
"""
from __future__ import annotations

import json
import math
import os
import resource
import time

import numpy as np


# ----------------------------------------------------------------------------------------------- numbers
def rnd(x, sig: int = 5):
    """JSON-friendly rounding to `sig` significant digits (None for NaN/inf)."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return float(f"{x:.{sig}g}")


def rnd_list(xs, sig: int = 5):
    return [rnd(x, sig) for x in np.asarray(xs, np.float64).ravel()]


def ks_uniform(u: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of samples u (in [0, 1]) from Uniform(0, 1); NaN for an empty sample."""
    u = np.sort(np.asarray(u, np.float64).ravel())
    n = u.size
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def iqm(x) -> float:
    """Interquartile mean: mean of the middle 50 % (scipy.stats.trim_mean with 25 % cut at each end)."""
    from scipy.stats import trim_mean

    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(trim_mean(x, 0.25)) if x.size else float("nan")


def discounted_rtg(r: np.ndarray, d: np.ndarray, gamma: float) -> np.ndarray:
    """Discounted return-to-go inside segments: G_t = r_t + gamma (1 - d_t) G_{t+1}; G after the last step is 0."""
    r = np.asarray(r, np.float64)
    d = np.asarray(d, bool)
    G = np.zeros_like(r)
    acc = 0.0
    for t in range(r.size - 1, -1, -1):
        acc = r[t] + (0.0 if d[t] else gamma * acc)
        G[t] = acc
    return G


def segment_gbar(raw_rewards, gamma: float) -> float:
    """max_t |discounted return-to-go| of one completed segment, raw rewards, no bootstrap at its end (mta-spec §3)."""
    r = np.asarray(raw_rewards, np.float64)
    if r.size == 0:
        return 0.0
    return float(np.max(np.abs(discounted_rtg(r, np.zeros(r.size, bool), gamma))))


def value_bias(traj: list, gbar: np.ndarray, gamma: float, reward_scale: float, gbar_floor: float,
               n_tasks: int, trunc_margin: int | None = None) -> dict:
    """Per-task value bias from evaluation games (mta-spec §6; project.md §6.8), in normalised units.

    For each state of an eval game: bias = Q(s_t, a_t) - G_t, with G_t the realised discounted return-to-go of the
    same policy with the current normalisation r~ = r * 8 / max(Gbar, gbar_floor), inside the segment (it ends at d = 1:
    life loss or game over, as the bootstrapping targets do). In a game ended by the step cap the tail is not
    observed: states within `trunc_margin` steps (gamma^margin <= 0.01) of the cap are left out.
    Returns {"bias", "q", "G", "n"} lists over tasks (NaN where no state).
    """
    # SPEC-QUESTION: the realised return stops at d = 1 (life loss too), matching what Q estimates with
    # terminal-on-life-loss targets; the truncation margin (gamma^459 = 0.01) is a choice, not from the spec.
    if trunc_margin is None:
        trunc_margin = int(math.ceil(math.log(0.01) / math.log(gamma)))
    sums = np.zeros((n_tasks, 3))
    cnt = np.zeros(n_tasks, np.int64)
    for tr in traj:
        g = tr["task"]
        scale = reward_scale / max(float(gbar[g]), gbar_floor)
        G = discounted_rtg(np.asarray(tr["r"], np.float64) * scale, tr["d"], gamma)
        q = np.asarray(tr["q"], np.float64)
        keep = np.ones(q.size, bool)
        if tr.get("truncated"):
            last_d = np.nonzero(tr["d"])[0]
            seg_start = int(last_d[-1]) + 1 if last_d.size else 0
            # states of the final (truncated) segment within the margin of the cap
            idx = np.arange(q.size)
            keep &= ~((idx >= seg_start) & (idx >= q.size - trunc_margin))
        sums[g, 0] += np.sum(q[keep] - G[keep])
        sums[g, 1] += np.sum(q[keep])
        sums[g, 2] += np.sum(G[keep])
        cnt[g] += int(keep.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        m = sums / cnt[:, None]
    return dict(bias=rnd_list(m[:, 0]), q=rnd_list(m[:, 1]), G=rnd_list(m[:, 2]), n=cnt.tolist())


def training_scores(episodes: list, steps: int, n_tasks: int, frac: float = 0.1) -> dict:
    """Mean raw score of training games that ended in the last `frac` of steps, per task (mta-spec §5).

    episodes: [(step_end, task, return, length, how)]. A task with no game ending in the window uses its last
    completed game (flagged in "fallback"); NaN if it never completed a game.
    """
    start = steps * (1.0 - frac)
    out, n, fb = [], [], []
    for g in range(n_tasks):
        e = [(s, ret) for (s, t, ret, _, _) in episodes if t == g]
        w = [ret for (s, ret) in e if s >= start]
        if w:
            out.append(float(np.mean(w)))
            n.append(len(w))
            fb.append(False)
        elif e:
            out.append(float(e[-1][1]))
            n.append(1)
            fb.append(True)
        else:
            out.append(float("nan"))
            n.append(0)
            fb.append(True)
    return dict(score=out, n=n, fallback=fb)


def hns_list(games, scores):
    """HNS per game via atari_refs.hns (learning-core module); None if that module is unavailable."""
    try:
        from . import atari_refs
    except Exception:  # noqa: BLE001
        return None
    return [float(atari_refs.hns(g, s)) if np.isfinite(s) else float("nan") for g, s in zip(games, scores)]


# ----------------------------------------------------------------------------------------------- memory
def host_rss_gb() -> float:
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:  # noqa: BLE001
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def host_peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux: KiB


def gpu_mem_gb() -> dict:
    try:
        import jax

        st = jax.devices()[0].memory_stats() or {}
        return dict(in_use=rnd(st.get("bytes_in_use", 0) / 1e9, 4), peak=rnd(st.get("peak_bytes_in_use", 0) / 1e9, 4),
                    limit=rnd(st.get("bytes_limit", 0) / 1e9, 4))
    except Exception:  # noqa: BLE001
        return {}


def nvidia_smi_used_gb() -> float | None:
    """Memory in use on the allocated GPU (first entry of CUDA_VISIBLE_DEVICES, else index 0), via nvidia-smi."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception:  # noqa: BLE001
        return None
    rows = [r.split(",") for r in out.strip().splitlines() if r.strip()]
    used = {int(i): float(m) for i, m in rows}
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = cvd.split(",")[0].strip() if cvd else ""
    idx = int(first) if first.isdigit() and int(first) in used else min(used)
    return used[idx] / 1024.0


# ----------------------------------------------------------------------------------------------- files
class RunFiles:
    """Append-only JSON-lines files of one run, flushed on every write."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._fh = {}
        self.last_write = time.time()

    def path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def append(self, name: str, obj) -> None:
        fh = self._fh.get(name)
        if fh is None:
            fh = self._fh[name] = open(self.path(name), "a")
        fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
        fh.flush()
        self.last_write = time.time()

    def write_json(self, name: str, obj) -> None:
        tmp = self.path(name) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, self.path(name))
        self.last_write = time.time()

    def total_bytes(self) -> int:
        tot = 0
        for dp, _, fs in os.walk(self.root):
            tot += sum(os.path.getsize(os.path.join(dp, f)) for f in fs)
        return tot

    def truncate_after_step(self, step: int, evals_done=None) -> None:
        """On resume: drop curve/episode/eval lines written after the checkpoint step (they will be rewritten).

        evals_done (set of (evaluation step, condition label) pairs complete in the checkpoint, label "" without
        conditions; or None): evaluation lines (eval.jsonl lines of kind "eval", eval_episodes.jsonl) of an evaluation
        that the checkpoint does not record as complete are also dropped, because the resumed run redoes exactly that
        evaluation (project.md §12-§13, owner amendment A2: no duplicate evaluation records). Dropped evaluation
        lines are kept in `<name>.discarded` (the failed attempt is preserved). Lines with source "backfill" (written
        by the milestone backfill, not by the run) are always kept.
        """
        done = None if evals_done is None else {(int(p), str(c)) for p, c in evals_done}
        for name, key in (("curve.jsonl", "step"), ("episodes.jsonl", 0), ("eval.jsonl", "step"),
                          ("eval_episodes.jsonl", "eval_step"), ("diag_update.jsonl", "step")):
            p = self.path(name)
            if not os.path.exists(p):
                continue
            keep, drop = [], []
            with open(p) as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    s = obj[key] if isinstance(key, int) else obj.get(key, 0)
                    line = line if line.endswith("\n") else line + "\n"
                    if isinstance(obj, dict) and obj.get("source") == "backfill":
                        keep.append(line)
                        continue
                    is_eval = name == "eval_episodes.jsonl" or (name == "eval.jsonl" and obj.get("kind") == "eval")
                    complete = (not is_eval or done is None
                                or (s, str(obj.get("condition") or "")) in done)
                    if s <= step and complete:
                        keep.append(line)
                    elif is_eval:
                        drop.append(line)
            with open(p, "w") as f:
                f.writelines(keep)
            if drop:
                with open(p + ".discarded", "a") as f:
                    f.writelines(drop)

    def close(self):
        for fh in self._fh.values():
            fh.close()
        self._fh = {}


# ----------------------------------------------------------------------------------------------- W&B
class WandbRun:
    """One W&B run with the offline fallback of project.md §6.8. mode: "online" | "offline" | "disabled"."""

    def __init__(self, mode: str, project: str, group: str, name: str, config: dict, run_id: str, wb_dir: str,
                 log=print):
        self.run = None
        self.mode = mode
        self.log = log
        if mode == "disabled":
            return
        os.environ.setdefault("WANDB_SILENT", "true")
        os.makedirs(wb_dir, exist_ok=True)
        try:
            import wandb
        except Exception as e:  # noqa: BLE001
            log(f"W&B: import failed ({type(e).__name__}); logging to files only")
            self.mode = "disabled"
            return
        kw = dict(project=project, group=group, name=name, config=config, id=run_id, resume="allow", dir=wb_dir,
                  reinit="create_new")
        try:
            self.run = wandb.init(mode=mode, settings=wandb.Settings(init_timeout=180, silent=True), **kw)
        except Exception as e:  # noqa: BLE001
            if mode != "online":
                log(f"W&B: init failed in mode {mode} ({type(e).__name__}); logging to files only")
                self.mode = "disabled"
                return
            log(f"W&B: online init failed ({type(e).__name__}); WANDB_MODE=offline, sync later with `wandb sync`")
            os.environ["WANDB_MODE"] = "offline"
            self.mode = "offline"
            try:
                self.run = wandb.init(mode="offline", settings=wandb.Settings(silent=True), **kw)
            except Exception as e2:  # noqa: BLE001
                log(f"W&B: offline init failed too ({type(e2).__name__}); logging to files only")
                self.mode = "disabled"

    def log_metrics(self, metrics: dict, step: int) -> None:
        if self.run is None:
            return
        try:
            self.run.log({k: v for k, v in metrics.items() if v is not None}, step=int(step))
        except Exception as e:  # noqa: BLE001
            self.log(f"W&B: log failed ({type(e).__name__}); continuing")

    def log_table(self, key: str, columns, rows, step: int) -> None:
        if self.run is None:
            return
        try:
            import wandb

            self.run.log({key: wandb.Table(columns=list(columns), data=[list(r) for r in rows])}, step=int(step))
        except Exception as e:  # noqa: BLE001
            self.log(f"W&B: table log failed ({type(e).__name__}); continuing")

    def finish(self, exit_code: int = 0) -> None:
        if self.run is None:
            return
        try:
            self.run.finish(exit_code=exit_code)
        except Exception as e:  # noqa: BLE001
            self.log(f"W&B: finish failed ({type(e).__name__})")
        self.run = None
