"""Reader of harvested Phase 2 run folders (`results/<expid>/s<seed>-lr<lr>/`; train.py writes them).

Each folder holds `config.json` (cfg, seed, lr), `summary.json` (written at each evaluation point and at the end),
`eval.jsonl`, `curve.jsonl` and `episodes.jsonl`. Folders are found as `scripts/study2/select_lr.py` finds them: each
glob match is a run folder, or holds run folders `s*-lr*`.

Rules:
- A run is finished only if summary.status == "done" and summary.step >= summary.steps_target. Any other run is
  PARTIAL: it is kept, and every table that uses it says so.
- Restart dedupe (DECISIONS 2026-11-20 04:33): an older commit appended a restarted attempt to the old lines. Keep only
  the rows after the last step reset. In curve.jsonl and eval.jsonl the step strictly increases within one attempt,
  so a reset is a row whose step is <= the step before it. In episodes.jsonl several games can end at the same step,
  so a reset is a row whose step (field 0) is < the step before it. The rows dropped per file are counted.
- HNS is recomputed from the raw scores with `pdc_mta.atari_refs` (evaluation: mean of the per-episode `score` list;
  training: summary `train_score`) and checked against the stored values.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import math
import os

import numpy as np

from .. import atari_refs

CENTRE = dict(m=101, M=200, L=8, sigma_per_bin=0.75)   # project.md §6.5 centre values other than lr
PDC_ANCHORS = ("pdc_hl_c51", "pdc_mse_qr")             # config.py PDC_ANCHORS
ANCHOR_ORDER = ("hl", "c51", "qr", "c51_precond", "pdc_hl_c51", "pdc_mse_qr")  # config.py ANCHORS


def nan_list(xs) -> np.ndarray:
    """A JSON list with None for NaN -> float array."""
    return np.array([np.nan if v is None else float(v) for v in xs], np.float64)


def read_jsonl(path: str) -> tuple:
    """Rows of a JSON-lines file and the number of lines that do not parse (a harvest can cut the last line)."""
    rows, bad = [], 0
    if not os.path.exists(path):
        return rows, 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def dedupe_restarts(rows: list, key, strict: bool) -> tuple:
    """Keep the rows after the last step reset. key(row) -> step. strict=True: a reset is step <= previous step
    (files whose step strictly increases within an attempt); strict=False: step < previous step.
    Returns (kept rows, number dropped)."""
    last = 0
    for i in range(1, len(rows)):
        a, b = key(rows[i - 1]), key(rows[i])
        if (b <= a) if strict else (b < a):
            last = i
    return rows[last:], last


@dataclasses.dataclass
class Run:
    path: str                  # folder on disk (never written to an output: it can hold a user name)
    expid: str
    tag: str                   # s<seed>-lr<lr>
    anchor: str
    seed: int
    lr: float
    setting: str               # "centre" or the non-centre values (e.g. "m51")
    cfg: dict
    games: list
    summary: dict | None
    status: str | None
    step: int | None
    steps_target: int
    finished: bool
    curve: list
    evals: list                # every eval.jsonl row (kind "eval" and "horizon")
    episodes: list
    dropped: dict              # file -> rows dropped by the restart dedupe
    bad_lines: dict            # file -> lines that did not parse
    notes: list

    @property
    def label(self) -> str:
        return f"{self.expid}/{self.tag}"

    @property
    def is_pdc(self) -> bool:
        return self.anchor in PDC_ANCHORS

    def eval_records(self) -> list:
        return [r for r in self.evals if r.get("kind") == "eval"]

    def final_eval(self) -> tuple:
        """(record, at_target): the evaluation at step == steps_target; else the last evaluation (at_target False);
        else (None, False)."""
        ev = self.eval_records()
        at = [r for r in ev if int(r.get("step", -1)) == self.steps_target]
        if at:
            return at[-1], True
        return (ev[-1], False) if ev else (None, False)

    def eval_hns(self, rec: dict) -> np.ndarray:
        """Per-game HNS of an evaluation record, from its raw scores."""
        return hns_vector(self.games, raw_eval_means(rec))

    def train_hns(self) -> np.ndarray | None:
        """Per-game HNS of the training score (summary train_score: mean raw score of the games that ended in the
        last 10 % of steps reached, logging_utils.training_scores)."""
        if not self.summary or self.summary.get("train_score") is None:
            return None
        return hns_vector(self.games, nan_list(self.summary["train_score"]))

    @property
    def partial(self) -> bool:
        return not self.finished


def raw_eval_means(rec: dict) -> np.ndarray:
    """Per-game mean raw evaluation score: mean of the `score` list (per-episode scores), else `mean`."""
    if rec.get("score") is not None:
        out = []
        for xs in rec["score"]:
            a = nan_list(xs)
            a = a[np.isfinite(a)]
            out.append(float(a.mean()) if a.size else float("nan"))
        return np.array(out)
    return nan_list(rec.get("mean") or [])


def hns_vector(games, raw) -> np.ndarray:
    raw = np.asarray(raw, np.float64)
    return np.array([atari_refs.hns(g, x) if np.isfinite(x) else np.nan for g, x in zip(games, raw)])


def _setting(cfg: dict) -> str:
    diff = [f"{k}{cfg[k]:g}" for k, v in CENTRE.items() if k in cfg and float(cfg[k]) != float(v)]
    return "+".join(diff) if diff else "centre"


def load_run(path: str) -> Run:
    """Load one run folder (it must hold config.json)."""
    path = os.path.normpath(path)
    with open(os.path.join(path, "config.json")) as f:
        conf = json.load(f)
    cfg = conf.get("cfg", conf)
    notes = []
    summary = None
    sp = os.path.join(path, "summary.json")
    if os.path.exists(sp):
        try:
            with open(sp) as f:
                summary = json.load(f)
        except json.JSONDecodeError:
            notes.append("summary.json does not parse")
    games = list((summary or {}).get("games") or cfg.get("games") or atari_refs.GAMES)
    if tuple(games) != tuple(atari_refs.GAMES):
        notes.append("game order differs from atari_refs.GAMES")
    steps_target = int((summary or {}).get("steps_target") or cfg.get("steps"))
    status = (summary or {}).get("status")
    step = (summary or {}).get("step")
    finished = status == "done" and step is not None and int(step) >= steps_target

    curve, bc = read_jsonl(os.path.join(path, "curve.jsonl"))
    evals, be = read_jsonl(os.path.join(path, "eval.jsonl"))
    episodes, bp = read_jsonl(os.path.join(path, "episodes.jsonl"))
    curve, dc = dedupe_restarts(curve, lambda r: r.get("step", 0), strict=True)
    evals, de = dedupe_restarts(evals, lambda r: r.get("step", 0), strict=True)
    episodes, dp = dedupe_restarts(episodes, lambda r: r[0], strict=False)
    if summary is None:
        notes.append("no summary.json (no evaluation point reached yet)")
    if bc or be or bp:
        notes.append(f"unparsed lines curve/eval/episodes: {bc}/{be}/{bp}")
    seed = conf.get("seed", cfg.get("seed"))
    lr = float(conf.get("lr", cfg.get("lr")))
    expid = conf.get("expid") or os.path.basename(os.path.dirname(path))
    return Run(path=path, expid=expid, tag=os.path.basename(path), anchor=cfg.get("anchor"),
               seed=int(seed) if seed is not None else -1, lr=lr, setting=_setting(cfg), cfg=cfg, games=games,
               summary=summary, status=status, step=None if step is None else int(step), steps_target=steps_target,
               finished=bool(finished), curve=curve, evals=evals, episodes=episodes,
               dropped={"curve.jsonl": dc, "eval.jsonl": de, "episodes.jsonl": dp},
               bad_lines={"curve.jsonl": bc, "eval.jsonl": be, "episodes.jsonl": bp}, notes=notes)


def find_runs(patterns) -> list:
    """Every run folder under the glob patterns (sorted, without duplicates)."""
    seen, out = set(), []
    for pat in patterns or []:
        for d in sorted(glob.glob(pat)):
            subs = sorted(glob.glob(os.path.join(d, "s*-lr*"))) or [d]
            for sub in subs:
                key = os.path.realpath(sub)
                if key in seen or not os.path.exists(os.path.join(sub, "config.json")):
                    continue
                seen.add(key)
                out.append(load_run(sub))
    return out


def anchor_key(a: str) -> tuple:
    return (ANCHOR_ORDER.index(a), a) if a in ANCHOR_ORDER else (len(ANCHOR_ORDER), str(a))


def hns_check(run: Run) -> dict:
    """Largest |recomputed - stored| HNS over games: evaluation records (`hns`) and training (`train_hns`).
    The stored values are rounded to 5 significant digits, so differences up to ~1e-4 relative are rounding."""
    worst_eval, worst_train = 0.0, 0.0
    for rec in run.eval_records():
        if rec.get("hns") is None:
            continue
        a = run.eval_hns(rec)
        b = nan_list(rec["hns"])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            worst_eval = max(worst_eval, float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok])))))
    th = run.train_hns()
    if th is not None and run.summary.get("train_hns") is not None:
        b = nan_list(run.summary["train_hns"])
        ok = np.isfinite(th) & np.isfinite(b)
        if ok.any():
            worst_train = max(worst_train, float(np.max(np.abs(th[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok])))))
    return dict(eval=worst_eval, train=worst_train, ok=bool(worst_eval <= 1e-4 and worst_train <= 1e-4))


def finite_or_none(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None
