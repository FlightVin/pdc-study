"""Trace check of an interim report against the result files. Independent of analysis/analyze.py (no import).

Usage: python trace_check.py <results_root> <report.md> [--show N]
1. Recomputes from results/*/*/curves.json (status "complete" only): coverage, per-game per-arm mean HNS and eval
   means, paired factor differences per game, the multi-game IQM (scipy trim_mean 0.25 over all runs of the
   complete games), F4 bias, the manipulation eval means.
2. Extracts every number in the report's main text with its context (game from the line or the heading above; arm from the
   table row or the line) and matches it only against recomputed values with the same game and arm tags, at the printed
   precision. Each listed number must then be traced by hand (date, count, a FINDINGS entry, or a probe file).
3. Checks the report form: figures referenced exist, one caption per figure, <= 8 figures, prose words <= 1200.
"""
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.stats import trim_mean

RANDOM = {"Breakout": 1.7, "Qbert": 163.9, "Seaquest": 68.4, "Asterix": 210.0}
HUMAN = {"Breakout": 30.5, "Qbert": 13455.0, "Seaquest": 42054.7, "Asterix": 8503.3}  # was 7127.7 (Alien), fixed 2026-11-18
ARMS = ["mse", "twohot", "hlgauss", "c51", "qr"] + [f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg")
                                                   for l in ("c51", "qr") for a in ("base", "rand")]
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]


def hns(g, x):
    return (x - RANDOM[g]) / (HUMAN[g] - RANDOM[g])


def runs(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "curves.json"))):
        r = json.load(open(f))
        m = r["meta"]
        if m["game"] not in GAMES or m.get("algo", "dqn") not in ("dqn", "passenger") or r["status"] != "complete":
            continue
        ev = r.get("eval") or {}
        for c in r["curves"]:
            row = dict(algo=m.get("algo", "dqn"), game=m["game"], arm=c["arm"], seed=c["seed"],
                       cond=(m.get("stack", 4), m["sticky"]), s=c["score_last10"])
            for mode, L in ev.items():
                for e in L:
                    if (e["arm"], e["seed"]) == (c["arm"], c["seed"]):
                        row[mode] = e["eval_mean"]
                        if e.get("f4"):
                            row["f4_" + mode] = e["f4"][0]["bias"]
            out.append(row)
    return out


def recompute(R):
    """Returns tagged values (value, game, arm, kind) and summary lines. game '*' = multi-game; arm None = not arm-specific."""
    vals, lines = [], []
    def add(v, g, a, k):
        vals.extend((float(x), g, a, k) for x in (v if isinstance(v, list) else [v]))
    std = [r for r in R if r["cond"] == (4, 0.25)]
    for algo in ("dqn", "passenger"):
        A = [r for r in std if r["algo"] == algo]
        emode = "greedy" if algo == "dqn" else "sde"
        for g in GAMES:
            G = [r for r in A if r["game"] == g]
            if not G:
                continue
            lines.append(f"coverage {algo} {g}: {len(G)} complete runs, seeds {sorted({r['seed'] for r in G})}")
            for a in ARMS:
                X = [r for r in G if r["arm"] == a]
                if X:
                    add(np.mean([hns(g, r["s"]) for r in X]), g, a, f"{algo} hns")
                    add(np.mean([r["s"] for r in X]), g, a, f"{algo} score")
                    add([r["s"] for r in X], g, a, f"{algo} score/seed")
                    add([hns(g, r["s"]) for r in X], g, a, f"{algo} hns/seed")
                    for mode in ("greedy", "sde", "ode", "bo8"):
                        e = [r[mode] for r in X if mode in r]
                        if e:
                            add(np.mean(e), g, a, f"{algo} eval {mode}"); add(e, g, a, f"{algo} eval {mode}/seed")
                    add([r["f4_" + emode] for r in X if "f4_" + emode in r], g, a, f"{algo} f4")
            seeds = sorted({r["seed"] for r in G})
            def d(lo, hi):
                o = []
                for s in seeds:
                    x0 = [r["s"] for r in G if (r["arm"], r["seed"]) == (lo, s)]
                    x1 = [r["s"] for r in G if (r["arm"], r["seed"]) == (hi, s)]
                    if x0 and x1:
                        o.append(hns(g, x1[0]) - hns(g, x0[0]))
                return o
            fac = {"base": [v for l in ("c51", "qr") for a in ("base", "rand") for v in d(f"pdc-mse-{l}-{a}", f"pdc-hlg-{l}-{a}")],
                   "level": [v for b in ("mse", "hlg") for a in ("base", "rand") for v in d(f"pdc-{b}-c51-{a}", f"pdc-{b}-qr-{a}")],
                   "head": [v for b in ("mse", "hlg") for l in ("c51", "qr") for v in d(f"pdc-{b}-{l}-base", f"pdc-{b}-{l}-rand")],
                   "lev-mse": [v for l in ("c51", "qr") for v in d("mse", f"pdc-mse-{l}-base")],
                   "lev-hlg": [v for l in ("c51", "qr") for v in d("hlgauss", f"pdc-hlg-{l}-base")]}
            for k, v in fac.items():
                if v:
                    add(np.mean(v), g, None, f"{algo} factor {k}"); add([len(v), sum(x > 0 for x in v)], g, None, f"{algo} factor {k} count")
                    lines.append(f"factor {algo} {g} {k}: mean {np.mean(v):+.3f}, {sum(x > 0 for x in v)}/{len(v)} > 0")
        full = [g for g in GAMES if all(any((r["game"], r["arm"], r["seed"]) == (g, a, s) for r in A)
                                        for a in ARMS for s in (0, 1, 2))]
        if len(full) >= 2:
            for a in ARMS:
                x = [hns(r["game"], r["s"]) for r in A if r["arm"] == a and r["game"] in full]
                add(trim_mean(x, 0.25), "*", a, f"{algo} IQM")
                lines.append(f"IQM {algo} {'+'.join(full)} {a}: {trim_mean(x, 0.25):.3f} (n={len(x)})")
    from scipy.stats import spearmanr
    for g in GAMES:                                       # Step 3: actor read vs critic greedy, across arms
        P = [r for r in std if r["algo"] == "passenger" and r["game"] == g]
        m = {a: (np.mean([r["sde"] for r in P if r["arm"] == a and "sde" in r] or [np.nan]),
                 np.mean([r["greedy"] for r in P if r["arm"] == a and "greedy" in r] or [np.nan])) for a in ARMS}
        m = {a: v for a, v in m.items() if not np.isnan(v).any()}
        if len(m) >= 3:
            sd, gr = np.array([v[0] for v in m.values()]), np.array([v[1] for v in m.values()])
            add([np.mean(sd - gr), spearmanr(sd, gr)[0]], g, None, "passenger sde-greedy diff, rho")
            lines.append(f"S3 {g}: sde - greedy {np.mean(sd - gr):+.1f}, rho {spearmanr(sd, gr)[0]:.2f} ({len(m)} arms)")
    for g in GAMES:                                       # hlgauss - mse eval gap per observability condition
        for cond in ((4, 0.25), (1, 0.25), (4, 0.0)):
            e = {a: [r["greedy"] for r in R if r["algo"] == "dqn" and r["game"] == g and r["cond"] == cond
                     and r["arm"] == a and "greedy" in r] for a in ("hlgauss", "mse")}
            if all(e.values()):
                add(np.mean(e["hlgauss"]) - np.mean(e["mse"]), g, None, f"gap hlgauss-mse k{cond[0]} st{cond[1]}")
                lines.append(f"gap {g} k{cond[0]} st{cond[1]}: hlgauss - mse eval {np.mean(e['hlgauss']) - np.mean(e['mse']):.1f}")
    for g in GAMES:                                       # manipulation: other conditions, dqn
        for cond in ((1, 0.25), (4, 0.0)):
            for a in ARMS:
                e = [r["greedy"] for r in R if r["algo"] == "dqn" and r["game"] == g and r["cond"] == cond
                     and r["arm"] == a and "greedy" in r]
                if e:
                    add(np.mean(e), g, a, f"manip k{cond[0]} st{cond[1]}"); add(e, g, a, f"manip k{cond[0]} st{cond[1]}/seed")
                    lines.append(f"manip {g} k{cond[0]} st{cond[1]} {a}: eval {np.mean(e):.1f} (n={len(e)})")
    return vals, lines


ARM_RE = re.compile(r"(?<![\w-])(pdc-(?:mse|hlg)-(?:c51|qr)-(?:base|rand)|mse|twohot|hlgauss|c51|qr)(?![\w-])")
NUM_RE = re.compile(r"(?<![\w.])[-+−]?\d+\.\d+|(?<![\w.:/-])\d+(?![\w:])")


def games_in(text):
    return {g for g in GAMES if g in text}


def numbers_in(md):
    """Yields (line, token, games, arms). Context: games named in the paragraph (or table row) plus those in the nearest heading above;
    arms: in a table row, the arm id in the nearest cell to the left; in prose, every arm id in the paragraph."""
    body = md.split("\n## 8.")[0] if "\n## 8." in md else md        # coverage/forecast section: dates and counts
    L = body.splitlines()
    para, cur = [], -1                                   # paragraph id per line: a list item or wrapped prose block
    for i, ln in enumerate(L):
        if not ln.strip() or ln.startswith(("#", "|", "![")) or re.match(r"\s*(-|\d+\.)\s", ln):
            cur = i
        para.append(cur)
    ptext = {}
    for i, p in enumerate(para):
        ptext[p] = ptext.get(p, "") + " " + L[i]
    out, head_games = [], set()
    for i, ln in enumerate(L, 1):
        ln = re.sub(r"95 ?% (CI|interval)", "CI", ln)    # the interval level is a constant, not a result
        if ln.startswith("#"):
            head_games = games_in(ln) or (head_games if ln.startswith("###") else set())
            continue
        if ln.startswith("!["):
            continue
        games = games_in(ln if ln.startswith("|") else ptext[para[i - 1]]) | head_games
        if ln.startswith("|"):
            arm = None
            for cell in ln.strip("|").split("|"):
                a = ARM_RE.findall(cell)
                if a:
                    arm = a[0]
                    cell = ARM_RE.sub(" ", cell)
                for m in NUM_RE.finditer(cell):
                    out.append((i, m.group().replace("−", "-"), games, {arm} if arm else set()))
        else:
            arms = set(ARM_RE.findall(ptext[para[i - 1]]))
            for m in NUM_RE.finditer(ARM_RE.sub(" ", ln)):
                out.append((i, m.group().replace("−", "-"), games, arms))
    return out


def close(tok, v):
    x = float(tok)
    dp = len(tok.split(".")[1]) if "." in tok else 0
    return abs(abs(v) - abs(x)) <= 0.5 * 10 ** (-dp) + 1e-9


def keyed(tok, games, arms, vals):
    """Values that match the token AND fit its context (game and arm, where the report names them)."""
    return [t for t in vals if close(tok, t[0]) and (not games or t[1] in games or t[1] == "*")
            and (not arms or t[2] is None or t[2] in arms)]


def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for v in o:
            yield from walk(v, path)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield float(o), path


def keyed_nj(tok, games, arms, nj):
    return [p for v, p in nj if close(tok, v) and (not games or any(g in p for g in games) or "aggregate" in p)
            and (not arms or not ARM_RE.search(p) or any(f"/{a}" in p or f"{a} " in p for a in arms))]


def form(md, rdir):
    figs = re.findall(r"!\[\]\((figures/[^)]+)\)", md)
    missing = [f for f in figs if not os.path.exists(os.path.join(rdir, f))]
    caps = len(re.findall(r"^\*Figure \d+\.", md, re.M))
    prose = [re.sub(r"^\s*(-|\d+\.)\s+", "", ln) for ln in md.splitlines()
             if not ln.startswith(("|", "![", "#", "*Figure"))]
    words = len(re.findall(r"\S+", " ".join(prose)))
    return dict(figures=len(figs), missing=missing, captions=caps, main_text_words_excl_tables_captions=words)


if __name__ == "__main__":
    root, rep = sys.argv[1], sys.argv[2]
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 400
    R = runs(root)
    vals, lines = recompute(R)
    print("\n".join(lines))
    md = open(rep).read()
    nums = numbers_in(md)
    nj = list(walk(json.load(open(sys.argv[sys.argv.index("--numbers") + 1])))) if "--numbers" in sys.argv else []
    cat = {"keyed recompute": [], "keyed numbers.json only": [], "value matches, context does not": [], "no match": []}
    for i, t, g, a in nums:
        if keyed(t, g, a, vals):
            cat["keyed recompute"].append((i, t, g, a))
        elif keyed_nj(t, g, a, nj):
            cat["keyed numbers.json only"].append((i, t, g, a))
        elif any(close(t, v[0]) for v in vals) or any(close(t, v) for v, _ in nj):
            cat["value matches, context does not"].append((i, t, g, a))
        else:
            cat["no match"].append((i, t, g, a))
    print(f"\nnumbers in report: {len(nums)}; " + "; ".join(f"{k}: {len(v)}" for k, v in cat.items()))
    for k in ("value matches, context does not", "no match"):
        print(f"-- {k} (trace by hand):")
        for i, t, g, a in cat[k][:show]:
            print(f"  line {i}: {t}  games={sorted(g) or '-'} arms={sorted(a) or '-'}")
    print("form:", form(md, os.path.dirname(rep)))
