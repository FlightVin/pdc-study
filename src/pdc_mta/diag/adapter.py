"""The one coupling point between the diagnostic and the trained runs (project.md §6.7; mta-spec §2–§4).

The diagnostic needs, for a run checkpoint and its anchor (1..6):
1. `apply(params, obs uint8 (B, 84, 84, 4), task int32 (B,)) -> {head name: (B, 18, size) or (B, 18)}` and the
   trained `params` (online network; mta-spec §2);
2. a `readers.HeadReader`: per head its kind (categorical on atoms z / histogram on HL-Gauss bin centres c / quantile
   / scalar), its support, its PDC level k, the acting head and the base head (PDC: the base for both);
3. the run's final G_bar per game (mta-spec §3), for r~ = r * 8 / max(G_bar, 1e-3).

`load_run` reads all three from a checkpoint directory written by `pdc_mta.train` (`--ckpt DIR`). It rebuilds the
network from the run's OWN saved configuration (the checkpoint manifest), so a run trained with another critic depth,
m, M or L loads correctly. `reader_from_head_specs` maps `pdc_mta.net.HeadSpec`-like objects (attributes name, kind,
size, support) to a HeadReader.
"""
from __future__ import annotations

import json
import os
import re
import types

import numpy as np

from .readers import HeadDesc, HeadReader
from .standin import VMAX, VMIN, atoms, hl_centres

DIAG_REWARD_SCALE = 8.0   # targets.reward_scale: c = 8 / max(G_bar, 1e-3)


def reader_from_head_specs(specs, acting: str, base: str | None = None, level_of: dict | None = None) -> HeadReader:
    """HeadReader from `pdc_mta.net.HeadSpec`-like objects.

    kind "categorical" with support "atoms" -> C51 atoms linspace(-10, 10, m); with support "bins" -> HL-Gauss bin
    centres; "quantile" -> quantile; "scalar" -> scalar. `level_of` maps head name -> PDC level k; by default a name
    ending in digits after "level" (for example "level3") is level 3.
    """
    heads = []
    for s in specs:
        if level_of is not None:
            k = int(level_of.get(s.name, 0))
        else:
            mt = re.fullmatch(r".*level_?(\d+)", s.name)
            k = int(mt.group(1)) if mt else 0
        if s.kind == "categorical":
            if s.support == "atoms":
                heads.append(HeadDesc(s.name, "categorical", s.size, atoms(s.size), level=k))
            elif s.support == "bins":
                heads.append(HeadDesc(s.name, "histogram", s.size, hl_centres(s.size), level=k))
            else:
                raise ValueError(f"unknown support {s.support!r} for head {s.name}")
        elif s.kind == "quantile":
            heads.append(HeadDesc(s.name, "quantile", s.size, level=k))
        elif s.kind == "scalar":
            heads.append(HeadDesc(s.name, "scalar", 1, level=k))
        else:
            raise ValueError(f"unknown head kind {s.kind!r}")
    return HeadReader(heads, acting=acting, base=base)


def load_gbar(path: str) -> dict:
    """G_bar per game from a JSON file {game: value}."""
    with open(path) as f:
        return {str(k): float(v) for k, v in json.load(f).items()}


# ======================================================================================================= checkpoints
def read_manifest(ckpt_dir: str):
    """(manifest, Config) of the latest checkpoint in `ckpt_dir` (the one LATEST names).

    Uses `pdc_mta.train.latest_checkpoint`. The Config is the run's own (manifest host "cfg"); the shape fields that
    the trainer itself checks on resume (`train.STATE_FIELDS`, host "state_cfg") must agree with it.
    """
    from pdc_mta import config as C
    from pdc_mta import train as TR

    man = TR.latest_checkpoint(ckpt_dir)
    if man is None:
        raise FileNotFoundError(f"no checkpoint in {ckpt_dir} (no LATEST file)")
    host = man["host"]
    cfg = C.from_dict(host["cfg"] if "cfg" in host else host["state_cfg"])
    got = {k: (tuple(v) if isinstance(v, list) else v) for k, v in host["state_cfg"].items()}
    want = {k: getattr(cfg, k) for k in got}
    if want != got:
        raise ValueError(f"checkpoint {man['dir']}: saved cfg and state_cfg disagree: {want} != {got}")
    return man, cfg


def final_gbar(host: dict, cfg, run: int = 0) -> dict:
    """G_bar per game as run `run` used it at the checkpoint (mta-spec §3): the effective G_bar of
    `train.Trainer.gbar_eff` (completed-segment max if a segment completed, else max(gbar_init, largest |r| seen))
    combined with the replay floor, max(., cfg.gbar_floor) (`replay.window_rewards`).

    A checkpoint written before `rmax_seen` existed (commit 9719612) gets rmax_seen = 0, as `Trainer.restore` does;
    that reproduces that commit's gbar_eff (gbar_init before the first completed segment).
    """
    from pdc_mta import train as TR

    gmax = np.asarray(host["gbar_max"], np.float64)
    state = types.SimpleNamespace(cfg=cfg, gbar_max=gmax, gbar_seen=np.asarray(host["gbar_seen"], bool),
                                  rmax_seen=np.asarray(host.get("rmax_seen", np.zeros_like(gmax)), np.float64))
    eff = np.asarray(TR.Trainer.gbar_eff(state), np.float64)[run]
    g = np.maximum(eff, float(cfg.gbar_floor))
    assert g.shape == (len(cfg.games),), (g.shape, len(cfg.games))
    return {game: float(v) for game, v in zip(cfg.games, g)}


def _learner_template(net_init, cfg, K: int, lr: float):
    """Shapes of the trainer's stacked learner {"params", "target", "opt"} (train.Trainer._init_learner), no compute."""
    import jax

    from pdc_mta import train as TR

    def one(key):
        params = net_init(key)
        return dict(params=params, target=params, opt=TR.make_tx(cfg, lr).init(params))

    t = jax.eval_shape(one, jax.random.PRNGKey(0))
    return jax.tree_util.tree_map(lambda s: jax.ShapeDtypeStruct((K,) + tuple(s.shape), s.dtype), t)


def load_online_params(man: dict, an, cfg, run: int = 0):
    """The ONLINE params of run `run` from the checkpoint's learner.npz (host NumPy arrays, the network's tree).

    learner.npz holds the leaves a00000.. of the stacked learner in `jax.tree_util.tree_flatten` order (written by
    `train.Trainer.save_checkpoint`). The template's leaf count and tree structure must equal the manifest's, and every
    params leaf must have the template's shape and dtype; otherwise the saved config does not describe the network.
    """
    import jax

    host = man["host"]
    K = len(host["seeds"])
    if not 0 <= run < K:
        raise ValueError(f"run {run} not in 0..{K - 1} (the checkpoint packs K = {K} runs)")
    tmpl = _learner_template(an.init, cfg, K, float(host["lrs"][0]))
    flat, treedef = jax.tree_util.tree_flatten_with_path(tmpl)
    if len(flat) != man["n_leaves"] or str(treedef) != man["treedef"]:
        raise ValueError(f"checkpoint {man['dir']}: the learner rebuilt from the saved config has {len(flat)} leaves "
                         f"(manifest {man['n_leaves']}) or another tree structure; the config does not match")
    idx = [i for i, (path, _) in enumerate(flat) if getattr(path[0], "key", None) == "params"]
    p_def = jax.tree_util.tree_structure(tmpl["params"])
    assert len(idx) == p_def.num_leaves and idx == list(range(idx[0], idx[0] + len(idx))), (len(idx), p_def)
    leaves = []
    with np.load(os.path.join(man["dir"], "learner.npz")) as z:
        for i in idx:
            x = z[f"a{i:05d}"]
            want = flat[i][1]
            if x.shape != tuple(want.shape) or x.dtype != want.dtype:
                raise ValueError(f"learner leaf {i} {jax.tree_util.keystr(flat[i][0])}: saved {x.shape} {x.dtype}, "
                                 f"expected {tuple(want.shape)} {want.dtype}")
            leaves.append(np.array(x[run]))
    return jax.tree_util.tree_unflatten(p_def, leaves)


def load_run(ckpt_dir: str, anchor: int, run: int = 0):
    """Return (apply, params, reader, gbar dict) for a trained run (project.md §6.7).

    Args:
        ckpt_dir: a `pdc_mta.train --ckpt` directory; the checkpoint that LATEST names is read (read-only).
        anchor: 1..6 (mta-spec §4 table); must equal the anchor of the saved config.
        run: which of the K packed runs of the checkpoint (0-based; default the first).

    - apply: jitted `pdc_mta.net.Network.apply` of `pdc_mta.anchors.make(saved cfg)`;
    - params: the online parameters (not the Polyak target) of the latest checkpoint, host NumPy arrays;
    - reader: `reader_from_head_specs` on the anchor's heads; acting = "main" or the PDC "base"; base = the acting
      head; PDC level heads "L1".."L<L>" get levels 1..L;
    - gbar: {game: final G_bar} as the network's targets used it (`final_gbar`).
    """
    import jax

    from pdc_mta import anchors as A

    from .ale_env import GAMES as DIAG_GAMES

    man, cfg = read_manifest(ckpt_dir)
    saved_anchor = A.coerce_config(cfg).anchor
    if saved_anchor != int(anchor):
        raise ValueError(f"--anchor {anchor} but the checkpoint was trained as anchor {saved_anchor} ({cfg.anchor})")
    if tuple(cfg.games) != tuple(DIAG_GAMES):
        raise ValueError("the run's games (task ids) differ from the diagnostic's game order")
    if (float(cfg.vmin), float(cfg.vmax)) != (VMIN, VMAX):
        raise ValueError(f"the run's support [{cfg.vmin}, {cfg.vmax}] is not the reader's [{VMIN}, {VMAX}]")
    if float(cfg.reward_scale) != DIAG_REWARD_SCALE:
        raise ValueError(f"the run's reward_scale {cfg.reward_scale} is not the diagnostic's {DIAG_REWARD_SCALE}")
    an = A.make(cfg)
    params = load_online_params(man, an, cfg, run)
    level_of = {f"L{k}": k for k in range(1, cfg.L + 1)} if an.pdc else {}
    names = {s.name for s in an.specs}
    assert set(level_of) <= names, (sorted(level_of), sorted(names))
    reader = reader_from_head_specs(an.specs, acting=an.acting, base=an.acting, level_of=level_of)
    return jax.jit(an.net.apply), params, reader, final_gbar(man["host"], cfg, run)
