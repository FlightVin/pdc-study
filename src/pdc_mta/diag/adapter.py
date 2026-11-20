"""The one coupling point between the diagnostic and the trained runs (finished at integration).

The diagnostic needs, for a run checkpoint and its anchor (1..6):
1. `apply(params, obs uint8 (B, 84, 84, 4), task int32 (B,)) -> {head name: (B, 18, size) or (B, 18)}` and the
   trained `params` (online network; mta-spec §2);
2. a `readers.HeadReader`: per head its kind (categorical on atoms z / histogram on HL-Gauss bin centres c / quantile
   / scalar), its support, its PDC level k, the acting head and the base head (PDC: the base for both);
3. the run's final G_bar per game (mta-spec §3), for r~ = r * 8 / max(G_bar, 1e-3).

`reader_from_head_specs` already maps `pdc_mta.net.HeadSpec`-like objects (attributes name, kind, size, support) to
a HeadReader. `load_run` is the stub to finish once `pdc_mta.anchors` and the checkpoint format exist.
"""
from __future__ import annotations

import json
import re

from .readers import HeadDesc, HeadReader
from .standin import atoms, hl_centres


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


def load_run(ckpt_dir: str, anchor: int):
    """Return (apply, params, reader, gbar dict) for a trained run.

    TO FINISH AT INTEGRATION: build the anchor with `pdc_mta.anchors.make(cfg)` from the run's saved config, restore
    the online params from `ckpt_dir`, call `reader_from_head_specs(network.head_specs, acting=..., base=...)`, and
    read the final G_bar per game from the checkpoint metadata.
    """
    raise NotImplementedError(
        "adapter.load_run is finished at integration (pdc_mta.anchors and the checkpoint format are not committed); "
        "use --standin for tests and --measure-rate")
