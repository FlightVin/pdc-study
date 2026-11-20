"""measure.py on stand-in heads (brief pmt-diag; project.md §6.7 items 4, 6, 7)."""
import json
import os

import numpy as np
import pytest

from pdc_mta.diag.measure import game_info, measure_states, predictions, table_rows, write_tables
from pdc_mta.diag.policy import FnPolicy
from pdc_mta.diag.readers import HeadDesc, HeadReader
from pdc_mta.diag.standin import anchor_heads, atoms, hl_centres

Z = np.array(atoms(101))
DZ = Z[1] - Z[0]


def _logits_from_probs(p):
    out = np.full(p.shape, -1e9)
    out[p > 0] = np.log(p[p > 0])
    return out


def _project(samples, z):
    """Linear split of each sample between its two neighbouring atoms (C51 projection)."""
    p = np.zeros(z.size)
    dz = z[1] - z[0]
    for y in np.clip(samples, z[0], z[-1]):
        j = min(int(np.floor((y - z[0]) / dz)), z.size - 2)
        u = (y - z[j]) / dz
        p[j] += (1 - u) / samples.size
        p[j + 1] += u / samples.size
    return p


def test_point_head_w1_is_mean_absolute_deviation():
    rng = np.random.default_rng(0)
    returns = rng.normal(1.0, 2.0, (5, 100))
    reader = HeadReader([HeadDesc("q", "scalar", 1)], acting="q")
    rows = {"q": rng.normal(0, 1, (5, 1))}
    d = measure_states(reader, rows, returns, None)[("q", "full")]
    mad = np.abs(returns - rows["q"]).mean(axis=1)
    np.testing.assert_allclose(d["w1"], mad, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d["sd_a"], 0.0)


def test_categorical_head_equal_to_empirical_law_has_w1_zero_up_to_binning():
    rng = np.random.default_rng(1)
    K = 100
    reader = HeadReader([HeadDesc("c51", "categorical", 101, atoms(101))], acting="c51")
    # samples exactly on atoms: the head equals the empirical law, W1 = W2 = 0
    on = Z[rng.integers(10, 90, (4, K))]
    rows = {"c51": np.stack([_logits_from_probs(np.bincount(np.searchsorted(Z, s), minlength=101) / K) for s in on])}
    d = measure_states(reader, rows, on, None)[("c51", "full")]
    assert np.all(d["w1"] < 1e-9) and np.all(d["w2"] < 1e-6)
    # samples off the grid, projected onto the atoms: W1 <= dz / 2 (binning error), mean preserved
    off = rng.uniform(-6, 6, (4, K))
    rows = {"c51": np.stack([_logits_from_probs(_project(s, Z)) for s in off])}
    d = measure_states(reader, rows, off, None)[("c51", "full")]
    assert np.all(d["w1"] <= DZ / 2 + 1e-9)
    np.testing.assert_allclose(d["mean_err"], 0.0, atol=1e-9)


def test_quantile_head_with_the_sorted_samples_has_w1_zero():
    rng = np.random.default_rng(2)
    K = 100
    returns = rng.normal(0, 1, (3, K))
    reader = HeadReader([HeadDesc("qr", "quantile", K)], acting="qr")
    rows = {"qr": rng.permuted(returns, axis=1)}       # crossing order: the reader sorts
    d = measure_states(reader, rows, returns, None)[("qr", "full")]
    np.testing.assert_allclose(d["w1"], 0.0, atol=1e-12)
    np.testing.assert_allclose(d["w2"], 0.0, atol=1e-12)


def test_pdc_levels_are_measured_against_both_references():
    rng = np.random.default_rng(3)
    n, K, L = 4, 50, 3
    reader = anchor_heads(6, M=K, L=L)
    returns = rng.normal(0, 1, (n, K))
    levels = rng.normal(0, 1, (n, K, L))
    rows = {"base": rng.normal(0, 1, (n, 1))}
    for k in range(1, L + 1):
        rows[f"level{k}"] = levels[:, :, k - 1]          # each level equals its own GT
    out = measure_states(reader, rows, returns, levels)
    assert set(out) == {("base", "full")} | {(f"level{k}", r) for k in range(1, L + 1) for r in ("full", "level")}
    for k in range(1, L + 1):
        np.testing.assert_allclose(out[(f"level{k}", "level")]["w1"], 0.0, atol=1e-12)
        assert np.all(out[(f"level{k}", "full")]["w1"] > 0)


def test_hl_gauss_is_judged_on_the_mean_only():
    reader = anchor_heads(5, L=2)
    assert reader.judge("base") == "mean"
    assert reader.judge("level1") == "dist"
    h = reader.dist("base", np.zeros(101))                # uniform histogram on bin centres
    np.testing.assert_allclose(h.x, hl_centres(101))


def test_predictions_take_the_greedy_action_of_the_acting_head():
    rng = np.random.default_rng(4)
    reader = anchor_heads(3, M=10)
    table = rng.normal(0, 1, (7, 18, 10))

    def fn(obs, task):
        idx = obs[:, 0, 0, 0].astype(int)
        return {"qr": table[idx]}

    obs = np.zeros((7, 84, 84, 4), np.uint8)
    obs[:, 0, 0, 0] = np.arange(7)
    a0, rows = predictions(FnPolicy(fn, reader), reader, obs, chunk=4)
    np.testing.assert_array_equal(a0, table.mean(axis=2).argmax(axis=1))
    np.testing.assert_allclose(rows["qr"], table[np.arange(7), a0])


def test_table_is_compact(tmp_path):
    rng = np.random.default_rng(5)
    n, K, L = 100, 100, 8
    reader = anchor_heads(5, L=L)
    returns = rng.normal(0, 1, (n, K))
    levels = rng.normal(0, 1, (n, K, L))
    rows = {h.name: rng.normal(0, 1, (n, h.size)) for h in reader.heads}
    per_state = measure_states(reader, rows, returns, levels)
    all_rows, games = [], []
    roll = dict(end=np.zeros((n, K), np.int8), length=np.full((n, K), 500), a0=np.zeros((n, K), int), returns=returns)
    for game in [f"G{i}" for i in range(26)]:
        all_rows += table_rows(game, reader, per_state)
        games.append(game_info(game, roll, np.zeros(n, int), dict(episode_return=[1.0], episode_length=[10])))
    write_tables(str(tmp_path), all_rows, games, dict(anchor=5))
    assert len(all_rows) == 26 * (1 + 2 * L)
    size = os.path.getsize(tmp_path / "table.json") + os.path.getsize(tmp_path / "table.csv")
    print(json.dumps({"table_bytes": size}))
    assert size < 1.5e6
    r = json.load(open(tmp_path / "table.json"))["rows"][0]
    for m in ("w1", "w2", "mean_err", "abs_mean_err", "sd_err", "sd_b"):
        for s in ("mean", "sd", "p10", "p50", "p90"):
            assert f"{m}_{s}" in r


def test_adapter_maps_net_head_specs():
    from collections import namedtuple

    from pdc_mta.diag.adapter import reader_from_head_specs

    Spec = namedtuple("Spec", "name kind size support")
    specs = [Spec("base", "categorical", 51, "bins")] + [Spec(f"level{k}", "categorical", 51, "atoms")
                                                         for k in (1, 2)]
    r = reader_from_head_specs(specs, acting="base", base="base")
    assert [h.kind for h in r.heads] == ["histogram", "categorical", "categorical"]
    assert [h.level for h in r.heads] == [0, 1, 2] and r.n_levels == 2
    np.testing.assert_allclose(r.by_name["base"].support, hl_centres(51))
    np.testing.assert_allclose(r.by_name["level2"].support, atoms(51))
    q = reader_from_head_specs([Spec("q", "scalar", 1, None), Spec("lvl_3", "quantile", 32, None)], acting="q",
                               level_of={"lvl_3": 3})
    assert q.by_name["lvl_3"].level == 3 and q.by_name["q"].kind == "scalar"


def test_predictions_read_the_given_actions_and_modal_first_action():
    from pdc_mta.diag.measure import modal_first_action

    reader = anchor_heads(3, M=4)
    table = np.random.default_rng(6).normal(0, 1, (2, 18, 4))
    fn = lambda obs, task: {"qr": table[obs[:, 0, 0, 0].astype(int)]}   # noqa: E731
    obs = np.zeros((2, 84, 84, 4), np.uint8)
    obs[1, 0, 0, 0] = 1
    a_roll = modal_first_action(np.array([[5, 5, 2, 5], [7, 1, 1, 7]]))
    np.testing.assert_array_equal(a_roll, [5, 1])      # tie 1 vs 7 -> smallest index
    _, rows = predictions(FnPolicy(fn, reader), reader, obs, actions=a_roll)
    np.testing.assert_allclose(rows["qr"], table[[0, 1], a_roll])
