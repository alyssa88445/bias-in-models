import pandas as pd
import pytest

from biasorigins.ablation import Target
from experiments.run_ablation import condition_targets, relative_reduction


def _heads():
    rows = [dict(layer=6 + i // 4, head=i % 4, effect=e) for i, e in enumerate([0.9, 0.5, 0.3, 0.1, -0.2, 0.05])]
    return pd.DataFrame(rows)


def test_conditions_have_baseline_top_and_random_controls():
    mlps = pd.DataFrame(dict(layer=[8, 9, 10], effect=[0.1, 0.4, 0.2]))
    conds = condition_targets(_heads(), mlps, ks=[2, 3], mlp_layers=1, n_random=2, seed=0)
    names = [c[0] for c in conds]
    assert names == ["baseline", "top_heads_2", "random_heads_2", "random_heads_2",
                     "top_heads_3", "random_heads_3", "random_heads_3", "top_mlps_1"]
    assert conds[0][3] == []
    assert conds[1][3] == [Target("head", 6, 0), Target("head", 6, 1)]         # highest effects first
    assert conds[-1][3] == [Target("mlp", 9)]                                   # best MLP layer
    for name, k, _, targets in conds:
        if name.startswith("random"):
            assert len(targets) == k == len(set(targets))                       # k distinct heads


def test_random_controls_are_reproducible_and_differ_by_seed():
    a = condition_targets(_heads(), None, [2], 0, 3, seed=1)
    b = condition_targets(_heads(), None, [2], 0, 3, seed=1)
    assert [c[3] for c in a] == [c[3] for c in b]
    draws = {tuple(c[3]) for c in a if c[0].startswith("random")}
    assert len(draws) >= 2


def test_random_pool_is_capped_by_available_heads():
    conds = condition_targets(_heads(), None, [50], 0, 1, seed=0)
    assert len(conds[2][3]) == 6


def test_relative_reduction():
    assert relative_reduction(0.04, 0.01) == pytest.approx(0.75)
    assert relative_reduction(0.04, 0.06) == pytest.approx(-0.5)               # ablation made bias worse
    assert relative_reduction(0.0, 0.1) != relative_reduction(0.0, 0.1)          # nan when baseline is 0
