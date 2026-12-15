import numpy as np
import pandas as pd

from experiments.head_overlap import (bootstrap_overlap, compare_conditions, effect_grid, head_name,
                                      hypergeom_tail, overlap, plot_maps, top_set)
from experiments.h3_overlap import to_matrix
from tests.test_h3_overlap import fake

LAYERS, HEADS = range(6, 12), range(8)


def effects(hot):
    return {(l, h): (0.6 if (l, h) in hot else 0.02) for l in LAYERS for h in HEADS}


def test_hypergeom_tail_matches_hand_values():
    # n=10, k=2: P(both sets equal) = 1/45; at least 0 is certain; at least 3 is impossible
    assert hypergeom_tail(10, 2, 2) == 1 / 45
    assert hypergeom_tail(10, 2, 0) == 1.0
    assert hypergeom_tail(10, 2, 3) == 0.0
    # tail probabilities sum to one
    assert abs(sum(hypergeom_tail(20, 5, x) - hypergeom_tail(20, 5, x + 1) for x in range(6)) - 1) < 1e-12


def test_overlap_counts_shared_top_heads():
    a = np.array([5, 4, 3, 2, 1, 0], float)
    b = np.array([0, 1, 5, 4, 3, 2], float)
    assert top_set(a, 3) == {0, 1, 2}
    assert overlap(a, b, 3) == 1        # only head 2 is top-3 in both
    assert overlap(a, a, 3) == 3


def test_identical_hot_heads_overlap_fully_and_disjoint_do_not():
    hot_a = {(6, 0), (7, 1), (8, 2)}
    conds = {("gender", "r1"): to_matrix(fake(effects(hot_a), seed=1), "heads"),
             ("wino", "r1"): to_matrix(fake(effects(hot_a), seed=2), "heads"),
             ("race", "r1"): to_matrix(fake(effects({(10, 5), (11, 6), (9, 7)}), seed=3), "heads")}
    pairs, shared, top = compare_conditions(conds, n_boot=50)
    gw = pairs[(pairs.dataset_a == "gender") & (pairs.dataset_b == "wino")].iloc[0]
    gr = pairs[(pairs.dataset_a == "gender") & (pairs.dataset_b == "race")].iloc[0]
    assert gw.top5 >= 3 and gw.top5_p < 0.01 and gw.rho > 0.2
    assert gr.top5 <= 1 and gr.rho < gw.rho
    assert set(shared[(shared.a == gw.a) & (shared.b == gw.b)]["head"]) >= {"L6.H0", "L7.H1", "L8.H2"}
    assert len(top) == 30 and set(top["rank"]) == set(range(1, 11))


def test_pairs_without_enough_common_heads_are_skipped():
    a = to_matrix(fake(effects({(6, 0)}), seed=1), "heads")
    tiny = to_matrix(fake({(6, 0): 0.5, (6, 1): 0.1, (6, 2): 0.1}, seed=2), "heads")
    pairs, shared, _ = compare_conditions({("gender", "r1"): a, ("wino", "r1"): tiny}, n_boot=10)
    assert pairs.empty and shared.empty


def test_bootstrap_interval_brackets_observed_overlap():
    hot = {(6, 0), (7, 1), (8, 2), (9, 3)}
    a = to_matrix(fake(effects(hot), seed=4), "heads")
    b = to_matrix(fake(effects(hot), seed=5), "heads")
    lo, hi = bootstrap_overlap(a, b, k=4, n_boot=80)
    assert lo <= overlap(a.effects(), b.effects(), 4) <= hi


def test_effect_grid_and_figure(tmp_path):
    m = to_matrix(fake(effects({(6, 0)}), seed=1), "heads")
    grid, layers, heads = effect_grid(m)
    assert grid.shape == (len(LAYERS), len(HEADS)) and layers[0] == 6
    assert np.nanargmax(grid) == 0 and head_name(("head", 10, 2, "last")) == "L10.H2"
    plot_maps({("gender", "main"): m, ("wino", "main"): m}, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 1000


def test_head_table_figure(tmp_path):
    from experiments.head_overlap import plot_head_table
    m1 = to_matrix(fake(effects({(6, 0), (7, 1)}), seed=1), "heads")
    m2 = to_matrix(fake(effects({(6, 0), (9, 3)}), seed=2), "heads")
    plot_head_table({("gender", "main"): m1, ("wino", "main"): m2, ("gender", "r1"): m1}, tmp_path / "t.png", k=3)
    assert (tmp_path / "t.png").stat().st_size > 1000
