import numpy as np
import pandas as pd
import pytest

from experiments.summarize_components import (component_table, head_ranking, pooled, pooled_ci,
                                              with_weights)


def test_pooled_is_ratio_of_sums_not_mean_of_ratios():
    delta = np.array([1.0, 0.001])
    gap = np.array([1.0, 0.002])                 # second pair: tiny gap, ratio 0.5
    assert pooled(delta, gap, np.ones(2)) == pytest.approx(1.001 / 1.002)
    assert np.isnan(pooled(delta, np.zeros(2), np.ones(2)))


def test_pooled_ci_brackets_the_estimate():
    rng = np.random.default_rng(0)
    gap = rng.uniform(0.5, 1.5, 200)
    delta = 0.4 * gap + rng.normal(0, 0.05, 200)
    lo, hi = pooled_ci(delta, gap, np.ones(200))
    assert lo < pooled(delta, gap, np.ones(200)) < hi and hi - lo < 0.1


def _comp():
    rows = []
    for ex, stratum, gap, patched in [(1, "flip", 1.0, 0.5), (2, "flip", 2.0, 1.0), (3, "nonflip", 0.1, 0.0)]:
        rows.append(dict(example_id=ex, stratum=stratum, kind="mlp", layer=3, head=np.nan, pos_name="last",
                         score_clean=0.0, score_counter=gap, score_patched=patched, effect=patched / gap))
    return pd.DataFrame(rows)


def test_weights_make_all_pairs_stand_for_every_usable_pair():
    screen = pd.DataFrame(dict(flip=[True] * 2 + [False] * 8))
    c = with_weights(_comp(), screen)
    assert c[c.stratum == "flip"].w.tolist() == [1.0, 1.0]          # all flip pairs patched
    assert c[c.stratum == "nonflip"].w.tolist() == [8.0]            # one sampled stands for 8


def test_flip_and_all_views():
    screen = pd.DataFrame(dict(flip=[True] * 2 + [False] * 8))
    c = with_weights(_comp(), screen)
    flip = component_table(c, "flip").iloc[0]
    assert flip.effect == pytest.approx(1.5 / 3.0) and flip.n == 2
    allp = component_table(c, "all").iloc[0]
    assert allp.effect == pytest.approx(1.5 / (3.0 + 8 * 0.1)) and allp.n == 3


def test_head_ranking_counts_heads_covering_half_the_positive_effect():
    h = pd.DataFrame(dict(layer=[6, 6, 7, 7], head=[0, 1, 0, 1], effect=[0.6, 0.2, 0.1, -0.3]))
    ranked, n50 = head_ranking(h)
    assert ranked.effect.tolist() == [0.6, 0.2, 0.1, -0.3]
    assert n50 == 1                                                 # 0.6 of 0.9 positive mass
