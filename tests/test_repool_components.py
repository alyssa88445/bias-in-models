import numpy as np
import pandas as pd

from experiments.repool_components import abs_weighted, compare, head_table, heads_for_half


def test_abs_weighted_does_not_cancel_when_gaps_have_opposite_signs():
    # two pairs with gaps +1 and -1, and patching recovers the whole gap in both: effect 1 for each
    delta = np.array([1.0, -1.0])
    gap = np.array([1.0, -1.0])
    est, lo, hi = abs_weighted(delta, gap)
    assert est == 1.0 and lo == 1.0 and hi == 1.0
    # the ratio of sums is undefined here: sum(gap) = 0
    assert gap.sum() == 0


def test_abs_weighted_matches_ratio_of_sums_when_all_gaps_share_a_sign():
    gap = np.array([-0.5, -1.5, -1.0])
    delta = np.array([-0.25, -1.5, -0.5])
    est, _, _ = abs_weighted(delta, gap)
    assert np.isclose(est, delta.sum() / gap.sum())


def test_abs_weighted_weights_by_gap_size():
    # a big-gap pair with effect 1 and a small-gap pair with effect 0: weighted mean is 0.9, not 0.5
    est, _, _ = abs_weighted(np.array([0.9, 0.0]), np.array([0.9, 0.1]))
    assert np.isclose(est, 0.9)


def comp_frame():
    rows = []
    for eid, gap, flip in ((1, 1.0, "flip"), (2, -1.0, "flip"), (3, 0.05, "flip"), (4, 1.0, "nonflip")):
        for head, frac in ((0, 1.0), (1, 0.0)):
            rows.append(dict(example_id=eid, stratum=flip, kind="head", layer=10, head=head,
                             score_clean=0.0, score_counter=gap, score_patched=frac * gap, pos_name="last"))
        rows.append(dict(example_id=eid, stratum=flip, kind="mlp", layer=10, head=np.nan,
                         score_clean=0.0, score_counter=gap, score_patched=gap, pos_name="last"))
    return pd.DataFrame(rows)


def test_head_table_uses_flip_head_rows_only_and_respects_min_gap():
    t = head_table(comp_frame(), min_gap=0.0, n_boot=50).set_index("head")
    assert t.loc[0, "n"] == 3 and t.loc[0, "effect"] == 1.0 and t.loc[1, "effect"] == 0.0
    t2 = head_table(comp_frame(), min_gap=0.5, n_boot=50).set_index("head")
    assert t2.loc[0, "n"] == 2                       # the 0.05-gap pair is dropped


def test_heads_for_half_and_compare():
    t = pd.DataFrame(dict(layer=[1, 1, 1, 1], head=[0, 1, 2, 3], effect=[0.8, 0.1, 0.05, -0.2]))
    assert heads_for_half(t) == 1
    flat = pd.DataFrame(dict(layer=[1, 1, 1, 1], head=[0, 1, 2, 3], effect=[0.3, 0.3, 0.3, 0.3]))
    assert heads_for_half(flat) == 2
    other = pd.DataFrame(dict(layer=[1, 1, 1, 1], head=[0, 1, 2, 3], effect=[0.5, 0.2, 0.1, -0.1]))
    c = compare(t, other, top=2)
    assert np.isclose(c["spearman"], 1.0) and c["top_overlap"] == [(1, 0), (1, 1)]
