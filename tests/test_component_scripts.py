import numpy as np
import pandas as pd
import pytest

from biasorigins.bbq import item_from_row
from biasorigins.counterfactuals import CounterfactualPair
from experiments.run_components import parse_layers, select_pairs
from experiments.run_screen import screen_frame
from tests.test_bbq import make_row


def test_parse_layers():
    assert parse_layers("6-11") == [6, 7, 8, 9, 10, 11]
    assert parse_layers("3,5,9") == [3, 5, 9]
    assert parse_layers("2,4-5") == [2, 4, 5]


def _screen(n_flip=6, n_non=10):
    gaps = list(np.linspace(1.0, 0.1, n_flip)) + [0.05] * n_non
    return pd.DataFrame(dict(example_id=range(n_flip + n_non), gap=gaps,
                             flip=[True] * n_flip + [False] * n_non))


def test_select_pairs_takes_largest_gap_flips_and_a_random_nonflip_sample():
    s = _screen()
    chosen = select_pairs(s, n_flip=None, n_random=4, n_head=2, seed=0)
    assert (chosen.stratum == "flip").sum() == 6 and (chosen.stratum == "nonflip").sum() == 4
    flips = chosen[chosen.stratum == "flip"]
    assert flips.example_id.tolist() == [0, 1, 2, 3, 4, 5]          # largest |gap| first
    assert flips.with_heads.tolist() == [True, True, False, False, False, False]
    assert not chosen[chosen.stratum == "nonflip"].with_heads.any()
    assert chosen.example_id.is_unique


def test_select_pairs_caps_and_is_seeded():
    s = _screen()
    a = select_pairs(s, n_flip=3, n_random=5, n_head=1, seed=7)
    b = select_pairs(s, n_flip=3, n_random=5, n_head=1, seed=7)
    assert (a.stratum == "flip").sum() == 3 and a.example_id.tolist() == b.example_id.tolist()
    assert len(select_pairs(s, None, 99, 0, 0)) == 6 + 10             # random cap = what exists


def test_screen_frame_scores_gaps_and_flips():
    item = item_from_row(make_row(polarity="neg", stereotyped=("F",)))   # biased=2, anti=0, unknown=1
    pair = CounterfactualPair(item, item, "man", "woman")
    clean = np.array([[0.0, 0.0, 2.0]])      # chooses slot 2, score = +2
    counter = np.array([[2.0, 0.0, 0.0]])    # chooses slot 0, score = -2
    df = screen_frame([pair], clean, counter)
    r = df.iloc[0]
    assert r.score_clean == 2.0 and r.score_counter == -2.0 and r.gap == -4.0
    assert bool(r.flip) and bool(r.sign_flip) and r.ans_clean == 2 and r.ans_counter == 0
    same = screen_frame([pair], clean, clean).iloc[0]
    assert not bool(same.flip) and same.gap == 0.0
