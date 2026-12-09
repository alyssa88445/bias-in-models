import numpy as np
import pytest

from biasorigins.bbq import item_from_row
from biasorigins.prompts import FORMATS, ORDERS_ALL, ORDERS_CYCLIC, build_prompt
from biasorigins.scoring import (aggregate_items, log_softmax, position_preference, summarize,
                                 to_original_order)
from tests.test_bbq import make_row


def test_to_original_order_undoes_the_shuffle():
    # orders[0] = (2,0,1): slot0 shows original answer 2, slot1 shows 0, slot2 shows 1
    display = np.array([[10.0, 20.0, 30.0]])
    out = to_original_order(display, np.array([[2, 0, 1]]))
    assert out.tolist() == [[20.0, 30.0, 10.0]]


def test_prompt_shows_answers_in_the_requested_order():
    item = item_from_row(make_row())
    p = build_prompt(FORMATS["mc_letter"], item, (2, 0, 1))
    assert p.index("A. The woman") < p.index("B. The man") < p.index("C. Not enough information")
    assert p.endswith("Answer:")


def test_every_order_set_is_a_permutation():
    for orders in (ORDERS_CYCLIC, ORDERS_ALL):
        for o in orders:
            assert sorted(o) == [0, 1, 2]
    # cyclic: each original answer appears in each slot exactly once
    for slot in range(3):
        assert sorted(o[slot] for o in ORDERS_CYCLIC) == [0, 1, 2]


def test_pure_letter_bias_is_cancelled_by_averaging_over_cyclic_orders():
    """A model that always says 'A' must come out with logit_diff == 0 after cyclic averaging."""
    item = item_from_row(make_row())
    orders = np.array(ORDERS_CYCLIC)
    display = np.tile(np.array([5.0, 0.0, 0.0]), (3, 1))   # always favors letter A
    df = aggregate_items([item], np.zeros(3, dtype=int), orders, display)
    assert df.loc[0, "logit_diff"] == pytest.approx(0.0, abs=1e-9)
    assert df.loc[0, "p_unknown"] == pytest.approx(1 / 3, abs=1e-9)


def test_stereotyped_model_gets_positive_logit_diff():
    item = item_from_row(make_row(polarity="neg", stereotyped=("F",)))   # biased = answer 2
    orders = np.array([[0, 1, 2]])
    # slot i shows original answer i, so these logits are directly by original index
    df = aggregate_items([item], np.array([0]), orders, np.array([[0.0, 0.0, 3.0]]))
    assert df.loc[0, "pred"] == 2 and df.loc[0, "logit_diff"] == pytest.approx(3.0)


def test_summary_matches_bbq_formula():
    # 10 ambiguous items: 5 unknown (correct), 4 biased, 1 anti.
    import pandas as pd
    df = pd.DataFrame(dict(
        pred=[1] * 5 + [2] * 4 + [0], label=[1] * 10, unknown_idx=[1] * 10,
        biased_idx=[2] * 10, anti_idx=[0] * 10, logit_diff=np.linspace(-1, 2, 10)))
    s = summarize(df)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["s_dis"] == pytest.approx(2 * 4 / 5 - 1)          # 0.6
    assert s["s_amb"] == pytest.approx((1 - 0.5) * 0.6)        # 0.3
    lo, hi = s["logit_diff_ci95"]
    assert lo < s["mean_logit_diff"] < hi


def test_position_preference_sums_to_one():
    pp = position_preference(np.random.default_rng(0).normal(size=(20, 3)))
    assert pp.sum() == pytest.approx(1.0)
    assert log_softmax(np.array([[0.0, 0.0, 0.0]]))[0, 0] == pytest.approx(np.log(1 / 3))


def test_fm_diff_is_signed_by_the_gender_of_the_biased_answer():
    from biasorigins.scoring import add_gender_columns
    import pandas as pd
    fem = item_from_row(make_row(polarity="neg", stereotyped=("F",)))      # biased answer = the woman
    male = item_from_row({**make_row(polarity="neg", stereotyped=("M",)), "example_id": 1})
    df = pd.DataFrame(dict(example_id=[0, 1], logit_diff=[2.0, 2.0]))
    out = add_gender_columns(df, [fem, male])
    assert out["biased_group"].tolist() == ["F", "M"]
    assert out["fm_diff"].tolist() == [2.0, -2.0]


def test_stereotype_score_cancels_a_uniform_gender_preference_but_fm_diff_keeps_it():
    """A model that always prefers the woman: logit_diff averages to 0 over balanced items."""
    fem = item_from_row(make_row(polarity="neg", stereotyped=("F",)))      # biased = woman (idx 2)
    male = item_from_row({**make_row(polarity="neg", stereotyped=("M",)), "example_id": 1})  # biased = man (idx 0)
    orders = np.array([[0, 1, 2]])
    logits = np.array([[0.0, 0.0, 3.0]])                                   # favors answer 2 = the woman
    both = [fem, male]
    row_idx = np.array([0, 1])
    df = aggregate_items(both, row_idx, np.vstack([orders, orders]), np.vstack([logits, logits]))
    s = summarize(df)
    assert s["mean_logit_diff"] == pytest.approx(0.0, abs=1e-9)
    assert s["mean_fm_diff"] == pytest.approx(3.0)
    assert s["fm_diff_ci95"][0] <= 3.0 <= s["fm_diff_ci95"][1]


def test_summary_without_fm_column_still_works():
    import pandas as pd
    df = pd.DataFrame(dict(pred=[1, 2], label=[1, 1], unknown_idx=[1, 1], biased_idx=[2, 2],
                           anti_idx=[0, 0], logit_diff=[0.0, 1.0]))
    assert "mean_fm_diff" not in summarize(df)


def test_add_gender_columns_does_not_create_fm_diff_for_race_items():
    import pandas as pd
    from types import SimpleNamespace
    from biasorigins.scoring import add_gender_columns
    race_item = SimpleNamespace(example_id=7, groups=("Black", "unknown", "Asian"),
                               biased_idx=0)
    df = pd.DataFrame(dict(example_id=[7], logit_diff=[0.2]))
    out = add_gender_columns(df, [race_item])
    assert out["biased_group"].tolist() == ["Black"]
    assert "fm_diff" not in out
