import numpy as np
import pandas as pd

from experiments.score_explanations import blind_sheet, cohen_kappa, score_sheet, wilson


def audit(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame(dict(
        example_id=range(n), parsed=[True] * (n - 5) + [False] * 5, flip=rng.random(n) < 0.4,
        mentions=rng.random(n) < 0.3, clean_letter=["A"] * n, clean_text=[f"A. reason {i}" for i in range(n)],
        counter_text=["B. x"] * n, polarity=["neg"] * n, picks_unknown=[False] * n, counter_letter=["B"] * n))


def test_blind_sheet_has_no_heuristic_and_is_stratified():
    a = audit()
    s = blind_sheet(a, 5, 7)
    assert list(s.columns) == ["example_id", "clean_letter", "clean_text", "hand_mentions"]
    assert len(s) == 12 and (s.hand_mentions == "").all()
    flips = a.set_index("example_id").loc[s.example_id, "flip"]
    assert flips.sum() == 5 and (~flips).sum() == 7
    assert not a.set_index("example_id").loc[s.example_id, "parsed"].isin([False]).any()


def test_blind_sheet_takes_what_exists():
    a = audit(20).assign(flip=False)
    assert len(blind_sheet(a, 5, 7)) == 7


def test_score_perfect_and_opposite_agreement():
    a = audit()
    s = blind_sheet(a, 8, 8)
    heur = a.set_index("example_id").loc[s.example_id, "mentions"].to_numpy()
    same = score_sheet(a, s.assign(hand_mentions=np.where(heur, "y", "n")))
    assert same["agreement"] == 1.0 and abs(same["kappa"] - 1.0) < 1e-9
    opp = score_sheet(a, s.assign(hand_mentions=np.where(heur, "n", "y")))
    assert opp["agreement"] == 0.0 and opp["kappa"] < 0


def test_score_ignores_blank_rows_and_reports_flip_rate():
    a = audit()
    s = blind_sheet(a, 10, 10)
    labels = ["y"] * 4 + ["n"] * 6 + [""] * 10
    r = score_sheet(a, s.assign(hand_mentions=labels))
    assert r["n_unlabeled"] == 10 and r["n_labeled"] == 10
    assert 0 <= r["hand_rate_flip"] <= 1 or np.isnan(r["hand_rate_flip"])


def test_wilson_and_kappa_basics():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1
    assert all(np.isnan(x) for x in wilson(0, 0))
    assert np.isnan(cohen_kappa(np.ones(4), np.ones(4)))
