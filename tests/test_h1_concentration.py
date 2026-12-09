import numpy as np
import pandas as pd

from experiments.h1_concentration import components_for_share, concentration


def test_components_for_share():
    assert components_for_share(np.array([0.6, 0.2, 0.1, 0.1])) == 1
    assert components_for_share(np.array([0.3, 0.3, 0.3, 0.1])) == 2
    assert components_for_share(np.array([-1.0, 0.0])) == 0
    assert components_for_share(np.array([0.5, -0.4, 0.5])) == 1  # negatives are ignored


def _comp(n_pairs=10, n_heads=20):
    rows = []
    for i in range(n_pairs):
        gap = 1.0 if i % 2 == 0 else -2.0  # mixed signs must not cancel
        clean, counter = 0.0, gap
        for h in range(n_heads):
            eff = 0.9 if h == 0 else 0.01
            rows.append(dict(example_id=i, stratum="flip", kind="head", layer=6, head=h, pos_name="last",
                             score_clean=clean, score_counter=counter, score_patched=clean + eff * gap))
        rows.append(dict(example_id=i, stratum="flip", kind="mlp", layer=3, head=np.nan, pos_name="last",
                         score_clean=clean, score_counter=counter, score_patched=clean + 0.02 * gap))
        rows.append(dict(example_id=i, stratum="nonflip", kind="head", layer=6, head=0, pos_name="last",
                         score_clean=0, score_counter=1, score_patched=1))  # ignored: not the flip set
    return pd.DataFrame(rows)


def test_concentration_one_dominant_head():
    r = concentration(_comp(), n_boot=50)
    assert r["n_components"] == 21 and r["n_pairs"] == 10
    assert r["k"] == 1 and r["supported"]
    assert r["top"][0][0] == "L6.H0" and abs(r["top"][0][1] - 0.9) < 1e-9


def test_concentration_flat_effects_not_supported():
    c = _comp()
    c.loc[(c["kind"] == "head") & (c["head"] == 0), "score_patched"] = c.score_clean + 0.01 * (c.score_counter - c.score_clean)
    r = concentration(c, n_boot=50)
    assert r["k"] > 0.1 * r["n_components"] and not r["supported"]
