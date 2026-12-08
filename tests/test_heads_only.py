import pandas as pd

from experiments.run_components import done_pairs


def rows():
    r = []
    for eid, layers in ((1, (6, 7, 12, 13)), (2, (6, 7)), (3, ())):
        r.append(dict(example_id=eid, kind="resid", layer=0, head=None)) # every pair has layer rows
        for L in layers:
            r.append(dict(example_id=eid, kind="head", layer=L, head=0))
    return pd.DataFrame(r)


def test_normal_mode_skips_every_pair_in_the_file():
    assert done_pairs(rows(), [6, 7], heads_only=False) == {1, 2, 3}


def test_heads_only_skips_pairs_that_have_all_requested_layers():
    assert done_pairs(rows(), [12, 13], heads_only=True) == {1}
    assert done_pairs(rows(), [6, 7], heads_only=True) == {1, 2}
    assert done_pairs(rows(), [6, 7, 12, 13], heads_only=True) == {1}


def test_heads_only_ignores_non_head_rows():
    assert done_pairs(rows(), [0], heads_only=True) == set()
