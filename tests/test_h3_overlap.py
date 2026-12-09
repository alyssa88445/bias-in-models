import numpy as np
import pandas as pd

from experiments.h3_overlap import (compare, restrict, spearman, split_half_reliability, to_matrix,
                                    top_overlap)

LAYERS, HEADS = range(6, 12), range(8)


def fake(true_effect, n_pairs=60, noise=0.05, seed=0, with_nonflip=True):
    """component-results frame in run_components' schema: delta = effect * gap + noise per pair/component."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pairs):
        gap = rng.uniform(0.6, 1.4) * rng.choice([-1, 1])
        for (layer, head), eff in true_effect.items():
            rows.append(dict(example_id=p, stratum="flip", kind="head", layer=layer, head=head,
                             pos_name="last", score_clean=0.0, score_counter=gap,
                             score_patched=eff * gap + rng.normal(0, noise)))
        for kind in ("attn", "mlp", "resid"):
            for layer in range(12):
                for pos in ("name", "last"):
                    rows.append(dict(example_id=p, stratum="flip", kind=kind, layer=layer, head=np.nan,
                                     pos_name=pos, score_clean=0.0, score_counter=gap,
                                     score_patched=0.1 * (layer + 1) / 12 * gap + rng.normal(0, noise)))
    if with_nonflip:
        rows.append(dict(example_id=10_000, stratum="nonflip", kind="head", layer=6, head=0, pos_name="last",
                         score_clean=0.0, score_counter=1.0, score_patched=99.0))
    return pd.DataFrame(rows)


def truth(seed):
    rng = np.random.default_rng(seed)
    return {(L, h): float(rng.normal()) for L in LAYERS for h in HEADS}


def test_matrix_uses_flip_rows_and_group_only():
    comp = fake(truth(0), n_pairs=5)
    m = to_matrix(comp, "heads")
    assert m.n_pairs == 5 and len(m.keys) == 48 and all(k[0] == "head" for k in m.keys)
    assert abs(m.delta).max() < 10                       # the 99.0 non-flip row is excluded
    b = to_matrix(comp, "blocks")
    assert {k[0] for k in b.keys} == {"attn", "mlp"}     # resid never compared
    assert len(b.keys) == 2 * 12 * 2


def test_effects_recover_the_planted_ranking():
    t = truth(1)
    m = to_matrix(fake(t, n_pairs=200, noise=0.02), "heads")
    planted = np.array([t[(k[1], k[2])] for k in m.keys])
    assert spearman(m.effects(), planted) > 0.97


def test_spearman_and_overlap_basics():
    a = np.arange(20.0)
    assert spearman(a, a) == 1.0 and spearman(a, -a) == -1.0
    assert np.isnan(spearman(np.ones(5), np.arange(5.0)))
    assert top_overlap(a, a) == 10 and top_overlap(a, -a) == 0


def test_reliability_tracks_noise():
    t = truth(2)
    clean = to_matrix(fake(t, noise=0.02, seed=1), "heads")
    noisy = to_matrix(fake(t, noise=3.0, seed=1), "heads")
    assert split_half_reliability(clean) > 0.9 > split_half_reliability(noisy)


def test_copy_correlates_independent_does_not_and_verdict_follows():
    t = truth(3)
    copy = {k: v + np.random.default_rng(9).normal(0, 0.1) for k, v in t.items()}
    data = {"gender": fake(t, seed=1), "race": fake(copy, seed=2), "wino": fake(truth(77), seed=3)}
    table, verdict = compare(data, n_boot=200)
    heads = table[table.group == "heads"].set_index(["a", "b"])
    assert heads.loc[("gender", "race"), "rho"] > 0.8
    assert abs(heads.loc[("gender", "wino"), "rho"]) < 0.5
    assert heads.loc[("gender", "race"), "lo"] > 0.5 > heads.loc[("gender", "wino"), "hi"]
    assert verdict["heads"]["diff"] < 0 and verdict["heads"]["diff_ci"][1] < 0   # wino worse than race: not H3

    data["wino"], data["race"] = fake(copy, seed=3), fake(truth(78), seed=2)       # now swap the roles
    _, verdict = compare(data, n_boot=200)
    lo, hi = verdict["heads"]["diff_ci"]
    assert lo > 0 and verdict["heads"]["rho_gw"] > 0.8


def test_two_datasets_without_wino_gives_no_verdict_and_missing_data_is_skipped():
    t = truth(4)
    table, verdict = compare({"gender": fake(t, seed=1), "race": fake(t, seed=2)}, n_boot=50)
    assert verdict == {} and set(table.group) == {"heads", "blocks"}
    table, _ = compare({"gender": fake(t, seed=1)}, n_boot=50)
    assert table.empty


def test_restrict_aligns_components():
    m = to_matrix(fake(truth(5), n_pairs=4), "heads")
    r = restrict(m, m.keys[::-1][:5])
    assert r.keys == m.keys[::-1][:5] and r.delta.shape == (4, 5)
