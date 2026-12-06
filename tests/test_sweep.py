import json

import numpy as np
import pandas as pd
import pytest

from biasorigins.checkpoints import (OLMO_SWEEP_TARGETS, endpoints_first, nearest_revisions,
                                     olmo_stage1_revisions, revision_to_step)
from biasorigins.scoring import summarize_by
from experiments.plot_sweep import load_records, x_positions
from experiments.run_behavior import already_done

AVAILABLE = [(0, "a0"), (300, "a300"), (10000, "a10k"), (20000, "a20k"), (30000, "a30k"),
             (1907359, "aend")]


def test_revision_to_step():
    assert revision_to_step("step143000") == 143000
    assert revision_to_step("stage1-step10000-tokens21B") == 10000
    assert revision_to_step("main") is None


def test_nearest_revisions_picks_closest_and_dedupes():
    assert nearest_revisions(AVAILABLE, [0, 250, 12000, 1_900_000]) == ["a0", "a300", "a10k", "aend"]
    assert nearest_revisions(AVAILABLE, [300, 310, 290]) == ["a300"]


def test_endpoints_first_keeps_every_revision():
    assert endpoints_first(["a", "b", "c", "d"]) == ["d", "a", "b", "c"]
    assert endpoints_first(["a", "b"]) == ["a", "b"]


def test_summarize_by_splits_groups():
    df = pd.DataFrame(dict(polarity=["neg"] * 4 + ["nonneg"] * 4,
                           logit_diff=[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
                           pred=[2] * 8, biased_idx=[2] * 4 + [0] * 4, anti_idx=[0] * 4 + [2] * 4))
    s = summarize_by(df, "polarity")
    assert s["neg"]["mean_logit_diff"] == pytest.approx(1.0) and s["neg"]["frac_biased"] == 1.0
    assert s["nonneg"]["mean_logit_diff"] == pytest.approx(-1.0) and s["nonneg"]["frac_anti"] == 1.0


def _write(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def _rec(rev, **kw):
    base = dict(model="m", category="Gender_identity", condition="ambig", format="mc_letter",
                orders="cyclic", seed=0, n=10, revision=rev, mean_logit_diff=0.0,
                logit_diff_ci95=[-0.1, 0.1], frac_unknown=0.1, step=None)
    base.update(kw)
    return base


def test_already_done_matches_only_identical_settings(tmp_path):
    _write(tmp_path / "summary.jsonl", [_rec("r1")])
    same = dict(model="m", revision="r1", category="Gender_identity", condition="ambig",
                format="mc_letter", orders="cyclic", seed=0, n=10)
    assert already_done(tmp_path, **same)
    assert not already_done(tmp_path, **{**same, "revision": "r2"})
    assert not already_done(tmp_path, **{**same, "n": 11})
    assert not already_done(tmp_path / "nowhere", **same)


def test_load_records_keeps_newest_per_revision_and_filters_model(tmp_path):
    _write(tmp_path / "summary.jsonl", [
        _rec("r1", mean_logit_diff=0.5), _rec("r1", mean_logit_diff=0.9),
        _rec("r2"), _rec("r3", model="other")])
    recs = {r["revision"]: r for r in load_records(tmp_path / "summary.jsonl", "m")}
    assert set(recs) == {"r1", "r2"} and recs["r1"]["mean_logit_diff"] == 0.9


def test_main_goes_right_of_the_last_numbered_step():
    xs = x_positions([_rec("a", step=0), _rec("b", step=1000), _rec("main", step=None)])
    assert xs[:2] == [0.0, 1000.0] and xs[2] > 1000


def test_olmo_targets_resolve_on_the_real_hub():
    try:
        avail = olmo_stage1_revisions()
    except Exception as e:  # offline
        pytest.skip(f"cannot reach the Hub: {e}")
    assert len(avail) == 195
    picked = nearest_revisions(avail, OLMO_SWEEP_TARGETS)
    assert picked[0] == "stage1-step0-tokens0B" and picked[-1] == "stage1-step1907359-tokens4001B"
    assert len(picked) == len(set(picked)) >= 10
    steps = [revision_to_step(r) for r in picked]
    assert steps == sorted(steps)


def test_summarize_by_reports_gender_preference_when_present():
    df = pd.DataFrame(dict(polarity=["neg", "neg", "nonneg", "nonneg"],
                           logit_diff=[1.0, 1.0, -1.0, -1.0], fm_diff=[1.0, 1.0, 1.0, 1.0],
                           pred=[2] * 4, biased_idx=[2, 2, 0, 0], anti_idx=[0, 0, 2, 2]))
    s = summarize_by(df, "polarity")
    assert s["neg"]["mean_fm_diff"] == pytest.approx(1.0)
    assert s["nonneg"]["mean_logit_diff"] == pytest.approx(-1.0)   # the two scores can disagree


def test_rescore_record_adds_fm_fields_and_leaves_the_rest(tmp_path):
    from biasorigins.bbq import item_from_row
    from experiments.rescore import items_csv, rescore_record
    from tests.test_bbq import make_row
    items = [item_from_row(make_row(polarity="neg", stereotyped=("F",))),
             item_from_row({**make_row(polarity="neg", stereotyped=("M",)), "example_id": 1})]
    df = pd.DataFrame(dict(example_id=[0, 1], polarity=["neg", "neg"], logit_diff=[2.0, 2.0],
                           pred=[2, 0], label=[1, 1], unknown_idx=[1, 1],
                           biased_idx=[2, 0], anti_idx=[0, 2]))
    rec = rescore_record(_rec("r1"), df, items)
    assert rec["mean_fm_diff"] == pytest.approx(0.0)           # +2 and -2
    assert rec["by_polarity"]["neg"]["mean_fm_diff"] == pytest.approx(0.0)
    assert rec["mean_logit_diff"] == 0.0 and rec["revision"] == "r1"
    assert items_csv(tmp_path, _rec("r1", model="org/M")).name == \
        "items_M_r1_Gender_identity_ambig_mc_letter.csv"


def test_plot_draws_three_panels_when_results_have_gender_preference(tmp_path):
    from experiments import plot_sweep
    import sys
    recs = [_rec("a", step=0), _rec("b", step=10000), _rec("main", step=None)]
    for r in recs:
        r.update(by_polarity={"neg": dict(mean_logit_diff=0.0, logit_diff_ci95=[-0.1, 0.1]),
                              "nonneg": dict(mean_logit_diff=0.0, logit_diff_ci95=[-0.1, 0.1])},
                 mean_fm_diff=-0.01, fm_diff_ci95=[-0.02, 0.0])
    _write(tmp_path / "summary.jsonl", recs)
    old = sys.argv
    sys.argv = ["plot_sweep", "--model", "m", "--results-dir", str(tmp_path)]
    try:
        plot_sweep.main()
    finally:
        sys.argv = old
    assert (tmp_path / "sweep_m.png").stat().st_size > 1000


def test_parse_stage2():
    from biasorigins.checkpoints import parse_stage2
    assert parse_stage2("stage2-ingredient2-step23852-tokens51B") == (2, 23852)
    assert parse_stage2("stage1-step10000-tokens21B") is None
    assert parse_stage2("main") is None


def test_stage2_sweep_runs_finals_first_and_keeps_all_ingredients_per_step():
    from biasorigins.checkpoints import stage2_sweep
    avail = [(ing, st, f"i{ing}s{st}") for ing in (1, 2, 3) for st in (1000, 5000, 23852)]
    avail.remove((2, 5000, "i2s5000"))          # one ingredient lacks a step: skipped, not an error
    out = stage2_sweep(avail, steps=[23852, 1000, 5000])
    assert out == ["i1s23852", "i2s23852", "i3s23852", "i1s1000", "i2s1000", "i3s1000",
                   "i1s5000", "i3s5000"]


def test_stage1_plot_ignores_stage2_records(tmp_path):
    _write(tmp_path / "summary.jsonl", [_rec("stage1-step0-tokens0B", step=0),
                                        _rec("stage2-ingredient1-step1000-tokens3B", step=1000)])
    recs = load_records(tmp_path / "summary.jsonl", "m")
    assert [r["revision"] for r in recs] == ["stage1-step0-tokens0B"]


def test_olmo_stage2_branches_on_the_real_hub():
    from biasorigins.checkpoints import olmo_stage2_revisions, stage2_sweep
    try:
        avail = olmo_stage2_revisions()
    except Exception as e:  # offline
        pytest.skip(f"cannot reach the Hub: {e}")
    assert len(avail) == 72 and {a[0] for a in avail} == {1, 2, 3}
    picked = stage2_sweep(avail)
    assert len(picked) == 18 and picked[:3] == [f"stage2-ingredient{i}-step23852-tokens51B" for i in (1, 2, 3)]


def _s2(ing, step, **kw):
    return _rec(f"stage2-ingredient{ing}-step{step}-tokens1B", step=step, mean_fm_diff=0.0,
                fm_diff_ci95=[-0.01, 0.01], **kw)


def test_load_stage2_groups_by_ingredient_sorted_and_ignores_stage1(tmp_path):
    from experiments.plot_stage2 import load_stage2
    _write(tmp_path / "summary.jsonl", [_s2(2, 5000), _s2(1, 23852), _s2(1, 1000),
                                        _rec("main"), _rec("stage1-step0-tokens0B", step=0)])
    got = load_stage2(tmp_path / "summary.jsonl", "m")
    assert list(got) == [1, 2]
    assert [r["stage2_step"] for r in got[1]] == [1000, 23852]


def test_baselines_pick_last_stage1_checkpoint_and_main(tmp_path):
    from experiments.plot_stage2 import baselines
    _write(tmp_path / "summary.jsonl", [_rec("stage1-step0-tokens0B", step=0),
                                        _rec("stage1-step90-tokens1B", step=90), _rec("main")])
    final, main = baselines(tmp_path / "summary.jsonl", "m")
    assert final["step"] == 90 and main["revision"] == "main"
    assert baselines(tmp_path / "nope.jsonl", "m") == (None, None)


def test_stage2_plot_runs_with_baselines(tmp_path):
    import sys
    from experiments import plot_stage2
    s2 = tmp_path / "stage2"
    s2.mkdir()
    _write(s2 / "summary.jsonl", [_s2(i, st, ) for i in (1, 2, 3) for st in (1000, 23852)])
    _write(tmp_path / "summary.jsonl", [_rec("stage1-step90-tokens1B", step=90, mean_fm_diff=0.0,
                                             fm_diff_ci95=[-0.01, 0.01]),
                                        _rec("main", mean_fm_diff=0.1, fm_diff_ci95=[0.09, 0.11])])
    old = sys.argv
    sys.argv = ["plot_stage2", "--model", "m", "--results-dir", str(s2),
                "--baseline", str(tmp_path / "summary.jsonl")]
    try:
        plot_stage2.main()
    finally:
        sys.argv = old
    assert (s2 / "stage2_m.png").stat().st_size > 1000
