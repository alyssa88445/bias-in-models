import pandas as pd

from experiments.screen_summary import collect, summarize_screen


def test_summarize_screen_counts_flips_and_gaps():
    df = pd.DataFrame(dict(score_clean=[1.0, 0.5, -0.5, 0.0], score_counter=[-1.0, 0.4, 0.5, 0.0],
                           flip=[True, False, True, False]))
    s = summarize_screen(df)
    assert s["n_pairs"] == 4 and s["n_flip"] == 2 and s["flip_rate"] == 0.5
    assert abs(s["mean_abs_gap"] - (2.0 + 0.1 + 1.0 + 0.0) / 4) < 1e-12
    assert abs(s["mean_clean_score"] - 0.25) < 1e-12
    assert abs(s["mean_gap"] - (-2.0 - 0.1 + 1.0 + 0.0) / 4) < 1e-12 and s["gap_lo"] <= s["mean_gap"] <= s["gap_hi"]


def test_collect_reads_dataset_and_checkpoint_from_paths(tmp_path):
    d = tmp_path / "patching_wino"
    d.mkdir()
    pd.DataFrame(dict(score_clean=[0.1], score_counter=[0.2], flip=[False])).to_csv(
        d / "screen_OLMo-2-0425-1B_main.csv", index=False)
    t = collect([d])
    assert t.iloc[0].dataset == "wino" and t.iloc[0].checkpoint == "released model" and t.iloc[0].n_pairs == 1
