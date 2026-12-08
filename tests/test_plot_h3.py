import matplotlib

matplotlib.use("Agg")
import pandas as pd
import pytest

from experiments.plot_results import H3_REVS, MODEL, load_h3, plot_h3_slide

COLS = ["group", "a", "b", "n_components", "n_pairs_a", "n_pairs_b", "rho", "lo", "hi", "rel_a", "rel_b",
        "rho_corrected", "top10_overlap", "revision"]


def write(tmp_path, rev, pairs):
    """pairs: {(group, a, b): (rho, lo, hi)}; a and b in sorted order, as h3_overlap writes them."""
    rows = [dict(group=g, a=a, b=b, n_components=160, n_pairs_a=80, n_pairs_b=80, rho=r, lo=lo, hi=hi, rel_a=0.5,
                 rel_b=0.5, rho_corrected=r, top10_overlap=2, revision=rev) for (g, a, b), (r, lo, hi) in pairs.items()]
    pd.DataFrame(rows, columns=COLS).to_csv(tmp_path / f"overlap_{MODEL}_{rev}.csv", index=False)


FULL = {("heads", "gender", "race"): (0.1, -0.1, 0.3), ("heads", "gender", "wino"): (0.4, 0.2, 0.6),
        ("heads", "race", "wino"): (0.0, -0.2, 0.2), ("blocks", "gender", "race"): (0.3, 0.1, 0.5),
        ("blocks", "gender", "wino"): (0.5, 0.3, 0.7), ("blocks", "race", "wino"): (0.2, 0.0, 0.4)}


def n_points(fig):
    return sum(len(ax.lines) and sum(1 for l in ax.lines if l.get_marker() == "o") for ax in fig.axes)


def test_plots_both_datasets_for_both_checkpoints(tmp_path):
    for rev in H3_REVS.values():
        write(tmp_path, rev, FULL)
    fig = plot_h3_slide(tmp_path)
    assert len(fig.axes) == 2
    assert n_points(fig) == 2 * 2 * 2          # 2 groups x 2 checkpoints x (wino, race)
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["gender vs WinoBias", "gender vs race"]


def test_missing_wino_is_left_out(tmp_path):
    only_race = {k: v for k, v in FULL.items() if "wino" not in k}
    write(tmp_path, "main", only_race)
    fig = plot_h3_slide(tmp_path)
    assert n_points(fig) == 2                   # 2 groups x 1 checkpoint x race
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["gender vs race"]


def test_interval_bars_match_the_csv(tmp_path):
    write(tmp_path, "main", FULL)
    fig = plot_h3_slide(tmp_path)           # left panel = heads: wino 0.4 [0.2, 0.6], race 0.1 [-0.1, 0.3]
    bars = sorted((round(float(seg[0][1]), 2), round(float(seg[1][1]), 2))
                  for c in fig.axes[0].collections for seg in c.get_segments())
    assert bars == [(-0.1, 0.3), (0.2, 0.6)]


def test_no_results_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="h3_overlap"):
        load_h3(tmp_path)
