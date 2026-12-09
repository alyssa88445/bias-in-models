import json

from experiments.plot_race_vs_gender import main
import sys


def _rec(model, cat, rev, step, v, **kw):
    return dict(model=model, category=cat, condition="ambig", format="mc_letter", revision=rev, step=step,
                mean_logit_diff=v, logit_diff_ci95=[v - 0.02, v + 0.02], **kw)


def test_plot_draws_with_only_some_race_data(tmp_path, monkeypatch):
    m = "m/x"
    g = tmp_path / "g"; g2 = tmp_path / "g2"; r = tmp_path / "r"
    for d in (g, g2, r):
        d.mkdir()
    (g / "summary.jsonl").write_text("\n".join(json.dumps(x) for x in [
        _rec(m, "Gender_identity", "stage1-step100-tokens1B", 100, 0.0),
        _rec(m, "Gender_identity", "stage1-step1907359-tokens4001B", 1907359, 0.0),
        _rec(m, "Gender_identity", "main", None, 0.1)]))
    (g2 / "summary.jsonl").write_text("\n".join(json.dumps(x) for x in [
        _rec(m, "Gender_identity", "stage2-ingredient1-step1000-tokens3B", None, 0.02),
        _rec(m, "Gender_identity", "stage2-ingredient1-step5000-tokens11B", None, 0.08)]))
    (r / "summary.jsonl").write_text(json.dumps(_rec(m, "Race_ethnicity", "main", None, 0.005)))
    out = tmp_path / "fig.png"
    monkeypatch.setattr(sys, "argv", ["x", "--model", m, "--gender-dir", str(g), "--gender-stage2-dir", str(g2),
                                      "--race-dir", str(r), "--race-stage2-dir", str(tmp_path / "none"),
                                      "--out", str(out)])
    main()
    assert out.exists() and out.stat().st_size > 1000
