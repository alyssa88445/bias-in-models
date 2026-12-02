import pytest

from biasorigins.checkpoints import DEFAULT_SWEEP, pythia_steps, revision_name


def test_pythia_has_154_checkpoints_and_sweep_is_valid():
    steps = pythia_steps()
    assert len(steps) == 154 and steps[0] == 0 and steps[-1] == 143000
    assert set(DEFAULT_SWEEP) <= set(steps)


def test_revision_name_rejects_unknown_step():
    assert revision_name(143000) == "step143000"
    with pytest.raises(ValueError):
        revision_name(1500)
