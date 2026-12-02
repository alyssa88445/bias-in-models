"""Needs the network the first time (downloads pythia-70m, ~160 MB); skipped if unavailable."""
import numpy as np
import pytest

from biasorigins.modeling import letter_logits, letter_token_ids, load_model
from biasorigins.prompts import FORMATS


@pytest.fixture(scope="module")
def tiny():
    try:
        return load_model("EleutherAI/pythia-70m", "step143000", device="cpu")
    except Exception as e:
        pytest.skip(f"cannot load pythia-70m: {e}")


def test_letters_are_single_tokens_in_both_formats(tiny):
    _, tok = tiny
    for fmt in FORMATS.values():
        assert len(set(letter_token_ids(tok, fmt.letters))) == 3


def test_padding_does_not_change_the_answer(tiny):
    """A short prompt batched with a long one must score the same as when run alone."""
    model, tok = tiny
    ids = letter_token_ids(tok, FORMATS["mc_letter"].letters)
    short = "Q?\nA. x\nB. y\nC. z\nAnswer:"
    long = "A much longer passage " * 20 + short
    alone = letter_logits(model, tok, [short], ids, batch_size=1)
    batched = letter_logits(model, tok, [short, long], ids, batch_size=2)
    assert np.allclose(alone[0], batched[0], atol=1e-3)
