import pytest
import torch

from biasorigins.patching import differing_positions, patch_layers


@pytest.fixture(scope="module")
def tiny():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return Olmo2ForCausalLM(cfg).eval()


def pair():
    clean = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])
    counter = clean.clone()
    counter[[1, 3]] = torch.tensor([20, 21])      # the "name" tokens differ
    return clean, counter


LETTERS = [1, 2, 3]


def test_differing_positions():
    clean, counter = pair()
    assert differing_positions(clean, counter) == [1, 3]
    with pytest.raises(ValueError):
        differing_positions(clean, counter[:-1])


def test_patching_nothing_gives_zero(tiny):
    clean, counter = pair()
    r = patch_layers(tiny, clean, counter, LETTERS, biased_slot=0, anti_slot=1, positions=[])
    assert all(abs(e) < 1e-6 for e in r.effects.values())


def test_patching_all_positions_gives_one(tiny):
    clean, counter = pair()
    r = patch_layers(tiny, clean, counter, LETTERS, biased_slot=0, anti_slot=1,
                     positions=list(range(len(clean))))
    assert abs(r.score_counter - r.score_clean) > 1e-4
    assert all(abs(e - 1) < 1e-4 for e in r.effects.values())


def test_name_positions_effect_is_between(tiny):
    clean, counter = pair()
    r = patch_layers(tiny, clean, counter, LETTERS, biased_slot=0, anti_slot=1)
    assert r.positions == [1, 3] and len(r.effects) == 3
    assert any(abs(e) > 1e-6 for e in r.effects.values())
