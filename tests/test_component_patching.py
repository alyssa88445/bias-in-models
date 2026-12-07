import math

import pytest
import torch

from biasorigins.component_patching import (Spec, component_effects, head_specs, layer_specs,
                                            patched_logits, run_with_record)


@pytest.fixture(scope="module")
def tiny():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return Olmo2ForCausalLM(cfg).eval()


LETTERS = [1, 2, 3]
CLEAN = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])
COUNTER = CLEAN.clone()
COUNTER[[1, 3]] = torch.tensor([20, 21])
T = len(CLEAN)
ALL = tuple(range(T))


def effect(tiny, spec):
    return component_effects(tiny, CLEAN, COUNTER, LETTERS, 0, 1, [spec]).effects[0]


def test_spec_validation():
    with pytest.raises(ValueError):
        Spec("head", 0, None, "x", (0,))
    with pytest.raises(ValueError):
        Spec("mlp", 0, 2, "x", (0,))
    with pytest.raises(ValueError):
        Spec("bogus", 0, None, "x", (0,))


def test_empty_positions_give_zero_for_every_kind(tiny):
    for spec in (Spec("resid", 1, None, "n", ()), Spec("attn", 1, None, "n", ()),
                 Spec("mlp", 1, None, "n", ()), Spec("head", 1, 2, "n", ())):
        assert abs(effect(tiny, spec)) < 1e-6


def test_last_layer_resid_at_last_position_reproduces_the_counterfactual(tiny):
    last_layer = tiny.config.num_hidden_layers - 1
    assert effect(tiny, Spec("resid", last_layer, None, "last", (T - 1,))) == pytest.approx(1, abs=1e-4)


def test_all_heads_together_equal_the_whole_attention_block(tiny):
    """Replacing every head's output = replacing what the attention block adds (same o_proj + norm)."""
    from biasorigins.component_patching import _install, _letter_logits
    layer = 1
    _, src = run_with_record(tiny, COUNTER, LETTERS)
    pos = torch.tensor(ALL)
    handles = _install(tiny, patches={("head", layer): [(0, pos, h) for h in range(4)]}, source=src)
    try:
        with torch.no_grad():
            all_heads = _letter_logits(tiny, CLEAN[None], LETTERS)[0]
    finally:
        for h in handles:
            h.remove()
    block = patched_logits(tiny, CLEAN, src, LETTERS, [Spec("attn", layer, None, "all", ALL)])[0]
    assert all_heads == pytest.approx(block.tolist(), abs=1e-5)
    clean_logits, _ = run_with_record(tiny, CLEAN, LETTERS)
    assert abs(float(block[0] - clean_logits[0])) > 1e-6       # and it is not a no-op


def test_a_single_head_is_not_the_whole_block(tiny):
    layer = 1
    one = effect(tiny, Spec("head", layer, 0, "all", ALL))
    block = effect(tiny, Spec("attn", layer, None, "all", ALL))
    assert math.isfinite(one) and math.isfinite(block) and one != block


def test_batched_equals_single(tiny):
    specs = layer_specs(3, {"name": (1, 3), "last": (T - 1,)}) + head_specs([1, 2], 4, {"last": (T - 1,)})
    batched = component_effects(tiny, CLEAN, COUNTER, LETTERS, 0, 1, specs, max_batch=5).effects
    one_by_one = [effect(tiny, s) for s in specs]
    assert batched == pytest.approx(one_by_one, abs=1e-5)


def test_spec_counts():
    assert len(layer_specs(16, {"name": (1,), "last": (2,)})) == 16 * 3 * 2
    assert len(head_specs(range(6, 12), 16, {"last": (2,)})) == 6 * 16


def test_different_lengths_are_rejected(tiny):
    with pytest.raises(ValueError):
        component_effects(tiny, CLEAN, COUNTER[:-1], LETTERS, 0, 1, [])


def test_identical_prompts_give_nan_not_a_crash(tiny):
    r = component_effects(tiny, CLEAN, CLEAN.clone(), LETTERS, 0, 1, [Spec("mlp", 0, None, "n", (1,))])
    assert math.isnan(r.effects[0])


def test_effect_is_the_normalized_patched_score(tiny):
    spec = Spec("mlp", 1, None, "name", (1, 3))
    r = component_effects(tiny, CLEAN, COUNTER, LETTERS, 0, 1, [spec])
    gap = r.score_counter - r.score_clean
    assert r.effects[0] == pytest.approx((r.patched_scores[0] - r.score_clean) / gap, abs=1e-5)
