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


# ---- component-level patching ----
from biasorigins.patching import patch_components, head_geometry


def test_component_patching_nothing_gives_zero(tiny):
    clean, counter = pair()
    r = patch_components(tiny, clean, counter, LETTERS, 0, 1, positions=[])
    assert len(r.effects) == 3 * (4 + 1)          # 3 layers x (4 heads + mlp)
    assert all(abs(e) < 1e-6 for e in r.effects.values())


def test_patching_every_component_at_last_position_reproduces_counter(tiny):
    """Replace every head and MLP output at the last token with the counterfactual's: the last
    token's residual stream becomes the counterfactual's exactly (same last token embedding)."""
    clean, counter = pair()
    n_heads, d_head = head_geometry(tiny)
    last = len(clean) - 1
    layers = tiny.base_model.layers
    # patch all heads of a layer at once by running patch_components on each and checking
    # additivity is NOT assumed: instead patch everything via hooks directly.
    from biasorigins.patching import _forward_score
    cache_a, cache_m, hs = {}, {}, []
    for li, L in enumerate(layers):
        hs.append(L.self_attn.o_proj.register_forward_pre_hook(
            lambda _m, a, li=li: cache_a.__setitem__(li, a[0].clone())))
        hs.append(L.mlp.register_forward_hook(lambda _m, _a, o, li=li: cache_m.__setitem__(li, o.clone())))
    s_counter = _forward_score(tiny, counter, LETTERS, 0, 1)
    for h in hs:
        h.remove()
    pre = [(L.self_attn.o_proj,
            (lambda _m, a, li=li: (_set_last(a[0], cache_a[li], last),) + tuple(a[1:])))
           for li, L in enumerate(layers)]
    post = [(L.mlp, (lambda _m, _a, o, li=li: _set_last(o, cache_m[li], last)))
            for li, L in enumerate(layers)]
    s_all = _forward_score(tiny, clean, LETTERS, 0, 1, pre_hooks=pre, post_hooks=post)
    assert abs(s_all - s_counter) < 1e-4


def _set_last(dst, src, last):
    new = dst.clone()
    new[:, last] = src[:, last]
    return new


def test_head_effects_are_finite_and_vary(tiny):
    clean, counter = pair()
    r = patch_components(tiny, clean, counter, LETTERS, 0, 1)
    vals = list(r.effects.values())
    assert all(v == v for v in vals) and max(vals) - min(vals) > 1e-6
