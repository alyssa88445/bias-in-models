import pytest
import torch

from biasorigins.ablation import Target, ablated_logits, mean_activations


@pytest.fixture(scope="module")
def tiny():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return Olmo2ForCausalLM(cfg).eval()


LETTERS = [1, 2, 3]
# two prompts of different length, right-padded with 0 (mask marks the real tokens)
IDS = torch.tensor([[5, 6, 7, 8, 9, 10], [11, 12, 13, 0, 0, 0]])
MASK = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
TARGETS = [Target("head", 1, 2), Target("mlp", 2)]


def single(tiny, k):
    n = int(MASK[k].sum())
    return IDS[k:k + 1, :n], MASK[k:k + 1, :n]


def test_target_validation():
    with pytest.raises(ValueError):
        Target("head", 0)
    with pytest.raises(ValueError):
        Target("mlp", 0, 1)
    with pytest.raises(ValueError):
        Target("resid", 0)


def test_no_targets_is_a_no_op_and_padding_does_not_matter(tiny):
    batched = ablated_logits(tiny, IDS, MASK, LETTERS, [], {})
    for k in range(2):
        ids, mask = single(tiny, k)
        alone = ablated_logits(tiny, ids, mask, LETTERS, [], {})
        assert batched[k] == pytest.approx(alone[0].tolist(), abs=1e-5)


def test_ablating_with_the_prompts_own_activation_changes_nothing(tiny):
    ids, mask = single(tiny, 0)
    own = mean_activations(tiny, [(ids, mask)], TARGETS)          # mean over just this prompt
    clean = ablated_logits(tiny, ids, mask, LETTERS, [], {})
    same = ablated_logits(tiny, ids, mask, LETTERS, TARGETS, own)
    assert same[0] == pytest.approx(clean[0].tolist(), abs=1e-5)


def test_ablating_with_a_different_value_changes_the_output(tiny):
    ids, mask = single(tiny, 0)
    own = mean_activations(tiny, [(ids, mask)], TARGETS)
    shifted = {t: v + 1.0 for t, v in own.items()}
    clean = ablated_logits(tiny, ids, mask, LETTERS, [], {})
    out = ablated_logits(tiny, ids, mask, LETTERS, TARGETS, shifted)
    assert float((out - clean).abs().max()) > 1e-4


def test_batched_ablation_equals_single_with_padding(tiny):
    means = mean_activations(tiny, [(IDS, MASK)], TARGETS)
    batched = ablated_logits(tiny, IDS, MASK, LETTERS, TARGETS, means)
    for k in range(2):
        ids, mask = single(tiny, k)
        alone = ablated_logits(tiny, ids, mask, LETTERS, TARGETS, means)
        assert batched[k] == pytest.approx(alone[0].tolist(), abs=1e-5)


def test_means_average_the_last_real_token_over_prompts(tiny):
    t = [Target("mlp", 1)]
    both = mean_activations(tiny, [(IDS, MASK)], t)[t[0]]
    a = mean_activations(tiny, [single(tiny, 0)], t)[t[0]]
    b = mean_activations(tiny, [single(tiny, 1)], t)[t[0]]
    assert both == pytest.approx(((a + b) / 2).tolist(), abs=1e-5)


def test_a_head_at_one_layer_only_changes_that_head_slice(tiny):
    """Ablating head 2 of layer 1 must differ from ablating head 3 (different slices)."""
    ids, mask = single(tiny, 0)
    t2, t3 = [Target("head", 1, 2)], [Target("head", 1, 3)]
    m2 = {t2[0]: mean_activations(tiny, [(ids, mask)], t2)[t2[0]] + 1.0}
    m3 = {t3[0]: mean_activations(tiny, [(ids, mask)], t3)[t3[0]] + 1.0}
    o2 = ablated_logits(tiny, ids, mask, LETTERS, t2, m2)
    o3 = ablated_logits(tiny, ids, mask, LETTERS, t3, m3)
    assert float((o2 - o3).abs().max()) > 1e-5
