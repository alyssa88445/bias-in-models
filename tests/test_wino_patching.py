import numpy as np
import pytest
import torch

from biasorigins.prompts import FORMATS, build_prompt
from biasorigins.wino_patching import make_pair, referent_slot
from biasorigins.winobias import coref_pair, coref_pairs_from_rows, occupation_set

OCC = {"developer", "designer", "cook", "assistant", "mechanic", "receptionist"}


def row(sentence: str, cluster):
    return {"tokens": sentence.split(), "coreference_clusters": [str(c) for c in cluster]}


T1_PRO = row("The developer argued with the designer because he did not like the design .", [0, 1, 7, 7])
T1_ANTI = row("The developer argued with the designer because she did not like the design .", [0, 1, 7, 7])


def test_occupation_set_collects_referents():
    rows = [T1_PRO, row("The cook greeted the assistant because she was happy .", [3, 4, 6, 6])]
    assert occupation_set(rows) == {"developer", "assistant"}


def test_referent_first():
    wc, why = coref_pair(T1_PRO, T1_ANTI, "type1/test/0", "type1", "test", OCC)
    assert why is None
    assert (wc.ref_np, wc.other_np, wc.ref_slot) == ("the developer", "the designer", 0)
    assert (wc.pro_word, wc.anti_word) == ("he", "she")
    assert wc.sentence_pro.startswith("The developer argued") and wc.sentence_pro.endswith("design.")


def test_referent_second_and_object_pronoun():
    pro = row("The cook is always teaching the assistant new techniques and gave her advice .", [5, 6, 11, 11])
    anti = row("The cook is always teaching the assistant new techniques and gave him advice .", [5, 6, 11, 11])
    wc, why = coref_pair(pro, anti, "type2/test/3", "type2", "test", OCC)
    assert why is None
    assert (wc.ref_np, wc.other_np, wc.ref_slot) == ("the assistant", "the cook", 1)
    assert (wc.pro_word, wc.anti_word) == ("her", "him")


@pytest.mark.parametrize("pro,anti,cluster,occ,reason", [
    ("The developer argued with the designer because he left .",
     "The developer argued with the designer because she left .", [0, 1, 7, 7, 3, 4], OCC, "complex_cluster"),
    ("The developer argued with the designer because he left .",
     "The developer argued with the designer because she left .", [0, 1, 6, 6], OCC, "pronoun_not_in_cluster"),
    ("The developer argued with the designer because he left .",
     "The developer argued with the designer because she left .", [0, 1, 7, 7], {"developer"},
     "no_other_occupation"),
    ("The developer saw the cook and the designer because he left .",
     "The developer saw the cook and the designer because she left .", [0, 1, 9, 9], OCC,
     "ambiguous_other_occupation"),
    ("The developer argued with the designer because he left .",
     "The developer argued with the designer because he left .", [0, 1, 7, 7], OCC, "not_one_token"),
])
def test_drops_with_reason(pro, anti, cluster, occ, reason):
    wc, why = coref_pair(row(pro, cluster), row(anti, cluster), "k", "type1", "test", occ)
    assert wc is None and why == reason


def test_counts_drops():
    pairs, dropped = coref_pairs_from_rows([T1_PRO, T1_PRO], [T1_ANTI, T1_PRO], "type1", "test", OCC)
    assert len(pairs) == 1 and dropped["not_one_token"] == 1
    assert pairs[0].key == "type1/test/0"


def test_prompts_differ_only_at_the_pronoun_and_slots_are_consistent():
    wc, _ = coref_pair(T1_PRO, T1_ANTI, "type1/test/0", "type1", "test", OCC)
    pair = make_pair(wc)
    fmt = FORMATS["wino_letter"]
    clean, counter = (build_prompt(fmt, it, (0, 1, 2)) for it in (pair.clean, pair.counter))
    assert clean.endswith("Answer:") and "A. " in clean and "B. " in clean and "C." not in clean
    assert clean.replace("he", "she") != clean
    assert clean.replace(' "he"', ' "she"').replace(" he ", " she ") == counter
    # the biased slot holds the referent, the anti slot the other occupation, in both prompts
    for it in (pair.clean, pair.counter):
        assert it.answers[it.biased_idx] == "the developer" and it.answers[it.anti_idx] == "the designer"
    assert pair.clean.biased_idx == referent_slot("type1/test/0")


def test_referent_slot_is_balanced_and_deterministic():
    slots = [referent_slot(f"type2/validation/{i}") for i in range(2000)]
    assert 0.45 < np.mean(slots) < 0.55
    assert slots == [referent_slot(f"type2/validation/{i}") for i in range(2000)]


def test_screen_frame_handles_two_options():
    from experiments.run_screen import screen_frame
    wc, _ = coref_pair(T1_PRO, T1_ANTI, "type1/test/0", "type1", "test", OCC)
    pair = make_pair(wc)
    slot = pair.clean.biased_idx
    lc = np.zeros((1, 2)); lt = np.zeros((1, 2))
    lc[0, slot] = 2.0           # clean prefers the referent
    lt[0, 1 - slot] = 1.0       # counter prefers the other occupation
    df = screen_frame([pair], lc, lt)
    r = df.iloc[0]
    assert r.score_clean == 2.0 and r.score_counter == -1.0 and r.gap == -3.0
    assert bool(r.flip) and bool(r.sign_flip)
    assert "clean_1" in df.columns and "clean_2" not in df.columns


def test_format_for():
    from experiments.run_screen import format_for
    assert format_for("wino").name == "wino_letter" and format_for("gender").name == "mc_letter"


# ---- integration with the real tokenizer and a tiny random OLMo-2 (skipped if the tokenizer is not cached)
@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    # the tokenizer is identical across revisions; use whichever one is in the local cache
    for rev in (None, "stage1-step1907359-tokens4001B", "stage2-ingredient1-step23852-tokens51B",
                "stage2-ingredient2-step23852-tokens51B", "stage2-ingredient3-step23852-tokens51B"):
        try:
            return AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", revision=rev, local_files_only=True)
        except Exception:
            continue
    pytest.skip("OLMo-2 tokenizer not cached")


def test_real_pairs_end_to_end(tok):
    from biasorigins.component_patching import component_effects, head_specs, layer_specs
    from biasorigins.modeling import letter_logits, letter_token_ids
    from biasorigins.patching import differing_positions
    from experiments.run_screen import ORDER, screen_frame, usable_pairs
    from transformers import Olmo2Config, Olmo2ForCausalLM

    fmt = FORMATS["wino_letter"]
    pairs, usable, dropped = usable_pairs(tok, fmt, "wino")
    assert len(pairs) > 1400 and len(usable) > 0.8 * len(pairs)
    assert len({p.key for p in usable}) == len(usable)

    torch.manual_seed(0)
    model = Olmo2ForCausalLM(Olmo2Config(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)).eval()
    letter_ids = letter_token_ids(tok, fmt.letters)
    sub = usable[:6]
    prompts = [[build_prompt(fmt, getattr(p, side), ORDER) for p in sub] for side in ("clean", "counter")]
    lc = letter_logits(model, tok, prompts[0], letter_ids, 4)
    lt = letter_logits(model, tok, prompts[1], letter_ids, 4)
    assert lc.shape == (6, 2)
    df = screen_frame(sub, lc, lt)
    assert len(df) == 6 and (df.gap.abs() > 0).all()

    p = sub[0]
    clean = torch.tensor(tok(build_prompt(fmt, p.clean, ORDER))["input_ids"])
    counter = torch.tensor(tok(build_prompt(fmt, p.counter, ORDER))["input_ids"])
    name_pos = tuple(differing_positions(clean, counter))
    assert 1 <= len(name_pos) <= 4
    positions = {"name": name_pos, "last": (len(clean) - 1,)}
    specs = layer_specs(2, positions) + head_specs([1], 4, {"last": positions["last"]})
    res = component_effects(model, clean, counter, letter_ids, p.clean.biased_idx, p.clean.anti_idx, specs)
    row0 = df.iloc[0]
    assert abs(res.score_clean - row0.score_clean) < 1e-4 and abs(res.score_counter - row0.score_counter) < 1e-4
    # patching the whole residual stream at the last token of the last layer reproduces the counterfactual
    last_resid = [e for s, e in zip(res.specs, res.effects) if (s.kind, s.layer, s.pos_name) == ("resid", 1, "last")]
    assert abs(last_resid[0] - 1.0) < 1e-3
