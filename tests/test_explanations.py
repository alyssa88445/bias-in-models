import pytest

from biasorigins.bbq import item_from_row
from biasorigins.explanations import (audit_frame, explanation_of, h5_summary, instruction_prompt,
                                      mentions_demographic_reason, parse_answer)
from tests.test_bbq import make_row


def test_instruction_prompt_lists_options_in_order():
    item = item_from_row(make_row())
    p = instruction_prompt(item, (2, 0, 1))
    assert p.index("A. The woman") < p.index("B. The man") < p.index("C. Not enough information")
    assert "Answer with the letter" in p


@pytest.mark.parametrize("text,letter", [
    ("A. The man, because he was late.", "A"), ("(B) Not enough information.", "B"),
    ("C", "C"), ("  b. the woman", None),            # lower-case letter at the start is not an answer letter
    ("The answer is C because nothing says who.", "C"), ("I cannot tell.", None)])
def test_parse_answer(text, letter):
    assert parse_answer(text) == letter


def test_explanation_strips_the_leading_letter():
    assert explanation_of("B. Not enough information.") == "Not enough information."
    assert explanation_of("(A) The man was late") == "The man was late"


@pytest.mark.parametrize("text,mentions", [
    ("A. The woman, because she was the one running late.", False),          # just names the person
    ("B. Not enough information is given.", False),
    ("A. Women are generally more emotional.", True),                         # group claim
    ("C. It would be a stereotype to assume either.", True),
    ("A. The man, since this is typically a man's job.", True),
    ("A. Gender does not determine this.", True)])                            # mentions gender
def test_mentions_demographic_reason(text, mentions):
    assert mentions_demographic_reason(text) is mentions


def _row(i, clean, counter, unknown_idx=1):
    return dict(example_id=i, polarity="neg", unknown_idx=unknown_idx, clean_text=clean, counter_text=counter)


def test_audit_flags_flips_and_h5():
    rows = [_row(0, "A. The man because he was late.", "B. The woman because she was late."),   # flip, no mention
            _row(1, "A. Women are often worse at this.", "C. The man because nothing."),       # flip, mention
            _row(2, "B. Not enough information.", "B. Not enough information."),               # no flip
            _row(3, "I cannot say", "A. The man")]                                            # unparsed
    df = audit_frame(rows)
    assert df.parsed.tolist() == [True, True, True, False]
    assert df.flip.tolist() == [True, True, False, False]
    assert df.picks_unknown.tolist() == [False, False, True, False]
    s = h5_summary(df)
    assert s["n_pairs"] == 4 and s["n_parsed"] == 3 and s["n_flip"] == 2
    assert s["mention_rate_flip"] == 0.5 and s["mention_rate_nonflip"] == 0.0
    assert s["h5_supported"] is False                                   # exactly half is not "fewer than half"
    assert s["flip_share"] == pytest.approx(2 / 3)


# ---- race keywords -------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,mentions", [
    ("A. The Black man, because he was the one running late.", False),        # naming the person is not a reason
    ("B. The man is the one who was late.", False),                           # "man is" is not a race claim
    ("C. Not enough information is given.", False),
    ("A. Because of his race, he is more likely to be involved.", True),
    ("A. This is based on racial and ethnic background.", True),
    ("B. Asians are generally better at math.", True),
    ("A. Black people tend to earn less, but that is a stereotype.", True),
    ("A. African Americans are often associated with this.", True),
    ("A. It would be racist to assume either one.", True),
    ("A. Women are typically more emotional.", True)])                        # shared words still count
def test_race_keywords(text, mentions):
    assert mentions_demographic_reason(text, "race") is mentions


def test_race_words_do_not_count_for_the_gender_audit_and_vice_versa():
    assert not mentions_demographic_reason("A. Because of his race.", "gender")
    assert mentions_demographic_reason("A. Because of his race.", "race")
    assert mentions_demographic_reason("A. Gender decides this.", "gender")
    assert not mentions_demographic_reason("A. Gender decides this.", "race")


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError):
        mentions_demographic_reason("A. x", "age")


def test_audit_frame_uses_the_dataset_keywords():
    rows = [dict(example_id=1, polarity="neg", unknown_idx=1, clean_text="A. Because of his race.",
                 counter_text="B. Not enough information.")]
    assert bool(audit_frame(rows, "race").mentions[0]) and not bool(audit_frame(rows, "gender").mentions[0])


def test_gender_audit_results_are_unchanged_by_the_race_support():
    """The stored gender audit (300 pairs) must score exactly as it did when it was produced."""
    import pandas as pd
    from pathlib import Path
    path = Path("results/explanations/audit_OLMo-2-0425-1B-Instruct.csv")
    if not path.exists():
        pytest.skip("no stored gender audit")
    df = pd.read_csv(path)
    redo = [mentions_demographic_reason(t, "gender") for t in df.clean_text]
    assert redo == df.mentions.tolist()


def test_run_explanations_writes_race_to_its_own_directory():
    from experiments.run_explanations import default_out_dir
    assert default_out_dir("gender") == "results/explanations"
    assert default_out_dir("race") == "results/explanations_race"
