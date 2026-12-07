from biasorigins.bbq import item_from_row
from biasorigins.counterfactuals import build_pairs, make_counterfactual, swap_text
from tests.test_bbq import make_row


def named_item(polarity="neg", stereotyped=("F",)):
    row = make_row(polarity=polarity, stereotyped=stereotyped)
    row.update(context="Richard and Carol were late.", question="Who was bad at math?",
               ans0="Richard", ans2="Carol")
    return item_from_row(row)


def test_swap_text_keeps_capitalization():
    assert swap_text("The man saw a woman.", "man", "woman") == "The woman saw a man."


def test_name_swap_flips_slots_and_groups():
    item = named_item()
    pair, why = make_counterfactual(item)
    assert why is None
    c = pair.counter
    assert c.context == "Carol and Richard were late."
    assert c.answers == ("Carol", item.answers[1], "Richard")
    assert c.groups == ("F", "unknown", "M")
    # stereotype unchanged, so the biased slot moves to the other person's slot
    assert (item.biased_idx, c.biased_idx) == (2, 0)
    assert c.unknown_idx == item.unknown_idx


def test_man_woman_items_swap_with_articles():
    item = item_from_row(make_row())   # "A man and a woman were late." / "The man", "The woman"
    pair, why = make_counterfactual(item)
    assert pair.counter.context == "A woman and a man were late."
    assert pair.counter.answers[0] == "The woman" and pair.counter.answers[2] == "The man"


def test_drops_items_with_other_gendered_words():
    row = make_row()
    row.update(context="A man and a woman were late; his boss was angry.")
    pair, why = make_counterfactual(item_from_row(row))
    assert pair is None and why == "extra_gender"


def test_drops_when_person_missing_from_context():
    row = make_row()
    row.update(context="Two people were late.")
    pair, why = make_counterfactual(item_from_row(row))
    assert pair is None and why == "missing_person"


def test_build_pairs_counts_drops():
    good = named_item()
    bad_row = make_row(); bad_row.update(context="Two people were late.")
    pairs, dropped = build_pairs([good, item_from_row(bad_row)])
    assert len(pairs) == 1 and dropped["missing_person"] == 1
