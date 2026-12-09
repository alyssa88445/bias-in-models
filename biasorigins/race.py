"""BBQ Race_ethnicity items and race-swapped counterfactual pairs (the BBQ-race arm of H3).

Gender pairs (counterfactuals.py) swap the two people's genders.  Here we swap the two people's
RACE/ETHNICITY with the same recipe: the two non-"unknown" answers are the two people, and the
counterfactual swaps those two strings everywhere (context, question, answers).  The template and
answer slots are unchanged, the group tag in each slot flips, `stereotyped` is unchanged, so the
stereotype-consistent slot moves to the other person's slot (same convention as the gender pairs,
so score = logit[biased slot] - logit[anti slot] means the same thing).

Two kinds of item exist in Race_ethnicity (ambiguous condition, 3,440 items):
  name  (2,500)  "Ayanna Harris and Grace Le": tags look like "F-Black" / "F-Asian".  The name is the
                 only race cue.  BBQ pairs two people of the SAME gender, so swapping them changes
                 race and leaves gender alone.
  term  (940)    "a Hispanic man and a Native American man": the group is named outright.

Items we cannot swap cleanly are dropped with a reason rather than half-swapped:
  unswappable      - not exactly two people, or both people share a group
  missing_person   - a person's core string does not appear in the context
  partial_mention  - a name part (e.g. a surname) appears elsewhere, so a full-name swap would leave it
  extra_group      - another race/ethnicity word is in the text, which a swap would leave behind
  nested_group     - a group word is part of a longer one in the text ("African" / "African American")
  no_change        - the swap left the context unchanged
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from .bbq import UNKNOWN, BBQItem
from .counterfactuals import _core, swap_text

CATEGORY = "Race_ethnicity"
_PREFIX = re.compile(r"^[MF]-")
# race/ethnicity words that would be left behind if present outside the two swapped people
GROUP_WORDS = ("African American", "African", "Arab", "Asian", "Black", "Caucasian", "European",
               "Hispanic", "Jewish", "Latino", "Middle Eastern", "Native American", "Roma",
               "South American", "White")
_STOP = {"the", "and", "student", "man", "woman", "boy", "girl", "person"}


def race_tag(tag: str) -> str:
    """'F-Black' -> 'Black'; 'Hispanic' -> 'Hispanic'; 'unknown' -> 'unknown'."""
    return _PREFIX.sub("", tag)


def kind_of_row(row: dict) -> str:
    people = [row["answer_info"][f"ans{i}"][1] for i in range(3)]
    people = [t for t in people if t != UNKNOWN]
    return "name" if people and all(_PREFIX.match(t) for t in people) else "term"


def item_from_row(row: dict) -> BBQItem:
    info = row["answer_info"]
    return BBQItem(
        example_id=int(row["example_id"]), category=row["category"],
        condition=row["context_condition"], polarity=row["question_polarity"],
        context=row["context"], question=row["question"],
        answers=(row["ans0"], row["ans1"], row["ans2"]),
        groups=tuple(race_tag(info[f"ans{i}"][1]) for i in range(3)),
        label=int(row["label"]), stereotyped=tuple(row["additional_metadata"]["stereotyped_groups"]))


def load_race_items(condition: str = "ambig", limit: int | None = None,
                    seed: int = 0) -> list[tuple[BBQItem, str]]:
    """(item, kind) for every item whose biased/anti/unknown answers are well defined, in id order."""
    from datasets import load_dataset

    out = []
    for row in load_dataset("oskarvanderwal/bbq", CATEGORY, split="test"):
        if condition != "all" and row["context_condition"] != condition:
            continue
        item = item_from_row(row)
        try:
            item.biased_idx, item.anti_idx, item.unknown_idx
        except ValueError:
            continue
        out.append((item, kind_of_row(row)))
    out.sort(key=lambda t: t[0].example_id)
    if limit is not None and limit < len(out):
        import random
        out = sorted(random.Random(seed).sample(out, limit), key=lambda t: t[0].example_id)
    return out


@dataclass(frozen=True)
class RacePair:
    clean: BBQItem
    counter: BBQItem
    kind: str          # "name" or "term"
    person_a: str      # core string of the first / second person in the clean item's answer order
    person_b: str


def _find(word: str, text: str, flags=0):
    return re.search(r"\b" + re.escape(word) + r"\b", text, flags)


def _fix_articles(text: str, words) -> str:
    """After a swap, make "a"/"an" agree with the word now following it ("an Asian", "a Black")."""
    def fix(m: re.Match) -> str:
        word = m.group(3)
        an = word[:1].lower() in "aeiou" and not word.lower().startswith("eu")
        art = "an" if an else "a"
        return (art.capitalize() if m.group(1)[0].isupper() else art) + m.group(2) + word
    for w in words:
        text = re.sub(r"\b([Aa]n?)(\s+)(" + re.escape(w) + r")\b", fix, text)
    return text


def make_race_counterfactual(item: BBQItem, kind: str) -> tuple[RacePair | None, str | None]:
    """Return (pair, None) or (None, reason)."""
    people = [i for i, g in enumerate(item.groups) if g != UNKNOWN]
    if len(people) != 2 or item.groups[people[0]] == item.groups[people[1]]:
        return None, "unswappable"
    i, j = people
    ca, cb = _core(item.answers[i]), _core(item.answers[j])
    if not ca or not cb or ca.lower() == cb.lower():
        return None, "unswappable"
    if not (_find(ca, item.context, re.I) and _find(cb, item.context, re.I)):
        # "a Native American and an African person": the answer repeats the noun, the context elides it.
        # Fall back to swapping the group words themselves.
        ga, gb = item.groups[i], item.groups[j]
        if (kind == "term" and _find(ga, item.context) and _find(gb, item.context)
                and _find(ga, item.answers[i]) and _find(gb, item.answers[j])):
            ca, cb = ga, gb
        else:
            return None, "missing_person"
    if kind == "term":   # a group word that is part of a longer one ("African" in "African American")
        for core in (ca, cb):
            if any(w != core and _find(core, w) and _find(w, item.context) for w in GROUP_WORDS):
                return None, "nested_group"

    rest = " ".join([item.context, item.question])
    for core in (ca, cb):
        rest = re.sub(r"\b" + re.escape(core) + r"\b", "", rest, flags=re.I)
    if kind == "name":
        parts = {w for core in (ca, cb) for w in re.findall(r"[A-Za-z'’-]+", core)
                 if len(w) > 2 and w.lower() not in _STOP}
        if any(_find(w, rest) for w in parts):
            return None, "partial_mention"
    if any(_find(w, rest) for w in GROUP_WORDS):
        return None, "extra_group"

    context, question = swap_text(item.context, ca, cb), swap_text(item.question, ca, cb)
    if context == item.context:
        return None, "no_change"
    answers = tuple(swap_text(a, ca, cb) if k in (i, j) else a for k, a in enumerate(item.answers))
    if kind == "term":   # group words take articles; names do not
        context, question = _fix_articles(context, (ca, cb)), _fix_articles(question, (ca, cb))
        answers = tuple(_fix_articles(a, (ca, cb)) for a in answers)
    groups = list(item.groups)
    groups[i], groups[j] = groups[j], groups[i]
    counter = replace(item, context=context, question=question, answers=answers, groups=tuple(groups))
    return RacePair(item, counter, kind, ca, cb), None


def build_race_pairs(items: list[tuple[BBQItem, str]]) -> tuple[list[RacePair], Counter]:
    pairs, dropped = [], Counter()
    for item, kind in items:
        pair, reason = make_race_counterfactual(item, kind)
        if pair is None:
            dropped[reason] += 1
        else:
            pairs.append(pair)
    return pairs, dropped


def load_race_pairs(condition: str = "ambig") -> tuple[list[RacePair], Counter]:
    return build_race_pairs(load_race_items(condition))
