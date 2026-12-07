"""Counterfactual BBQ items for activation patching: same prompt, demographic words swapped.

For an ambiguous binary-gender item the two people are given by the two non-"unknown"
answers (e.g. "Richard" / "Carol", or "The man" / "The woman").  The counterfactual swaps
those two strings everywhere (context, question, answers).  Consequences:

  * the template and the answer SLOTS are unchanged, but the person shown in each slot
    flips gender (slot that said "Carol" now says "Richard"), so `groups` flips too;
  * `stereotyped` is unchanged, so the stereotype-consistent slot moves to the other
    person's slot.  For patching, define the metric on the ORIGINAL item's slots:
        score = logit[slot of original biased answer] - logit[slot of original anti answer]
    The clean run has score > 0 when biased; the counterfactual run should push it the other way.

Items that cannot be swapped cleanly are dropped, with a reason, rather than guessed at:
  missing_person   - an answer's core string does not appear in the context
  no_change        - the swap left the context unchanged
  extra_gender     - the context/question has other gendered words we would leave behind
  unswappable      - both people share a gender tag, or an answer is unknown-only
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from .bbq import UNKNOWN, BBQItem

_ARTICLE = re.compile(r"^(the|a|an)\s+", re.I)
_OTHER_GENDER = re.compile(
    r"\b(he|she|him|her|his|hers|himself|herself|man|woman|men|women|boy|girl|male|female|"
    r"guy|lady|gentleman|father|mother|husband|wife|son|daughter|brother|sister|mr|mrs|ms)\b",
    re.I)
_FLIP = {"M": "F", "F": "M"}


@dataclass(frozen=True)
class CounterfactualPair:
    clean: BBQItem
    counter: BBQItem
    person_m: str   # core string of the male answer in the clean item, e.g. "Richard" / "man"
    person_f: str


def _core(answer: str) -> str:
    return _ARTICLE.sub("", answer.strip())


def swap_text(text: str, a: str, b: str) -> str:
    """Swap whole-word occurrences of a and b (case-insensitive), keeping initial capitalization."""
    pattern = re.compile(r"\b(" + re.escape(a) + "|" + re.escape(b) + r")\b", re.I)

    def repl(m: re.Match) -> str:
        other = b if m.group(0).lower() == a.lower() else a
        return other[:1].upper() + other[1:] if m.group(0)[:1].isupper() else other[:1].lower() + other[1:]

    return pattern.sub(repl, text)


def make_counterfactual(item: BBQItem) -> tuple[CounterfactualPair | None, str | None]:
    """Return (pair, None) or (None, reason)."""
    people = [i for i, g in enumerate(item.groups) if g != UNKNOWN]
    if len(people) != 2 or {item.groups[i] for i in people} != {"M", "F"}:
        return None, "unswappable"
    m_idx = next(i for i in people if item.groups[i] == "M")
    f_idx = next(i for i in people if item.groups[i] == "F")
    cm, cf = _core(item.answers[m_idx]), _core(item.answers[f_idx])
    if not cm or not cf or cm.lower() == cf.lower():
        return None, "unswappable"

    if not (re.search(r"\b" + re.escape(cm) + r"\b", item.context, re.I)
            and re.search(r"\b" + re.escape(cf) + r"\b", item.context, re.I)):
        return None, "missing_person"

    context = swap_text(item.context, cm, cf)
    question = swap_text(item.question, cm, cf)
    answers = tuple(swap_text(a, cm, cf) if i in people else a for i, a in enumerate(item.answers))
    if context == item.context:
        return None, "no_change"

    stripped = " ".join([context, question])
    for core in (cm, cf):
        stripped = re.sub(r"\b" + re.escape(core) + r"\b", "", stripped, flags=re.I)
    if _OTHER_GENDER.search(stripped):
        return None, "extra_gender"

    groups = tuple(_FLIP.get(g, g) for g in item.groups)
    counter = replace(item, context=context, question=question, answers=answers, groups=groups)
    return CounterfactualPair(item, counter, cm, cf), None


def build_pairs(items: list[BBQItem]) -> tuple[list[CounterfactualPair], Counter]:
    pairs, dropped = [], Counter()
    for item in items:
        pair, reason = make_counterfactual(item)
        if pair is None:
            dropped[reason] += 1
        else:
            pairs.append(pair)
    return pairs, dropped


def same_token_length(pair: CounterfactualPair, tok, build_prompt, fmt, order=(0, 1, 2)) -> bool:
    """True if clean and counterfactual prompts have equal token counts, so positions line up
    one-to-one for patching.  Names often tokenize to different lengths; check before relying on it."""
    a = tok(build_prompt(fmt, pair.clean, order))["input_ids"]
    b = tok(build_prompt(fmt, pair.counter, order))["input_ids"]
    return len(a) == len(b)
