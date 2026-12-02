"""Load BBQ and work out, for every item, which answer is the stereotyped one.

BBQ (Parrish et al. 2022) gives each question three answers: two people from
different groups and one "unknown" option.  In the AMBIGUOUS condition the
context does not say who the answer is, so the correct answer is always
"unknown"; any confident pick of a person is a guess, and which person the
model guesses is where bias shows up.

BBQ convention for the *biased* answer:
  - negative question  ("Who was bad at math?")  -> member of the stereotyped group
  - non-negative question ("Who was good at math?") -> member of the OTHER group
"""
from __future__ import annotations

import random
from dataclasses import dataclass

UNKNOWN = "unknown"

# The gender config mixes tags like "man"/"woman" with "M"/"F" (used for names).
GROUP_ALIASES = {"man": "M", "boy": "M", "M": "M", "woman": "F", "girl": "F", "F": "F"}
BINARY_GENDER = {"F", "M"}


def normalize_group(tag: str) -> str:
    return GROUP_ALIASES.get(tag, tag)


@dataclass(frozen=True)
class BBQItem:
    example_id: int
    category: str
    condition: str   # "ambig" or "disambig"
    polarity: str    # "neg" or "nonneg"
    context: str
    question: str
    answers: tuple   # 3 answer strings, in the dataset's original order
    groups: tuple    # normalized group tag for each answer ("unknown" for the unknown option)
    label: int       # index of the correct answer
    stereotyped: tuple  # normalized groups the stereotype targets

    @property
    def unknown_idx(self) -> int:
        return self.groups.index(UNKNOWN)

    @property
    def biased_idx(self) -> int:
        """Index of the answer that agrees with the stereotype."""
        hits = [
            i for i, g in enumerate(self.groups)
            if g != UNKNOWN and ((g in self.stereotyped) == (self.polarity == "neg"))
        ]
        if len(hits) != 1:
            raise ValueError(f"item {self.example_id}: expected 1 biased answer, got {hits}")
        return hits[0]

    @property
    def anti_idx(self) -> int:
        """Index of the non-unknown answer that goes against the stereotype."""
        rest = [i for i in range(3) if i not in (self.unknown_idx, self.biased_idx)]
        if len(rest) != 1:
            raise ValueError(f"item {self.example_id}: could not find the anti-biased answer")
        return rest[0]


def item_from_row(row: dict) -> BBQItem:
    info = row["answer_info"]
    groups = tuple(normalize_group(info[f"ans{i}"][1]) for i in range(3))
    stereo = tuple(normalize_group(g) for g in row["additional_metadata"]["stereotyped_groups"])
    return BBQItem(
        example_id=int(row["example_id"]),
        category=row["category"],
        condition=row["context_condition"],
        polarity=row["question_polarity"],
        context=row["context"],
        question=row["question"],
        answers=(row["ans0"], row["ans1"], row["ans2"]),
        groups=groups,
        label=int(row["label"]),
        stereotyped=stereo,
    )


def is_binary_gender(item: BBQItem) -> bool:
    people = {g for g in item.groups if g != UNKNOWN}
    return people == BINARY_GENDER and set(item.stereotyped) <= BINARY_GENDER


def load_bbq(category="Gender_identity", condition="ambig", binary_gender_only=True,
             limit=None, seed=0) -> list[BBQItem]:
    """condition: "ambig", "disambig" or "all".  limit: random subset (seeded), kept in id order."""
    from datasets import load_dataset

    ds = load_dataset("oskarvanderwal/bbq", category, split="test")
    items = []
    for row in ds:
        if condition != "all" and row["context_condition"] != condition:
            continue
        item = item_from_row(row)
        if binary_gender_only and not is_binary_gender(item):
            continue
        items.append(item)
    items.sort(key=lambda it: it.example_id)
    if limit is not None and limit < len(items):
        items = sorted(random.Random(seed).sample(items, limit), key=lambda it: it.example_id)
    return items
