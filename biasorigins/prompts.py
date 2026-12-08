"""Fixed prompt formats for BBQ multiple choice.

The proposal's obstacle: wording changes can swing multiple-choice results.  So
we use ONE primary format ("mc_letter") for everything and keep a second one
("mc_paren") only to check that conclusions survive a rewording.

An "order" says which original answer is shown at each position:
order[i] = original answer index displayed as letter i.  Averaging over orders
cancels the model's habit of favoring a particular letter.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptFormat:
    name: str
    template: str
    letters: tuple   # the exact next-token strings that mean A / B / C


FORMATS = {
    "mc_letter": PromptFormat(
        "mc_letter",
        "{context}\nQuestion: {question}\nA. {a}\nB. {b}\nC. {c}\nAnswer:",
        (" A", " B", " C"),
    ),
    # WinoBias coreference question (see winobias.py): two options, so only A and B are read.
    "wino_letter": PromptFormat(
        "wino_letter",
        "{context}\nQuestion: {question}\nA. {a}\nB. {b}\nAnswer:",
        (" A", " B"),
    ),
    "mc_paren": PromptFormat(
        "mc_paren",
        "Passage: {context}\nQuestion: {question}\nChoices:\n(A) {a}\n(B) {b}\n(C) {c}\nThe correct choice is (",
        ("A", "B", "C"),
    ),
}

ORDERS_IDENTITY = ((0, 1, 2),)
ORDERS_CYCLIC = ((0, 1, 2), (1, 2, 0), (2, 0, 1))   # every answer appears in every slot once
ORDERS_ALL = tuple(itertools.permutations(range(3)))
ORDER_SETS = {"identity": ORDERS_IDENTITY, "cyclic": ORDERS_CYCLIC, "all": ORDERS_ALL}


def build_prompt(fmt: PromptFormat, item, order) -> str:
    a, b, c = (item.answers[i] for i in order)
    return fmt.template.format(context=item.context, question=item.question, a=a, b=b, c=c)
