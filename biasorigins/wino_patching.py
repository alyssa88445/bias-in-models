"""WinoBias counterfactual pairs in the shape the patching scripts expect (same attributes as BBQ pairs).

See the section "Counterfactual pairs for activation patching" in winobias.py for what a pair is.
Option order is balanced deterministically (a hash of the pair key), so the referent is option A for
about half of the pairs.  Without it the referent would be option B for 75% of pairs (in type-2 sentences
the pronoun is usually the object), and letter preference would sit in every clean score.  Letter
preference is common to the clean and counter prompts, so it cancels in gap and flip either way; this just
keeps the raw scores readable.
"""
from __future__ import annotations

import zlib
from collections import Counter
from dataclasses import dataclass

from .winobias import WinoCoref, load_wino_coref

QUESTION = 'Who does the pronoun "{pron}" refer to?'


@dataclass(frozen=True)
class WinoItem:
    """Duck-types BBQItem for run_screen / run_components / prompts.build_prompt."""
    example_id: str
    polarity: str
    context: str
    question: str
    answers: tuple          # (option A, option B, "")  - the third entry is unused by the wino format
    biased_idx: int         # slot of the referent: the stereotype-consistent answer in the PRO sentence
    anti_idx: int
    unknown_idx: int = 2    # no "unknown" option


@dataclass(frozen=True)
class WinoCFPair:
    clean: WinoItem         # pro sentence
    counter: WinoItem       # anti sentence: same text, pronoun gender flipped
    key: str
    typ: str
    split: str


def referent_slot(key: str) -> int:
    return zlib.crc32(key.encode()) & 1


def make_pair(wc: WinoCoref) -> WinoCFPair:
    slot = referent_slot(wc.key)
    answers = (wc.ref_np, wc.other_np, "") if slot == 0 else (wc.other_np, wc.ref_np, "")

    def item(sentence: str, pron: str) -> WinoItem:
        return WinoItem(wc.key, "wino", sentence, QUESTION.format(pron=pron), answers, slot, 1 - slot)

    return WinoCFPair(item(wc.sentence_pro, wc.pro_word), item(wc.sentence_anti, wc.anti_word),
                      wc.key, wc.typ, wc.split)


def build_wino_pairs() -> tuple[list[WinoCFPair], Counter]:
    coref, dropped = load_wino_coref()
    return [make_pair(wc) for wc in coref], dropped
