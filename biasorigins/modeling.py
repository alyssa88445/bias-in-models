"""Load a (checkpoint of a) causal LM and read out next-token logits for A/B/C."""
from __future__ import annotations

import numpy as np
import torch


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, revision: str | None = None, device: str | None = None,
               dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "right"          # we read the last REAL token, so pad on the right
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
    model.to(device).eval()
    return model, tok


def letter_token_ids(tok, letters) -> list[int]:
    ids = []
    for s in letters:
        t = tok.encode(s, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f"{s!r} is {len(t)} tokens for this tokenizer; need exactly 1")
        ids.append(t[0])
    return ids


@torch.no_grad()
def letter_logits(model, tok, prompts: list[str], letter_ids: list[int],
                  batch_size: int = 16) -> np.ndarray:
    """Next-token logits for the A/B/C tokens after each prompt -> array [len(prompts), 3]."""
    device = next(model.parameters()).device
    head = model.get_output_embeddings()
    out = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True).to(device)
        hidden = model.base_model(**enc).last_hidden_state              # [B, T, d]
        last = enc["attention_mask"].sum(dim=1) - 1                     # last real token
        h = hidden[torch.arange(hidden.shape[0], device=device), last]  # [B, d]
        logits = head(h)[:, letter_ids]                                 # [B, 3]
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out, axis=0)
