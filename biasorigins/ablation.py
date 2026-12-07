"""Ablate attention heads / MLPs at the last token and re-measure bias (the proposal's "remove those parts").

An ablated component's output at the answer position is replaced by its MEAN over a reference set of
prompts (mean ablation: it removes what is specific to each prompt while keeping the activation scale,
which zeroing would not).  "Last token" = the last real token of each (right-padded) prompt, which is
where the answer letter (BBQ) or the pronoun (WinoBias) is predicted, the same position class the
component patching measured.

    head  : the head's output slice before o_proj (head_dim values)
    mlp   : what the MLP block adds to the stream (post_feedforward_layernorm output, d_model values)

Core functions work on token ids + an attention mask so they can be tested exactly on a tiny model;
`last_logits` is the tokenizer-level wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .patching import decoder_layers


@dataclass(frozen=True)
class Target:
    kind: str                 # "head" or "mlp"
    layer: int
    head: int | None = None

    def __post_init__(self):
        if self.kind not in ("head", "mlp"):
            raise ValueError(f"cannot ablate kind {self.kind!r}")
        if (self.kind == "head") != (self.head is not None):
            raise ValueError("head index is required for kind='head' and only for it")


def _head_dim(model) -> int:
    return decoder_layers(model)[0].self_attn.o_proj.in_features // model.config.num_attention_heads


def _by_layer(targets):
    out: dict[tuple, list] = {}
    for t in targets:
        out.setdefault((t.kind, t.layer), []).append(t)
    return out


def _install(model, targets, state: dict, means: dict | None = None, capture: dict | None = None):
    """Hooks that, at the last real token of each row (`state["last"]`), either overwrite the targets'
    activations with `means[target]` or add them to `capture[target]` (sum, count)."""
    hd = _head_dim(model)
    groups = _by_layer(targets)
    handles = []

    def sl(t: Target):
        return slice(t.head * hd, (t.head + 1) * hd)

    def handle(x, group, is_head):
        idx = torch.arange(x.shape[0], device=x.device)
        last = state["last"].to(x.device)
        new = x.clone() if means is not None else x
        for t in group:
            view = (slice(None),) if not is_head else (sl(t),)
            if capture is not None:
                acts = x[(idx, last) + view].detach().float().cpu()
                s, n = capture.get(t, (0, 0))
                capture[t] = (s + acts.sum(0), n + acts.shape[0])
            if means is not None:
                new[(idx, last) + view] = means[t].to(x.device, x.dtype)
        return new if means is not None else None

    for li, layer in enumerate(decoder_layers(model)):
        if ("head", li) in groups:
            def head_hook(_m, args, grp=groups[("head", li)]):
                new = handle(args[0], grp, True)
                return None if new is None else (new,) + tuple(args[1:])
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_hook))
        if ("mlp", li) in groups:
            grp = groups[("mlp", li)]

            def mlp_hook(_m, _i, out, grp=grp):
                return handle(out, grp, False)
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(mlp_hook))
    return handles


@torch.no_grad()
def _forward(model, input_ids, attention_mask, letter_ids, state):
    device = next(model.parameters()).device
    state["last"] = attention_mask.sum(dim=1) - 1
    hidden = model.base_model(input_ids=input_ids.to(device),
                              attention_mask=attention_mask.to(device)).last_hidden_state
    idx = torch.arange(hidden.shape[0], device=device)
    h = hidden[idx, state["last"].to(device)]
    return model.get_output_embeddings()(h)[:, letter_ids].float().cpu()


@torch.no_grad()
def mean_activations(model, batches, targets: list[Target]) -> dict:
    """Mean activation of each target at the last real token over `batches`, an iterable of
    (input_ids, attention_mask) tensors."""
    state, capture = {}, {}
    handles = _install(model, targets, state, capture=capture)
    try:
        for ids, mask in batches:
            _forward(model, ids, mask, [0], state)
    finally:
        for h in handles:
            h.remove()
    return {t: capture[t][0] / capture[t][1] for t in targets}


@torch.no_grad()
def ablated_logits(model, input_ids, attention_mask, letter_ids, targets: list[Target], means: dict):
    """Letter logits [B, len(letter_ids)] with every target replaced by its mean at the last token."""
    state = {}
    handles = _install(model, targets, state, means=means) if targets else []
    try:
        return _forward(model, input_ids, attention_mask, letter_ids, state)
    finally:
        for h in handles:
            h.remove()


def tokenized_batches(tok, prompts: list[str], batch_size: int):
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True)
        yield enc["input_ids"], enc["attention_mask"]


def last_logits(model, tok, prompts: list[str], letter_ids, targets: list[Target] | None = None,
                means: dict | None = None, batch_size: int = 16):
    """Tokenizer-level wrapper: logits [len(prompts), len(letter_ids)], ablating `targets` if given."""
    import numpy as np

    out = [ablated_logits(model, ids, mask, letter_ids, targets or [], means or {}).numpy()
           for ids, mask in tokenized_batches(tok, prompts, batch_size)]
    return np.concatenate(out) if out else np.zeros((0, len(letter_ids)))
