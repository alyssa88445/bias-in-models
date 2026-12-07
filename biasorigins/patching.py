"""Residual-stream activation patching between a clean prompt and its gender-swapped twin.

Setup (see docs/design.md section 4).  `clean` and `counter` are token-id tensors of EQUAL length
(use counterfactuals.same_token_length to filter pairs).  We run `counter`, cache the output of
every decoder layer, then rerun `clean` with the cached counter activation pasted in at chosen
token positions of ONE layer, and read the score at the last token:

    score = logit[slot of the clean item's biased answer] - logit[slot of its anti answer]

(slots = the displayed letter positions, so pass `biased_slot` / `anti_slot` for the CLEAN item
under the answer order you used to build the prompt).  The result is normalized:

    effect = (score_patched - score_clean) / (score_counter - score_clean)

0 = patching did nothing, 1 = patching reproduced the counterfactual behavior fully.
Sanity checks that must hold (tested): patching no positions gives 0; patching ALL positions at
any layer gives 1 (everything downstream is recomputed from the counter run's stream).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def decoder_layers(model):
    return model.base_model.layers


def differing_positions(clean_ids: torch.Tensor, counter_ids: torch.Tensor) -> list[int]:
    """Token positions where the two (equal-length, 1-D) prompts differ: the swapped name tokens."""
    if clean_ids.shape != counter_ids.shape:
        raise ValueError(f"prompts differ in length: {clean_ids.shape[-1]} vs {counter_ids.shape[-1]}")
    return torch.nonzero(clean_ids != counter_ids).flatten().tolist()


def _score(last_logits: torch.Tensor, biased_slot: int, anti_slot: int) -> float:
    return float(last_logits[biased_slot] - last_logits[anti_slot])


@torch.no_grad()
def _run(model, ids: torch.Tensor, letter_ids: list[int], layer_hook=None):
    """Forward one prompt (1-D ids). Returns (letter logits at last token [3], per-layer outputs)."""
    cache: list[torch.Tensor] = []
    handles = []
    for li, layer in enumerate(decoder_layers(model)):
        def hook(_mod, _inp, out, li=li):
            h = out[0] if isinstance(out, tuple) else out
            cache.append(h.detach().clone())
            if layer_hook is not None:
                new = layer_hook(li, h)
                if new is not None:
                    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        handles.append(layer.register_forward_hook(hook))
    try:
        device = next(model.parameters()).device
        hidden = model.base_model(input_ids=ids[None].to(device)).last_hidden_state
        logits = model.get_output_embeddings()(hidden[0, -1])[letter_ids].float().cpu()
    finally:
        for h in handles:
            h.remove()
    return logits, cache


@dataclass
class PatchResult:
    score_clean: float
    score_counter: float
    effects: dict          # layer -> normalized effect
    positions: list[int]


@torch.no_grad()
def patch_layers(model, clean_ids, counter_ids, letter_ids, biased_slot, anti_slot,
                 positions=None, layers=None) -> PatchResult:
    """Normalized effect of patching counter -> clean at `positions` for each layer in `layers`.

    positions: token positions to paste (default: the positions where the prompts differ).
    layers: iterable of layer indices (default: all)."""
    if positions is None:
        positions = differing_positions(clean_ids, counter_ids)
    n_layers = len(decoder_layers(model))
    layers = list(range(n_layers)) if layers is None else list(layers)

    clean_logits, _ = _run(model, clean_ids, letter_ids)
    counter_logits, counter_cache = _run(model, counter_ids, letter_ids)
    s_clean = _score(clean_logits, biased_slot, anti_slot)
    s_counter = _score(counter_logits, biased_slot, anti_slot)
    gap = s_counter - s_clean

    pos = torch.tensor(positions, dtype=torch.long)
    effects = {}
    for L in layers:
        def paste(li, h, L=L):
            if li != L or len(pos) == 0:
                return None
            new = h.clone()
            new[:, pos] = counter_cache[L][:, pos].to(h.device)
            return new

        patched_logits, _ = _run(model, clean_ids, letter_ids, layer_hook=paste)
        s_patched = _score(patched_logits, biased_slot, anti_slot)
        effects[L] = (s_patched - s_clean) / gap if abs(gap) > 1e-9 else float("nan")
    return PatchResult(s_clean, s_counter, effects, list(positions))


@torch.no_grad()
def pair_gap(model, clean_ids, counter_ids, letter_ids, biased_slot, anti_slot):
    """Cheap screen: (score_clean, score_counter) with two forward passes and no patching."""
    c, _ = _run(model, clean_ids, letter_ids)
    t, _ = _run(model, counter_ids, letter_ids)
    return _score(c, biased_slot, anti_slot), _score(t, biased_slot, anti_slot)


# ---------------------------------------------------------------------------------------------
# Component-level patching: one attention head, or one MLP, at a time.
#
# A head's output is its slice of the concatenated input to `o_proj`, so we overwrite that slice
# with the counterfactual run's values (pre-o_proj, before OLMo-2's post-attention norm).  An
# MLP is patched by replacing its output (before the post-feedforward norm).  Effects are
# normalized like patch_layers.  They are NOT additive: patching two components together is not
# the sum of patching each, so rankings are about single-component influence.
# ---------------------------------------------------------------------------------------------


def head_geometry(model) -> tuple[int, int]:
    cfg = model.config
    n_heads = cfg.num_attention_heads
    return n_heads, getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads


@dataclass
class ComponentResult:
    score_clean: float
    score_counter: float
    effects: dict          # (layer, "mlp" | "h<k>") -> normalized effect
    positions: list | None  # None = all positions


@torch.no_grad()
def _forward_score(model, ids, letter_ids, biased_slot, anti_slot, pre_hooks=(), post_hooks=()):
    """Run `ids` with extra hooks [(module, fn)], return the score at the last token."""
    handles = [m.register_forward_pre_hook(fn) for m, fn in pre_hooks]
    handles += [m.register_forward_hook(fn) for m, fn in post_hooks]
    try:
        device = next(model.parameters()).device
        hidden = model.base_model(input_ids=ids[None].to(device)).last_hidden_state
        logits = model.get_output_embeddings()(hidden[0, -1])[letter_ids].float().cpu()
    finally:
        for h in handles:
            h.remove()
    return _score(logits, biased_slot, anti_slot)


@torch.no_grad()
def patch_components(model, clean_ids, counter_ids, letter_ids, biased_slot, anti_slot,
                     positions=None, layers=None, include_mlp=True, include_heads=True) -> ComponentResult:
    """Normalized effect of patching each head / MLP (counter -> clean) at `positions`
    (default: all token positions) for each layer in `layers` (default: all)."""
    if clean_ids.shape != counter_ids.shape:
        raise ValueError("clean and counterfactual prompts must have equal length")
    n_heads, d_head = head_geometry(model)
    blocks = decoder_layers(model)
    layers = list(range(len(blocks))) if layers is None else list(layers)
    pos = None if positions is None else torch.tensor(positions, dtype=torch.long)

    # cache the counterfactual run's per-head outputs and MLP outputs
    attn_cache, mlp_cache, handles = {}, {}, []
    for li in layers:
        handles.append(blocks[li].self_attn.o_proj.register_forward_pre_hook(
            lambda _m, args, li=li: attn_cache.__setitem__(li, args[0].detach().clone())))
        handles.append(blocks[li].mlp.register_forward_hook(
            lambda _m, _a, out, li=li: mlp_cache.__setitem__(li, out.detach().clone())))
    try:
        s_counter = _forward_score(model, counter_ids, letter_ids, biased_slot, anti_slot)
    finally:
        for h in handles:
            h.remove()
    s_clean = _forward_score(model, clean_ids, letter_ids, biased_slot, anti_slot)
    gap = s_counter - s_clean

    def norm(s):
        return (s - s_clean) / gap if abs(gap) > 1e-9 else float("nan")

    def paste(dst, src):
        new = dst.clone()
        if pos is None:
            new[:] = src.to(dst.device)
        else:
            new[:, pos] = src[:, pos].to(dst.device)
        return new

    effects = {}
    for li in layers:
        if include_heads:
            for k in range(n_heads):
                def pre(_m, args, li=li, k=k):
                    x = args[0]
                    new = x.clone()
                    sl = slice(k * d_head, (k + 1) * d_head)
                    new[..., sl] = paste(x[..., sl], attn_cache[li][..., sl])
                    return (new,) + tuple(args[1:])
                s = _forward_score(model, clean_ids, letter_ids, biased_slot, anti_slot,
                                   pre_hooks=[(blocks[li].self_attn.o_proj, pre)])
                effects[(li, f"h{k}")] = norm(s)
        if include_mlp:
            def post(_m, _a, out, li=li):
                return paste(out, mlp_cache[li])
            s = _forward_score(model, clean_ids, letter_ids, biased_slot, anti_slot,
                               post_hooks=[(blocks[li].mlp, post)])
            effects[(li, "mlp")] = norm(s)
    return ComponentResult(s_clean, s_counter, effects, None if positions is None else list(positions))
