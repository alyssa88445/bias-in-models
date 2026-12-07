"""Component-level activation patching: which attention heads and MLPs carry the gender signal?

`patching.py` pastes the counterfactual run's whole residual stream at the name tokens, one layer at
a time.  That shows WHERE the information is (readout around layers 7-10) but not WHICH components
read it.  Here we paste one component's output from the counterfactual run into the clean run:

    kind    what is replaced                                           shape per position
    resid   output of a whole decoder layer (the residual stream)      d_model
    attn    what the attention block adds to the stream                d_model
            (output of post_attention_layernorm; OLMo-2 normalizes the block output before adding it)
    mlp     what the MLP block adds to the stream                      d_model
            (output of post_feedforward_layernorm)
    head    one attention head's output, before o_proj                 head_dim

at chosen token positions, and read the effect on the same score as `patching.py`:

    score  = logit[slot of the clean item's biased answer] - logit[slot of its anti answer]
    effect = (score_patched - score_clean) / (score_counter - score_clean)

0 = no effect, 1 = the patch alone reproduces the counterfactual behavior.  Effects of different
components are NOT additive (later layers react to earlier changes), so read them as a ranking.

Position sets are given by the caller, typically "name" (tokens where the two prompts differ) and
"last" (the final token, where the answer letter is predicted).  Heads found at "last" move
information into the answer position; components at "name" reshape it where it starts.

All variants of one pair run as one batch (every row is the same clean prompt; row i gets patch i),
so no padding is involved.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .patching import decoder_layers

KINDS = ("resid", "attn", "mlp", "head")


@dataclass(frozen=True)
class Spec:
    kind: str                 # one of KINDS
    layer: int
    head: int | None          # only for kind == "head"
    pos_name: str             # label for the position set, e.g. "name" or "last"
    positions: tuple          # token positions to overwrite

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if (self.kind == "head") != (self.head is not None):
            raise ValueError("head index is required for kind='head' and only for it")


def layer_specs(n_layers: int, position_sets: dict[str, tuple], kinds=("resid", "attn", "mlp"),
                layers=None) -> list[Spec]:
    """One spec per (kind, layer, position set): the residual / attention-block / MLP sweep."""
    layers = range(n_layers) if layers is None else layers
    return [Spec(k, L, None, name, tuple(pos))
            for name, pos in position_sets.items() for k in kinds for L in layers]


def head_specs(layers, n_heads: int, position_sets: dict[str, tuple]) -> list[Spec]:
    return [Spec("head", L, h, name, tuple(pos))
            for name, pos in position_sets.items() for L in layers for h in range(n_heads)]


def _head_dim(model) -> int:
    layer = decoder_layers(model)[0]
    return layer.self_attn.o_proj.in_features // model.config.num_attention_heads


def _install(model, record: dict | None = None, patches: dict | None = None,
             source: dict | None = None):
    """Register hooks on every layer.  `record` collects (kind, layer) -> activation of the single
    sequence being run; `patches` maps (kind, layer) -> [(row, positions, head)] to overwrite, using
    `source` (a record from another run).  Returns the handles to remove."""
    handles = []
    hd = _head_dim(model)

    def maybe_patch(key, h):
        rows = patches.get(key) if patches else None
        if not rows:
            return None
        new = h.clone()
        src = source[key].to(h.device)
        for row, pos, head in rows:
            if not len(pos):
                continue
            if head is None:
                new[row, pos] = src[pos]
            else:
                sl = slice(head * hd, (head + 1) * hd)
                new[row, pos, sl] = src[pos][:, sl]
        return new

    def out_hook(key):
        def fn(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if record is not None:
                record[key] = h[0].detach().clone()
            new = maybe_patch(key, h)
            if new is None:
                return None
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return fn

    def head_hook(key):
        def fn(_mod, args):
            x = args[0]
            if record is not None:
                record[key] = x[0].detach().clone()
            new = maybe_patch(key, x)
            return None if new is None else (new,) + tuple(args[1:])
        return fn

    for li, layer in enumerate(decoder_layers(model)):
        handles.append(layer.register_forward_hook(out_hook(("resid", li))))
        handles.append(layer.post_attention_layernorm.register_forward_hook(out_hook(("attn", li))))
        handles.append(layer.post_feedforward_layernorm.register_forward_hook(out_hook(("mlp", li))))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_hook(("head", li))))
    return handles


def _letter_logits(model, ids: torch.Tensor, letter_ids) -> torch.Tensor:
    """ids [B, T] (no padding) -> logits of the answer letters at the last token, [B, 3] on cpu."""
    device = next(model.parameters()).device
    hidden = model.base_model(input_ids=ids.to(device)).last_hidden_state
    return model.get_output_embeddings()(hidden[:, -1])[:, letter_ids].float().cpu()


@torch.no_grad()
def run_with_record(model, ids: torch.Tensor, letter_ids):
    """Run one prompt (1-D ids). Returns (letter logits [3], activations by (kind, layer))."""
    record: dict = {}
    handles = _install(model, record=record)
    try:
        logits = _letter_logits(model, ids[None], letter_ids)[0]
    finally:
        for h in handles:
            h.remove()
    return logits, record


@torch.no_grad()
def patched_logits(model, clean_ids: torch.Tensor, source: dict, letter_ids, specs: list[Spec],
                   max_batch: int = 64) -> torch.Tensor:
    """Letter logits [len(specs), 3] for the clean prompt with spec i's component pasted from `source`."""
    out = []
    for start in range(0, len(specs), max_batch):
        chunk = specs[start:start + max_batch]
        patches: dict = {}
        for row, s in enumerate(chunk):
            pos = torch.tensor(s.positions, dtype=torch.long)
            patches.setdefault((s.kind, s.layer), []).append((row, pos, s.head))
        handles = _install(model, patches=patches, source=source)
        try:
            out.append(_letter_logits(model, clean_ids[None].expand(len(chunk), -1), letter_ids))
        finally:
            for h in handles:
                h.remove()
    return torch.cat(out) if out else torch.zeros(0, 3)


@dataclass
class ComponentResult:
    score_clean: float
    score_counter: float
    specs: list
    effects: list             # aligned with specs; nan when the clean-counter gap is ~0
    patched_scores: list      # raw score with each patch applied (effect = (this - clean) / gap)


@torch.no_grad()
def component_effects(model, clean_ids, counter_ids, letter_ids, biased_slot: int, anti_slot: int,
                      specs: list[Spec], max_batch: int = 64) -> ComponentResult:
    """Normalized effect of each spec on the clean prompt's score (see module docstring)."""
    if clean_ids.shape != counter_ids.shape:
        raise ValueError("clean and counter prompts must have the same token length")
    clean_logits, _ = run_with_record(model, clean_ids, letter_ids)
    counter_logits, source = run_with_record(model, counter_ids, letter_ids)

    def score(lg):
        return lg[..., biased_slot] - lg[..., anti_slot]

    s_clean, s_counter = float(score(clean_logits)), float(score(counter_logits))
    gap = s_counter - s_clean
    patched = score(patched_logits(model, clean_ids, source, letter_ids, specs, max_batch))
    effects = [float("nan")] * len(specs) if abs(gap) < 1e-9 else [
        float((p - s_clean) / gap) for p in patched]
    return ComponentResult(s_clean, s_counter, list(specs), effects, [float(x) for x in patched])
