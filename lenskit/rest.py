"""Start in the middle: change any states we like after one block, then run only the blocks that follow.
The result is the same as a full run with those states put in by hand, in less time."""
import torch
from .model import first


@torch.no_grad()
def states(model, ids, blocks):
    """Run the texts untouched. Returns the state of EVERY word after each block, and the final states."""
    kept, hooks = {}, []
    for b in blocks:
        def keep(module, inputs, output, b=b):
            kept[b] = first(output).float().clone()
        hooks.append(model.blocks[b].register_forward_hook(keep))
    final = model.core(ids.to(model.device), use_cache=False).last_hidden_state.float()
    for h in hooks:
        h.remove()
    return kept, final


@torch.no_grad()
def rest(model, block, h):
    """The final states when the states after `block` are `h` (texts x words x numbers)."""
    name = "h" if hasattr(model.core, "h") else "layers"
    every = getattr(model.core, name)
    if hasattr(model.core, "wpe"):                       # GPT-2 adds its position table to whatever comes in, so take it off first
        h = h - model.core.wpe.weight[:h.shape[1]]
    h = h.to(next(model.core.parameters()).dtype)
    setattr(model.core, name, every[block + 1:])
    try:
        return model.core(inputs_embeds=h, use_cache=False).last_hidden_state.float()
    finally:
        setattr(model.core, name, every)


def average_states(model, texts, blocks, batch):
    """The blank for every place in the text (the average state there), and how much each number usually varies around it."""
    total, squares = {b: 0 for b in blocks}, {b: 0 for b in blocks}
    for i in range(0, len(texts), batch):
        kept, _ = states(model, texts[i:i + batch], blocks)
        for b in blocks:
            total[b] = total[b] + kept[b].double().sum(0)
            squares[b] = squares[b] + (kept[b].double() ** 2).sum(0)
    blank = {b: total[b] / len(texts) for b in blocks}
    spread = {b: (squares[b] / len(texts) - blank[b] ** 2).clamp(min=1e-12).sqrt().float() for b in blocks}
    return {b: v.float() for b, v in blank.items()}, spread


def with_blanks(h, blank, places):
    """A copy of the states with the blank put in at `places` (texts x how many)."""
    if places.shape[1] == 0:
        return h
    index = places[..., None].expand(-1, -1, h.shape[-1])
    return h.scatter(1, index, blank[places])
