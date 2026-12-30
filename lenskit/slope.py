"""The J-lens recipe: the average slope of the model's final state with respect to the state in the slot.
A slope says what a tiny nudge would do. It takes one backward pass per number in the final state."""
import torch
from .model import first


def slope_tables(model, texts, slot, after, blocks, batch, before_norm=False, blank=None, times=("now", "later")):
    """Returns {"now": {block: table}, "later": {block: table}}. With `blank` = {block: state}, the slot is emptied first
    (then only one block can be done at a time)."""
    out = {t: {b: torch.zeros(model.width, model.width, device=model.device) for b in blocks} for t in times}
    for i in range(0, len(texts), batch):
        ids, kept, hooks, last = texts[i:i + batch].to(model.device), {}, [], {}
        for b in blocks:
            def track(module, inputs, output, b=b):
                h = first(output)
                if b == min(blocks): h = h.detach().requires_grad_(True)       # the graph starts here
                if blank is not None:
                    h = h.detach().clone(); h[:, slot] = blank[b].to(h.dtype); h.requires_grad_(True)
                kept[b] = h
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
            hooks.append(model.blocks[b].register_forward_hook(track))
        hooks.append(model.blocks[-1].register_forward_hook(lambda m, i, o: last.update(h=first(o))))
        final = model.core(ids).last_hidden_state
        final = last["h"] if before_norm else final
        for h in hooks:
            h.remove()
        for t in times:
            y = model.split(final, slot, after)[t].sum(0)
            for j in range(model.width):
                slopes = torch.autograd.grad(y[j], [kept[b] for b in blocks], retain_graph=True)
                for b, g in zip(blocks, slopes):
                    out[t][b][j] += g[:, slot].float().sum(0) / len(texts)
    return out
