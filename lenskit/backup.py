"""Other words can share the idea of the word in the slot and cover for it. These helpers find such look-alikes, blank them,
and measure what the thought in the slot does once they are gone.

Texts have 40 words. The slot is word 17. The 15 words before it and the 8 after it may be blanked.
Effects are measured on the last 15 words, which are never blanked."""
import os
import torch
from .rest import average_states, rest, with_blanks
from .text import mixed

SLOT, LENGTH, LOOK_ALIKES = 16, 40, 4
AROUND = [i for i in range(1, 25) if i != SLOT]
FAR = slice(25, 40)


def blanks(model, slot_blank, batch=50, file=None):
    """The blank for every place in a 40-word text, and how much each number usually varies. The slot keeps the blank its lens was fitted with.
    This takes a while in big models, so it can be kept in a file."""
    if file and os.path.exists(file):
        blank, spread = torch.load(file, weights_only=True)
    else:
        blank, spread = average_states(model, mixed(model.tok, LENGTH, 4000, seed=9), sorted(slot_blank), batch)
        if file:
            os.makedirs(os.path.dirname(file), exist_ok=True); torch.save(({b: v.cpu() for b, v in blank.items()}, {b: v.cpu() for b, v in spread.items()}), file)
    blank, spread = {b: v.to(model.device) for b, v in blank.items()}, {b: v.to(model.device) for b, v in spread.items()}
    for b in blank: blank[b][SLOT] = slot_blank[b].float().to(model.device)
    return blank, spread


def alike_first(h, blank, spread):
    """The words around the slot, the most similar thought first. Every number is put on the same scale, so a few loud ones don't decide."""
    thought = (h - blank)[:, :25] / spread[1:25].mean(0)
    unit = thought / thought.norm(dim=-1, keepdim=True)
    alike = (unit[:, AROUND] * unit[:, SLOT, None]).sum(-1)
    return torch.tensor(AROUND, device=h.device)[alike.argsort(-1, descending=True)]


def usual_and_fair(model, block, h, final, blank, spread):
    """What the thought in the slot does to the last 15 words: as things are ("usual"), and once its look-alikes are gone ("fair")."""
    slot = torch.full((len(h), 1), SLOT, device=h.device)
    like = alike_first(h, blank, spread)[:, :LOOK_ALIKES]
    def after_blanking(places):
        return rest(model, block, with_blanks(h, blank, places))[:, FAR].mean(1)
    return {"usual": final[:, FAR].mean(1) - after_blanking(slot),
            "fair": after_blanking(like) - after_blanking(torch.cat([like, slot], 1))}
