"""What does a thought really do? Run the text with it and without it, and compare.

"Thought" = the state in the slot minus the "blank" (the average state in that slot over many texts).
"Without it" = the same text with the blank put in the slot."""
import torch

TIMES = ("now", "later")


def average_state(model, texts, slot, after, blocks, batch):
    """The blank: the average state in the slot, for each block."""
    total = {b: 0 for b in blocks}
    for i in range(0, len(texts), batch):
        _, state = model.clean(texts[i:i + batch], slot, after, blocks)
        for b in blocks:
            total[b] = total[b] + state[b].double().sum(0)
    return {b: (total[b] / len(texts)).float() for b in blocks}


def removals(model, texts, slot, after, blocks, blank, batch, nudge=0.0, store=None):
    """Take the thought out of its own sentence. For each block: the state that was there, and what changed ("now", "later").
    With `nudge` (say 0.05), also measure what adding and removing 5% of the thought does.
    With `store="cpu"`, results are kept small and outside the GPU, which thousands of texts need."""
    out = {b: {} for b in blocks}
    def add(b, name, value): out[b].setdefault(name, []).append(value.half().cpu() if store == "cpu" else value)
    for i in range(0, len(texts), batch):
        x = texts[i:i + batch]
        with_it, state = model.clean(x, slot, after, blocks)
        for b in blocks:
            add(b, "state", state[b])
            without = model.swapped(x, slot, after, b, blank[b].expand_as(state[b]))
            for t in TIMES:
                add(b, t, with_it[t] - without[t])
            if nudge:
                step = nudge * (state[b] - blank[b])
                more = model.swapped(x, slot, after, b, state[b] + step)
                less = model.swapped(x, slot, after, b, state[b] - step)
                for t in TIMES:
                    add(b, "nudge " + t, more[t] - less[t])
    return {b: {name: torch.cat(v) for name, v in out[b].items()} for b in blocks}


def placed(model, states, others, slot, after, block, start, group=5):
    """Put each state in the slot of every other sentence. `start` is what the slot holds without it (the blank).
    Returns thoughts x sentences x final state, for "now" and "later"."""
    k = len(others)
    without = model.swapped(others, slot, after, block, start.expand(k, -1))
    out = {t: [] for t in TIMES}
    for i in range(0, len(states), group):
        x = states[i:i + group]
        with_it = model.swapped(others.repeat(len(x), 1), slot, after, block, x.repeat_interleave(k, 0))
        for t in TIMES:
            out[t].append((with_it[t] - without[t].repeat(len(x), 1)).view(len(x), k, -1))
    return {t: torch.cat(v) for t, v in out.items()}
