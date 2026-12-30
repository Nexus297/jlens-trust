"""Lenses. A lens is one table per block that turns the state in the slot into a guess of what it does.

Published lenses (J, R, J++) and the logit lens aim at the state BEFORE the model's last scaling step (its "last norm"),
so their guess has to go through that step. Leaving it out makes them look much worse than they are.
Our own tables are fitted after the step, so they are used directly."""
import torch
from huggingface_hub import hf_hub_download

FILES = {"J-lens": ("jlens", "jacobian_lens"), "R-lens": ("rlens", "rlens"), "J++ lens": ("jpp", "jpp_lens")}


def published(kind, folder, stem):
    sub, end = FILES[kind]
    file = hf_hub_download("neuronpedia/jacobian-lens", f"{folder}/{sub}/Salesforce-wikitext/{stem}_{end}.pt")
    tables = torch.load(file, weights_only=True)
    return tables["J"] if "J" in tables else tables


@torch.no_grad()
def read(model, table, state, blank, before_norm):
    """A lens's guess: how the final state differs with `state` in the slot instead of `blank`."""
    if before_norm:
        dtype = next(model.norm.parameters()).dtype
        after = lambda x: model.norm((x @ table.T).to(dtype)).float()
        return after(state) - after(blank.expand_as(state))
    return (state - blank) @ table.T


def fit(thoughts, changes, strengths=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """Ridge regression. Yields, for each strength, the table M that best turns every thought into the change it caused.
    A bigger strength keeps the numbers in M smaller, so it can't just memorise the examples."""
    X, Y = thoughts.double(), changes.double()
    XX, XY = X.T @ X, X.T @ Y
    size = XX.diagonal().mean()
    for strength in strengths:
        extra = strength * size * torch.eye(len(XX), dtype=XX.dtype, device=XX.device)
        yield strength, torch.linalg.solve(XX + extra, XY).T.float()


def fit_best(thoughts, changes, held_out, score):
    """Keep the strength that scores best on text that wasn't used for fitting."""
    best = None
    for strength, M in fit(thoughts, changes):
        value = score(held_out @ M.T)
        if best is None or value > best[0]:
            best = (value, strength, M)
    return best[2], best[1]
