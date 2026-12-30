"""How good is a reading? Everything compares a lens's word scores with the real change in word scores."""
import torch


def unit(x):
    """Remove the average and scale to length 1, so that a dot product of two of these is their correlation."""
    x = x - x.mean(-1, keepdim=True)
    return x / (x.norm(dim=-1, keepdim=True) + 1e-9)


def match(reading, real):
    """Correlation over words, one number per row. 1 = perfect, 0 = unrelated."""
    return (unit(reading) * unit(real)).sum(-1)


def hits(reading, real, named=10, top=0.05):
    """Of the ten words the lens names, the share that is among the 5% most pushed up in reality. Chance: 5%."""
    words = reading.topk(named, -1).indices
    places = (real[..., None, :] > real.gather(-1, words)[..., None]).sum(-1)
    return (places < int(top * real.shape[-1])).float().mean(-1)


def steadiness(real):
    """real: thoughts x sentences x words. Average agreement between two different sentences, per thought."""
    e = unit(real)
    k = e.shape[1]
    return ((e.sum(1) ** 2).sum(-1) - k) / (k * (k - 1))


def rank_match(a, b):
    """Rank correlation between two lists of numbers."""
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    return match(ra[None], rb[None]).item()
