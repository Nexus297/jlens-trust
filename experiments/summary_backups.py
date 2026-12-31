"""Prints the numbers of steps 11 to 16 with 95% intervals, straight from the small score files.
Each number is the share of right words out of ten, averaged over seven kinds of text. Intervals come from drawing the texts again 1,000 times.
Usage: python experiments/summary_backups.py results/MODEL ..."""
import os, sys
import torch

LENSES = {"J-lens": "J", "removal lens": "removal", "usual twin": "twin", "fair lens": "fair", "feature page": "feature page", "similar words": "similar words"}


class Scores:
    def __init__(self, file):
        self.d = torch.load(file, weights_only=True); self.right = {k: v.float() for k, v in self.d["right"].items()}
        self.kinds, self.blocks = sorted({k[0] for k in self.right}), sorted({k[1] for k in self.right})
        n, luck = len(next(iter(self.right.values()))), torch.Generator().manual_seed(0); self.texts = n * len(self.kinds)
        self.draws = [{s: torch.randint(0, n, (n,), generator=luck) for s in self.kinds} for _ in range(1000)]

    def lenses(self, block, *key): return [l for l in LENSES if (self.kinds[0], block, *key, l) in self.right]

    def mean(self, block, key, lens, draw=None):
        key = key if isinstance(key, tuple) else (key,); total = 0
        for s in self.kinds:
            v = self.right[(s, block, *key, lens)]; total += (v if draw is None else v[draw[s]]).nanmean().item()
        return 10 * total / len(self.kinds)

    def gap(self, block, a, b):
        """(key, lens) minus (key, lens), with its interval."""
        def f(draw=None): return self.mean(block, *a, draw) - self.mean(block, *b, draw)
        v = torch.tensor([f(d) for d in self.draws]); return f"{f():+.1f} ({v.quantile(.025).item():+.1f} to {v.quantile(.975).item():+.1f})"

    def line(self, block, key):
        return "  ".join(f"{LENSES[l]} {self.mean(block, key, l):4.1f}" for l in self.lenses(block, *(key if isinstance(key, tuple) else (key,))))

    def size(self, block, a, b):
        return sum((self.d["size"][(s, block, a)].float() / self.d["size"][(s, block, b)].float()).median().item() for s in self.kinds) / len(self.kinds)


for folder in sys.argv[1:]:
    def there(name): return Scores(f"{folder}/{name}.pt") if os.path.exists(f"{folder}/{name}.pt") else None
    print(f"\n{'=' * 20} {folder} {'=' * 20}")
    if s := there("backup_words"):
        gone, other = "look-alikes gone, 4", "others gone, 4"
        print(f"\nStep 11. Do other words cover for the removed one? ({s.texts} texts)")
        for b in s.blocks:
            print(f"  after block {b:2d}: alone: {s.line(b, 'alone')} | 4 others gone: {s.line(b, other)} | 4 look-alikes gone: {s.line(b, gone)}")
            print(f"      J-lens gains {s.gap(b, (gone, 'J-lens'), (other, 'J-lens'))} | removal lens gains {s.gap(b, (gone, 'removal lens'), (other, 'removal lens'))} | removal lens ahead by: alone {s.gap(b, ('alone', 'removal lens'), ('alone', 'J-lens'))}, look-alikes gone {s.gap(b, (gone, 'removal lens'), (gone, 'J-lens'))} | effect x{s.size(b, gone, other):.2f}")
    if s := there("single_concepts"):
        for k in s.right:                                          # texts without any clear concept in the slot don't count
            s.right[k][s.d["info"][k[:2]][:, 1] <= 0] = float("nan")
        print(f"\nStep 12. One concept taken out, not the whole thought ({s.texts} texts, those without a clear concept left out)")
        for b in s.blocks:
            for key in ("concept, slot only, near", "concept, slot only, next word"): print(f"  after block {b:2d}, {key[20:]:9s}: {s.line(b, key)} | removal lens ahead by {s.gap(b, (key, 'removal lens'), (key, 'J-lens'))}")
    if s := there("attention"):
        free, kept = "attention free", "attention kept"
        print(f"\nStep 14. What if later words can't look elsewhere? ({s.texts} texts)")
        for b in s.blocks:
            print(f"  after block {b:2d}: free: {s.line(b, 'alone, ' + free)} | kept: {s.line(b, 'alone, ' + kept)} | J-lens gains {s.gap(b, ('alone, ' + kept, 'J-lens'), ('alone, ' + free, 'J-lens'))} | removal lens ahead by {s.gap(b, ('alone, ' + free, 'removal lens'), ('alone, ' + free, 'J-lens'))}, then {s.gap(b, ('alone, ' + kept, 'removal lens'), ('alone, ' + kept, 'J-lens'))}")
            print(f"      what removing the look-alikes adds for the J-lens: free {s.gap(b, ('look-alikes gone, ' + free, 'J-lens'), ('alone, ' + free, 'J-lens'))}, kept {s.gap(b, ('look-alikes gone, ' + kept, 'J-lens'), ('alone, ' + kept, 'J-lens'))} | effect with attention kept x{s.size(b, 'alone, ' + kept, 'alone, ' + free):.2f}")
    if s := there("fair_scores"):
        print(f"\nStep 15. A lens fitted on fairer removals ({s.texts} texts)")
        for b in s.blocks:
            for key in ("usual", "fair", "one concept"):
                if s.lenses(b, key): print(f"  after block {b:2d}, {key:11s}: {s.line(b, key)} | fair lens minus J-lens {s.gap(b, (key, 'fair lens'), (key, 'J-lens'))}, minus its twin {s.gap(b, (key, 'fair lens'), (key, 'usual twin'))}")
    if s := there("fair_checks"):
        print(f"\nStep 16. Is the fair lens's lead only a dull habit? ({s.texts} texts, fairer key)")
        for b in s.blocks:
            print(f"  after block {b:2d}: " + " | ".join(f"{words}: {s.line(b, ('fair', words))}, fair lens minus J-lens {s.gap(b, (('fair', words), 'fair lens'), (('fair', words), 'J-lens'))}" for words in ("special words", "ordinary words")))
