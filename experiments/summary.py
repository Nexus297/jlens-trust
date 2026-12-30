"""Turns the saved scores into the tables used in the write-up, with 95% intervals from resampling texts.
Usage: python experiments/summary.py results/MODEL ..."""
import sys
import torch
KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]; NEW = ["chats", "maths", "government"]
g = torch.Generator().manual_seed(0)
def interval(x):                                                            # x: one number per text
    means = x[torch.randint(len(x), (4000, len(x)), generator=g)].mean(1).sort().values
    return means[100].item(), means[-101].item()
for folder in sys.argv[1:]:
    S = torch.load(f"{folder}/per_thought.pt", weights_only=True); blocks = sorted({k[1] for k in S if k[0] == "home"}); names = list(dict.fromkeys(k[3] for k in S if k[0] == "stories"))
    published = [n for n in names if n in ("J-lens", "R-lens", "J++ lens")]; hit = lambda s, b, t, n: S[s, b, t, n][1].float()
    for t in ("later", "now"):
        ours = "removal: " + t; print(f"\n{folder} | {t} | right words out of ten named, average over {len(KINDS)} kinds of text")
        for b in blocks:
            row = {n: sum(hit(s, b, t, n).mean() for s in KINDS) / len(KINDS) for n in names if n in ["logit lens", *published, "slope: " + t, ours]}
            gain = torch.cat([hit(s, b, t, ours) - hit(s, b, t, "J-lens") for s in KINDS]); new = torch.cat([hit(s, b, t, ours) - hit(s, b, t, "J-lens") for s in NEW]); lo, hi = interval(gain); lo2, hi2 = interval(new)
            print(f"  after block {b:2d}: " + "  ".join(f"{n} {v:.0%}" for n, v in row.items()) + f"  | ours minus J-lens {gain.mean():+.1%} [{lo:+.1%}, {hi:+.1%}], on new kinds {new.mean():+.1%} [{lo2:+.1%}, {hi2:+.1%}]")
        for n in ("J-lens", ours):
            print(f"  trust, {n}: right words by how far the ten stand out (thirds, all kinds of text)")
            for b in blocks:
                p = torch.cat([S[s, b, t, n][2].float() for s in KINDS]); h = torch.cat([hit(s, b, t, n) for s in KINDS]); order = p.argsort().chunk(3); r = lambda x: x.argsort().argsort().float()
                print(f"    after block {b:2d}: " + " ".join(f"{h[i].mean():.0%}" for i in order) + f"   rank correlation {torch.corrcoef(torch.stack([r(p), r(h)]))[0, 1]:.2f}")
