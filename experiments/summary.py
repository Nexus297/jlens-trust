"""Prints every number used in the write-up, straight from the saved results.
Usage: python experiments/summary.py results/MODEL ..."""
import json, os, sys
import torch

KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]     # "home" is Wikipedia
NEW = ["chats", "maths", "government"]                                          # never used for fitting
luck = torch.Generator().manual_seed(0)


def interval(x):
    """95% interval for the average of x (one number per text), from drawing the texts again 4,000 times."""
    means = [x[torch.randint(len(x), (len(x),), generator=luck)].mean().item() for _ in range(4000)]
    means.sort()
    return f"[{means[100]:+.1%}, {means[-101]:+.1%}]"


def load(folder, name):
    path = f"{folder}/{name}.json"
    return json.load(open(path)) if os.path.exists(path) else None


for folder in sys.argv[1:]:
    print(f"\n{'=' * 20} {folder} {'=' * 20}")
    scores = torch.load(f"{folder}/per_thought.pt", weights_only=True)
    blocks = sorted({key[1] for key in scores if key[0] == "home"})
    names = list(dict.fromkeys(key[3] for key in scores if key[0] == "stories"))

    def right(kind, block, time, lens):                                         # share of right words, one number per text
        return scores[kind, block, time, lens][1].float()

    for time in ("later", "now"):
        ours = "removal: " + time
        show = [n for n in names if n in ("logit lens", "J-lens", "R-lens", "J++ lens", "slope: " + time, ours)]
        print(f"\nRight words out of ten, {time}, average of seven kinds of text")
        for b in blocks:
            average = {n: sum(right(k, b, time, n).mean().item() for k in KINDS) / len(KINDS) for n in show}
            line = "  ".join(f"{n} {v:.0%}" for n, v in average.items())
            gain = torch.cat([right(k, b, time, ours) - right(k, b, time, "J-lens") for k in KINDS])
            new = torch.cat([right(k, b, time, ours) - right(k, b, time, "J-lens") for k in NEW])
            print(f"  after block {b:2d}: {line} | gain {gain.mean():+.1%} {interval(gain)} | on new kinds {new.mean():+.1%} {interval(new)}")

    print("\nReadings with no right word at all, and with six or more (later)")
    for b in blocks:
        line = []
        for lens in ("J-lens", "removal: later"):
            r = torch.cat([right(k, b, "later", lens) for k in KINDS])
            line.append(f"{lens}: none {(r < 0.05).float().mean():.0%}, six or more {(r > 0.55).float().mean():.0%}")
        print(f"  after block {b:2d}: " + " | ".join(line))

    whole = load(folder, "evaluate")["blocks"]
    print("\nIn 24 other sentences: how steady is a thought's effect, and how well does each lens match it?")
    for b in blocks:
        away = whole[str(b)]["other sentences"]["later"]
        print(f"  after block {b:2d}: steadiness {away['steadiness']:.2f} | " + "  ".join(f"{n} {v:.2f}" for n, v in away["match"].items()))

    trust = load(folder, "trust")
    if trust:
        print("\nTrust signs: right words in the bottom, middle and top third of J-lens readings")
        for b, row in trust["blocks"].items():
            line = [f"{s}: " + " ".join(f"{v:.0%}" for v in row[s]["thirds"]) + f" (rank {row[s]['rank']:+.2f}, right calls {row[s]['right_calls']:.0%})" for s in ("stand-out", "agreement")]
            print(f"  after block {int(b):2d}: " + " | ".join(line) + f" | always the commoner answer {row['always the commoner answer']:.0%}")

    specific = load(folder, "specific")
    if specific:
        print("\nAbout this thought, or a general habit? Right words as it is / against another text's thought / after taking the habit away")
        for b, row in specific["blocks"].items():
            print(f"  after block {int(b):2d}: " + " | ".join(f"{n}: " + " / ".join(f"{v:.0%}" for v in r.values()) for n, r in row.items()))

    ordinary = load(folder, "ordinary_words")
    if ordinary:
        print("\nWith ordinary words only, and a guess without any lens (\"the word itself\")")
        for b, row in ordinary["blocks"].items():
            print(f"  after block {int(b):2d}: " + " | ".join(f"{label}: " + "  ".join(f"{n} {v:.0%}" for n, v in r.items()) for label, r in row.items()))

    changes = load(folder, "other_changes")
    if changes:
        print("\nOther ways to change the state: right words")
        for b, row in changes["blocks"].items():
            for way, r in row.items():
                print(f"  after block {int(b):2d}, {way}: " + "  ".join(f"{n} {v:.0%}" for n, v in r.items()))

    examples = load(folder, "examples")
    if examples:
        print("\nHow readable? Share of whole words (four letters or more) in the 60 example readings")
        for b in examples["examples"][0]["depths"]:
            line = []
            for lens, name in (("J-lens", "J-lens"), ("ours", "removal lens")):
                words = [w for e in examples["examples"] for w in e["depths"][b][lens]["words"]]
                whole = [w for w in words if w.startswith(" ") and w[1:].isalpha() and len(w) > 4]
                line.append(f"{name} {len(whole) / len(words):.0%}")
            print(f"  after block {int(b):2d}: " + "  ".join(line))

    steps = load(folder, "steps")
    if steps:
        for label in ("facts", "sums"):
            if label in steps:
                print(f"\nHidden steps, {label}: {steps[label]['right']} of {steps[label]['asked']} questions answered right, only those count")
                for n, r in steps[label]["lenses"].items():
                    print(f"  {n}: middle step in the top ten {r['top10']:.0%} (another question's step {r['control_top10']:.0%})")
