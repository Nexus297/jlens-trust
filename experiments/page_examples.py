"""Writes the readings that the web page's guessing game uses, from the middle one of the five depths.
Usage: python experiments/page_examples.py OUT.json results/MODEL ..."""
import json, os, sys


def shown(word):
    """What to print for a word. Blank ones need a name, or nothing would be visible."""
    if word.strip():
        return word.strip()
    return "(new line)" if "\n" in word else "(space)"


pages = {}
for folder in sys.argv[2:]:
    data = json.load(open(f"{folder}/examples.json"))
    depths = list(data["examples"][0]["depths"])
    middle = depths[len(depths) // 2]
    rounds, skipped = [], 0
    for e in data["examples"]:
        lenses = e["depths"][middle]
        text = e["before"] + e["word"] + e["after"] + "".join(lenses["J-lens"]["words"] + lenses["ours"]["words"])
        if "\ufffd" in text:                                      # a cut-off symbol that can't be shown
            skipped += 1
            continue
        rounds.append({"kind": e["kind"], "before": e["before"].strip(), "word": e["word"].strip(), "after": e["after"].rstrip(),
                       "j": [[shown(w) for w in lenses["J-lens"]["words"]], [int(r) for r in lenses["J-lens"]["right"]]],
                       "r": [[shown(w) for w in lenses["ours"]["words"]], [int(r) for r in lenses["ours"]["right"]]]})
    pages[os.path.basename(folder.rstrip("/"))] = {"block": int(middle), "blocks": data["blocks"], "rounds": rounds}
    j = sum(sum(r["j"][1]) for r in rounds) / len(rounds)
    ours = sum(sum(r["r"][1]) for r in rounds) / len(rounds)
    print(f"{folder}: {len(rounds)} readings after block {middle}, {skipped} left out | right words: J-lens {j:.1f}, removal lens {ours:.1f}")
json.dump(pages, open(sys.argv[1], "w"), ensure_ascii=False, separators=(",", ":"))
