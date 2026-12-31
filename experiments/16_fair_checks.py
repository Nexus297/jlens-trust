"""Step 16. Is the fair lens really better, or does it win for a dull reason? The checks of steps 8 and 10 again, now for the fair lens:

  special words  = right words after the average reading and the average effect for that kind of text are taken away.
                   A lens that only learned what nearly every removal does gets nothing for it here
  ordinary words = only words of four or more letters count, without the 100 most common ones, so commas and word pieces don't help

Usage: python experiments/16_fair_checks.py MODEL FOLDER STEM LENSFILE FAIRFILE OUT [half] [n=300] [blanks=FILE]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.backup import LENGTH, SLOT, blanks, usual_and_fair
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.rest import states
from lenskit.score import hits
from lenskit.text import TEST, all_tokens, common_words, pieces

name, folder, stem, lensfile, fairfile, out = sys.argv[1:7]
option = dict(a.split("=") for a in sys.argv[7:] if "=" in a); N, BATCH = int(option.get("n", 300)), 50
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)

model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
everything = common_words(model.tok, model.word_rows.shape[0])
counts = sum(torch.bincount(all_tokens(model.tok, source, 700_000), minlength=model.word_rows.shape[0]) for source in TEST.values())
whole = torch.tensor([i for i in everything.tolist() if (t := model.tok.decode([i])).startswith(" ") and t[1:].isalpha() and len(t) > 4])
ordinary = whole[counts[whole].argsort(descending=True)[100:]]
lists = {k: (r := model.word_rows[v.to(device)].float()) - r.mean(0) for k, v in (("all words", everything), ("ordinary words", ordinary))}
saved, fair = torch.load(lensfile, weights_only=True), torch.load(fairfile, weights_only=True); blocks = sorted(saved["blank"])
J = published("J-lens", folder, stem); to = lambda t: t.float().to(device)
blank, spread = blanks(model, saved["blank"], BATCH, option.get("blanks"))
say("loaded", name, "|", len(everything), "words,", len(ordinary), "ordinary ones")

keep = {}
for kind in TEST:
    texts, parts = pieces(model.tok, TEST[kind], LENGTH, N, seed=61), {}
    for i in range(0, len(texts), BATCH):
        kept, final = states(model, texts[i:i + BATCH], blocks)
        for b in blocks:
            x = kept[b][:, SLOT]; t = x - blank[b][SLOT]; p = parts.setdefault(b, {})
            for k, v in {**usual_and_fair(model, b, kept[b], final, blank[b], spread[b]), "J-lens": read(model, to(J[b]), x, blank[b][SLOT], True),
                         "removal lens": t @ to(saved["tables"]["removal: later"][b]).T, "fair lens": t @ to(fair["tables"]["fair"][b]).T}.items(): p.setdefault(k, []).append(v)
    for b, p in parts.items():
        p = {k: torch.cat(v) for k, v in p.items()}
        for key in ("usual", "fair"):
            for label, rows in lists.items():
                real = p[key] @ rows.T
                for lens in ("J-lens", "removal lens", "fair lens"):
                    claim = p[lens] @ rows.T
                    keep[(kind, b + 1, key, label, lens)] = hits(claim, real).cpu()
                    if label == "all words": keep[(kind, b + 1, key, "special words", lens)] = hits(claim - claim.mean(0), real - real.mean(0)).cpu()
    say("done", kind)
os.makedirs(out, exist_ok=True); torch.save(keep, f"{out}/fair_checks.pt"); result = {}
for b in blocks:
    print(f"\n== after block {b + 1}   (right words out of ten named, in %)")
    for key in ("usual", "fair"):
        for label in ("all words", "special words", "ordinary words"):
            v = {lens: sum(keep[(s, b + 1, key, label, lens)].mean().item() for s in TEST) / len(TEST) for lens in ("J-lens", "removal lens", "fair lens")}
            result.setdefault(b + 1, {})[f"{key}, {label}"] = v
            print(f"  key: {key:6s} {label:15s} | " + " | ".join(f"{q}: {100 * z:4.1f}" for q, z in v.items()))
json.dump({"model": name, "texts": N * len(TEST), "blocks": result}, open(f"{out}/fair_checks.json", "w"), indent=1); say("saved")
