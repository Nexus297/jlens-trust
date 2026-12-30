"""Step 10. Two simple explanations to rule out.
1. Is the removal lens only better at commas and other small signs? The same test with a shorter word list:
   whole words of four or more letters, without the 100 most common ones ("that", "with", "they" ...).
   Both the ten named words and the 5% most pushed up come from this list only.
2. Does a lens say more than the word you can already see? "The word itself" is a guess without any lens:
   it names the ten words most similar to the word in the slot.
Usage: python experiments/10_ordinary_words.py MODEL FOLDER STEM KINDS LENSFILE OUT [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits
from lenskit.text import TEST, all_tokens, common_words, pieces

name, folder, stem, kinds, lensfile, out = sys.argv[1:7]
SLOT, AFTER, LENGTH, BATCH = 16, 15, 32, 50
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)

everything = common_words(model.tok, model.word_rows.shape[0])
counts = sum(torch.bincount(all_tokens(model.tok, source, 700_000), minlength=model.word_rows.shape[0]) for source in TEST.values())
whole = []
for i in everything.tolist():
    text = model.tok.decode([i])
    if text.startswith(" ") and text[1:].isalpha() and len(text) > 4:
        whole.append(i)
whole = torch.tensor(whole)
ordinary = whole[counts[whole].argsort(descending=True)[100:]]
print(f"{len(everything)} words in the full list, {len(ordinary)} ordinary words", flush=True)

lists = {}
for label, vocab in (("all words", everything), ("ordinary words", ordinary)):
    rows = model.word_rows[vocab.to(device)].float()
    lists[label] = rows - rows.mean(0)

saved = torch.load(lensfile, weights_only=True)
blocks = sorted(saved["blank"])
blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
lenses = {}
for k in kinds.split(","):
    table = published(k, folder, stem)
    lenses[k] = ({b: table[b].float().to(device) for b in blocks}, True)
for k in ("slope: later", "removal: later"):
    if k in saved["tables"]:
        lenses[k] = ({b: saved["tables"][k][b].float().to(device) for b in blocks}, False)

score = {b: {label: {k: [] for k in ["the word itself", *lenses]} for label in lists} for b in blocks}
for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, 200, seed=71)
    T = removals(model, texts, SLOT, AFTER, blocks, blank, BATCH)
    for b in blocks:
        guesses = {"the word itself": model.word_rows[texts[:, SLOT].to(device)].float()}
        for k, (table, before_norm) in lenses.items():
            guesses[k] = read(model, table[b], T[b]["state"], blank[b], before_norm)
        for k, guess in guesses.items():
            for label, rows in lists.items():
                score[b][label][k].append(hits(guess @ rows.T, T[b]["later"].float() @ rows.T).cpu())

result = {"model": name, "ordinary words": len(ordinary), "blocks": {}}
for b in blocks:
    result["blocks"][b + 1] = {label: {k: torch.cat(v).mean().item() for k, v in score[b][label].items()} for label in lists}
    print(f"after block {b+1:2d}: " + " | ".join(f"{label}: " + "  ".join(f"{k} {v:.0%}" for k, v in r.items()) for label, r in result["blocks"][b + 1].items()), flush=True)
os.makedirs(out, exist_ok=True)
json.dump(result, open(f"{out}/ordinary_words.json", "w"), indent=1)
