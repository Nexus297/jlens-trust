"""Step 8. Is a reading about THIS thought, or about what thoughts do in general?
A lens could score well by naming words that most thoughts push up. Two checks, for the later words:
  wrong thought = right words when the reading is compared with another text's thought (should be near 5%)
  special words = right words after the average reading and the average effect for that kind of text are taken away
Usage: python experiments/8_specific.py MODEL FOLDER STEM KINDS LENSFILE OUT [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits
from lenskit.text import TEST, common_words, pieces

name, folder, stem, kinds, lensfile, out = sys.argv[1:7]; kinds = kinds.split(",")
SLOT, AFTER, LENGTH, BATCH = 16, 15, 32, 50
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
def words(final): return final.float() @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
P = {k: published(k, folder, stem) for k in kinds}
lenses = {k: ({b: P[k][b].float().to(device) for b in blocks}, True) for k in kinds}
for k in ("slope: later", "removal: later"):
    if k in saved["tables"]: lenses[k] = ({b: saved["tables"][k][b].float().to(device) for b in blocks}, False)
score = {b: {k: {"as it is": [], "wrong thought": [], "special words": []} for k in lenses} for b in blocks}
for kind in TEST:
    T = removals(model, pieces(model.tok, TEST[kind], LENGTH, 200, seed=51), SLOT, AFTER, blocks, blank, BATCH)
    for b in blocks:
        real = words(T[b]["later"]); usual = real.mean(0)
        for k, (table, before_norm) in lenses.items():
            guess = words(read(model, table[b], T[b]["state"], blank[b], before_norm)); s = score[b][k]
            s["as it is"].append(hits(guess, real).cpu())
            s["wrong thought"].append(hits(guess, real.roll(1, 0)).cpu())
            s["special words"].append(hits(guess - guess.mean(0), real - usual).cpu())
result = {"model": name, "blocks": {}}
for b in blocks:
    result["blocks"][b + 1] = {k: {c: torch.cat(v).mean().item() for c, v in s.items()} for k, s in score[b].items()}
    print(f"after block {b+1:2d}: " + " | ".join(f"{k}: {v['as it is']:.0%}, wrong thought {v['wrong thought']:.0%}, special words {v['special words']:.0%}" for k, v in result["blocks"][b + 1].items()), flush=True)
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/specific.json", "w"), indent=1)
