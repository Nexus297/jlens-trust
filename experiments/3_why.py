"""Step 3. Why can't one averaged reading catch everything a thought does?
The same thoughts go into the same other sentences in two ways:
  emptied  = the slot is emptied first, so the thought is alone there
  on top   = the thought is added to whatever the sentence already had there (this is how the J-lens averages)
Usage: python experiments/3_why.py MODEL BLOCKS THOUGHTS SENTENCES OUT"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import average_state
from lenskit.model import Model
from lenskit.score import steadiness
from lenskit.text import TEST, common_words, mixed, pieces

name, blocks, n, k, out = sys.argv[1], [int(b) for b in sys.argv[2].split(",")], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
SLOT, AFTER, LENGTH = 16, 15, 32
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model(name, device)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
texts = pieces(model.tok, TEST["wikipedia"], LENGTH, 600 + n + k, seed=5)
home, others = texts[600:600 + n], texts[600 + n:]
blank = average_state(model, mixed(model.tok, LENGTH, 4000), SLOT, AFTER, blocks, 100)
_, thoughts = model.clean(home, SLOT, AFTER, blocks)
_, own = model.clean(others, SLOT, AFTER, blocks)
result = {"model": name, "thoughts": n, "sentences": k, "blocks": {}}
for b in blocks:
    row = {}
    for way, base in (("emptied", blank[b].expand(k, -1)), ("on top", own[b])):
        for size in (0.05, 0.25, 1.0):
            steady = {"now": [], "later": []}
            for state in thoughts[b]:
                push = size * (state - blank[b])
                with_it = model.swapped(others, SLOT, AFTER, b, base + push)
                without = model.swapped(others, SLOT, AFTER, b, base - push if size < 0.1 else base)      # small pushes: up minus down
                for t in steady:
                    steady[t].append(steadiness(((with_it[t] - without[t]) @ rows.T)[None]))
            row[f"{way} {size:.0%}"] = {t: torch.cat(v).mean().item() for t, v in steady.items()}
    result["blocks"][b + 1] = row
    print(f"after block {b+1}: " + " | ".join(f"{w}: later {v['later']:.2f}, now {v['now']:.2f}" for w, v in row.items()), flush=True)
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/why.json", "w"), indent=1)
