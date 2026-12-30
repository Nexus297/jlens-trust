"""Step 6. Does the result depend on our cut-offs? Tries other numbers of named words and other meanings of "right".
Usage: python experiments/6_cutoffs.py MODEL FOLDER STEM LENSFILE OUT [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits
from lenskit.text import NEW_KINDS, TEST, common_words, pieces
name, folder, stem, lensfile, out = sys.argv[1:6]
SLOT, AFTER, LENGTH = 16, 15, 32
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32); vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
J = published("J-lens", folder, stem); result = {}
texts = torch.cat([pieces(model.tok, TEST[k], LENGTH, 100, seed=21) for k in ("wikipedia", "news", *NEW_KINDS)])
T = removals(model, texts, SLOT, AFTER, blocks, blank, 50)
for b in blocks:
    real = T[b]["later"] @ rows.T
    guess = {"J-lens": read(model, J[b].float().to(device), T[b]["state"], blank[b], True) @ rows.T, "removal lens": read(model, saved["tables"]["removal: later"][b].float().to(device), T[b]["state"], blank[b], False) @ rows.T}
    row = {}
    for named in (5, 10, 25):
        for top in (0.01, 0.05, 0.10):
            row[f"{named} words, top {top:.0%}"] = {k: round(100 * hits(q, real, named, top).mean().item(), 1) for k, q in guess.items()}
    result[b + 1] = row
    print(f"after block {b+1}: " + " | ".join(f"{k}: {v['J-lens']:.0f} vs {v['removal lens']:.0f}" for k, v in row.items()), flush=True)
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/cutoffs.json", "w"), indent=1)
