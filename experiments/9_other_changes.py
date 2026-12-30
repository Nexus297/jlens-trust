"""Step 9. Does the removal lens only know about removals? Four ways to change the same state, scored the same way:
  removed  the average state goes in, which is what the removal lens was fitted on
  swapped  the state from another text goes in
  doubled  the thought is added a second time
  trimmed  one fifth of the thought is taken away
Usage: python experiments/9_other_changes.py MODEL FOLDER STEM KINDS LENSFILE OUT TEXTS_PER_KIND [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits
from lenskit.text import TEST, common_words, pieces

name, folder, stem, kinds, lensfile, out, count = sys.argv[1:8]
SLOT, AFTER, LENGTH, BATCH = 16, 15, 32, 50
WAYS = ["removed", "swapped", "doubled", "trimmed"]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float()
rows = rows - rows.mean(0)

saved = torch.load(lensfile, weights_only=True)
blocks = sorted(saved["blank"])
blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
lenses = {}                                                              # name: (tables, is it fitted before the last norm?)
for k in kinds.split(","):
    table = published(k, folder, stem)
    lenses[k] = ({b: table[b].float().to(device) for b in blocks}, True)
for k in ("slope: later", "removal: later"):
    if k in saved["tables"]:
        lenses[k] = ({b: saved["tables"][k][b].float().to(device) for b in blocks}, False)

score = {b: {way: {k: [] for k in lenses} for way in WAYS} for b in blocks}
for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, int(count), seed=61)
    for i in range(0, len(texts), BATCH):
        x = texts[i:i + BATCH]
        final, state = model.clean(x, SLOT, AFTER, blocks)
        for b in blocks:
            old = state[b]
            thought = old - blank[b]
            pairs = {"removed": (old, blank[b].expand_as(old)),          # (state with more of the thought, state with less of it)
                     "swapped": (old, old.roll(1, 0)),
                     "doubled": (old + thought, old),
                     "trimmed": (old, old - 0.2 * thought)}
            for way, (more, less) in pairs.items():
                changed = less if way != "doubled" else more             # the state that isn't already there
                other = model.swapped(x, SLOT, AFTER, b, changed)["later"]
                effect = final["later"] - other if way != "doubled" else other - final["later"]
                real = effect @ rows.T
                for k, (table, before_norm) in lenses.items():
                    guess = read(model, table[b], more, less, before_norm) @ rows.T
                    score[b][way][k].append(hits(guess, real).cpu())

result = {"model": name, "texts per kind": int(count), "blocks": {}}
for b in blocks:
    result["blocks"][b + 1] = {way: {k: torch.cat(v).mean().item() for k, v in score[b][way].items()} for way in WAYS}
    for way in WAYS:
        print(f"after block {b+1:2d}, {way}: " + "  ".join(f"{k} {v:.0%}" for k, v in result["blocks"][b + 1][way].items()), flush=True)
os.makedirs(out, exist_ok=True)
json.dump(result, open(f"{out}/other_changes.json", "w"), indent=1)
