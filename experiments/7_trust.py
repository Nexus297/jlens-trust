"""Step 7. Which J-lens readings should you believe? Compares two free signs, on all seven kinds of text.
  stand-out = how far the ten named words stand out from the rest
  agreement = how well the J-lens and the removal lens agree at the same spot
Usage: python experiments/7_trust.py MODEL FOLDER STEM LENSFILE OUT [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits, match, rank_match, unit
from lenskit.text import TEST, common_words, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
SLOT, AFTER, LENGTH, BATCH = 16, 15, 32, 50
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
def words(final): return final.float() @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
J = published("J-lens", folder, stem); J = {b: J[b].float().to(device) for b in blocks}; M = {b: saved["tables"]["removal: later"][b].float().to(device) for b in blocks}
seen = {b: {"stand-out": [], "agreement": [], "right": [], "right (removal lens)": []} for b in blocks}
for kind in TEST:
    T = removals(model, pieces(model.tok, TEST[kind], LENGTH, 300, seed=41), SLOT, AFTER, blocks, blank, BATCH)
    for b in blocks:
        real = words(T[b]["later"])
        j = words(read(model, J[b], T[b]["state"], blank[b], True))
        r = words(read(model, M[b], T[b]["state"], blank[b], False))
        seen[b]["stand-out"].append(unit(j).topk(10).values.mean(-1).cpu())
        seen[b]["agreement"].append(match(j, r).cpu())
        seen[b]["right"].append(hits(j, real).cpu())
        seen[b]["right (removal lens)"].append(hits(r, real).cpu())
result = {"model": name, "blocks": {}}
for b in blocks:
    S = {k: torch.cat(v) for k, v in seen[b].items()}; right = S["right"]; good = (right > 0.55).float()
    order = torch.randperm(len(right), generator=torch.Generator().manual_seed(0)); A, B = order[: len(order) // 2], order[len(order) // 2:]
    always = max(good[B].mean().item(), 1 - good[B].mean().item()); row = {"right": right.mean().item(), "deserve trust (6 or more right)": good.mean().item(), "always the commoner answer": always}
    for sign in ("stand-out", "agreement"):
        v = S[sign]; cuts = torch.quantile(v[A], torch.linspace(0.02, 0.98, 49))
        cut = max(cuts, key=lambda c: ((v[A] > c).float() == good[A]).float().mean().item())                    # cut-off chosen on half the readings ...
        row[sign] = dict(rank=rank_match(v, right), thirds=[right[i].mean().item() for i in v.argsort().chunk(3)], cut=cut.item(), right_calls=((v[B] > cut).float() == good[B]).float().mean().item())      # ... scored on the other half
    result["blocks"][b + 1] = row
    print(f"after block {b+1:2d}: J-lens {row['right']:.0%} right | " + " | ".join(f"{s}: rank {row[s]['rank']:+.2f}, thirds {row[s]['thirds'][0]:.0%} {row[s]['thirds'][1]:.0%} {row[s]['thirds'][2]:.0%}, right calls {row[s]['right_calls']:.0%}" for s in ("stand-out", "agreement")) + f" (always the commoner answer {always:.0%})", flush=True)
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/trust.json", "w"), indent=1)
