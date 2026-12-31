"""Step 11. Do other words cover for the one we remove?
An idea can sit in several words at once ("heard", "loud", "noise"). Then taking out one of them may show too little.
For each text and depth, pick a few other words, blank them, and ask what the thought in the slot does THEN:

  alone             = nothing else is touched (the answer key of steps 1 to 10)
  look-alikes gone  = the words whose thoughts look most like the one in the slot were blanked first
  others gone       = as many words that don't look like it were blanked first (the control)
  best backup gone  = the one word that covers most for the slot was blanked first, found by trying them all ("search")

The words can stand before or after the slot, so effects are measured further on, on 15 words that are never blanked.
Usage: python experiments/11_backup_words.py MODEL FOLDER STEM LENSFILE OUT [half] [search] [n=300] [k=1,2,4,8]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.rest import average_states, rest, states, with_blanks
from lenskit.score import match, unit
from lenskit.text import TEST, common_words, mixed, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
option = dict(a.split("=") for a in sys.argv[6:] if "=" in a)
N, KS = int(option.get("n", 300)), [int(k) for k in option.get("k", "1,2,4,8").split(",")]
SLOT, LENGTH, BATCH = 16, 40, 50
AROUND = [i for i in range(1, 25) if i != SLOT]        # words that may be blanked: 15 before the slot and 8 after it
NEAR, FAR = slice(17, 32), slice(25, 40)               # NEAR = the 15 later words of steps 1 to 10, FAR = 15 words after all blanked ones
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)

model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
CUT = int(0.05 * len(vocab))
def words(final): return final @ rows.T

saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"])
J = published("J-lens", folder, stem); J = {b: J[b].float().to(device) for b in blocks}
M = {b: saved["tables"]["removal: later"][b].float().to(device) for b in blocks}
blank, spread = average_states(model, mixed(model.tok, LENGTH, 4000, seed=9), blocks, BATCH)
for b in blocks:
    blank[b][SLOT] = saved["blank"][b].float().to(device)                              # the slot keeps the blank its lens was fitted with
say("loaded", name, "|", len(vocab), "words, top 5% =", CUT)

keep, info = {}, {}
def grade(kind, b, key, claims, change):
    """For each lens: how well it matches the real change, the share of its ten words in the top 5% (right) and in the bottom 5% (pushed down)."""
    real = words(change)
    row = keep.setdefault((kind, b + 1, key), {})
    row.setdefault("size", []).append(real.std(-1).cpu())
    for lens, claim in claims.items():
        ten = claim.topk(10, -1).indices
        place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
        row.setdefault(lens, []).append(torch.stack([match(claim, real), (place < CUT).float().mean(-1), (place >= len(vocab) - CUT).float().mean(-1)]).cpu())
        if key == "alone, near": row.setdefault(lens + " places", []).append(place.cpu())

for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, N, seed=61)
    for i in range(0, len(texts), BATCH):
        ids = texts[i:i + BATCH]; n = len(ids)
        slot = torch.full((n, 1), SLOT, device=device)
        kept, final = states(model, ids, blocks)
        normal = final[:, FAR].mean(1)
        for b in blocks:
            h = kept[b]; thought = (h - blank[b])[:, :25] / spread[b][1:25].mean(0)      # every number on the same scale, so a few loud ones don't decide
            claims = {"J-lens": words(read(model, J[b], h[:, SLOT], blank[b][SLOT], True)),
                      "removal lens": words(read(model, M[b], h[:, SLOT], blank[b][SLOT], False)),
                      "similar words": words(model.word_rows[ids[:, SLOT].to(device)].float())}
            def after_blanking(places): return rest(model, b, with_blanks(h, blank[b], places))
            f = after_blanking(slot)
            grade(kind, b, "alone, near", claims, final[:, NEAR].mean(1) - f[:, NEAR].mean(1))
            grade(kind, b, "alone", claims, normal - f[:, FAR].mean(1))
            alone = (normal - f[:, FAR].mean(1))
            u = thought / thought.norm(dim=-1, keepdim=True); alike = (u[:, AROUND] * u[:, SLOT, None]).sum(-1)
            order = torch.tensor(AROUND, device=device)[alike.argsort(-1, descending=True)]          # most alike first
            shuffle = torch.rand(n, len(AROUND) - 8, generator=torch.Generator().manual_seed(i)).argsort(-1).to(device)
            groups = {"look-alikes": order[:, :8], "others": order[:, 8:].gather(1, shuffle)}
            info.setdefault((kind, b + 1), []).append(torch.cat([order[:, :8].float(), alike.sort(-1, descending=True).values[:, :8]], 1).cpu())
            for label, places in groups.items():
                for k in KS:
                    without = after_blanking(places[:, :k])[:, FAR].mean(1)
                    both = after_blanking(torch.cat([places[:, :k], slot], 1))[:, FAR].mean(1)
                    grade(kind, b, f"{label} gone, {k}", claims, without - both)                    # what the slot does once they are gone
                    grade(kind, b, f"{label} and slot, {k}", claims, normal - both)                 # what all of them do together
                    grade(kind, b, f"{label} only, {k}", claims, normal - without)                  # what they do without the slot
            if "search" in sys.argv:
                best, size, where = torch.zeros(n, normal.shape[1], device=device), torch.zeros(n, device=device), torch.zeros(n, device=device)
                for place in AROUND:
                    one = torch.full((n, 1), place, device=device)
                    change = after_blanking(one)[:, FAR].mean(1) - after_blanking(torch.cat([one, slot], 1))[:, FAR].mean(1)
                    s = words(change).std(-1); better = s > size
                    best[better], size[better], where[better] = change[better], s[better], float(place)
                grade(kind, b, "best backup gone", claims, best); info.setdefault((kind, b + 1, "best backup"), []).append(where.cpu())
    say("done", kind)

keep = {k: {q: torch.cat(v, -1 if v[0].dim() == 2 and "places" not in q else 0) for q, v in row.items()} for k, row in keep.items()}
os.makedirs(out, exist_ok=True)
torch.save({"model": name, "keep": keep, "info": {k: torch.cat(v) for k, v in info.items()}, "words": len(vocab)}, f"{out}/backup_words.pt")

kinds, result = list(TEST), {}
keys = sorted({k[2] for k in keep})
for b in blocks:
    r = result[b + 1] = {}
    for key in keys:
        r[key] = {q: [sum(keep[(s, b + 1, key)][q][j].mean().item() for s in kinds) / len(kinds) for j in range(3)] for q in ("J-lens", "removal lens", "similar words")}
        ratio = [(keep[(s, b + 1, key)]["size"] / keep[(s, b + 1, "alone")]["size"]).median().item() for s in kinds]
        r[key]["size compared with alone"] = sum(ratio) / len(kinds)
    print(f"\n== after block {b + 1}   (right words / pushed-down words out of ten named, in %)")
    for key in keys:
        v = r[key]; print(f"  {key:26s} size x{v['size compared with alone']:.2f} | " + " | ".join(f"{q}: {100 * v[q][1]:4.1f} / {100 * v[q][2]:4.1f}" for q in ("J-lens", "removal lens", "similar words")))
json.dump({"model": name, "texts": N * len(kinds), "blocks": result}, open(f"{out}/backup_words.json", "w"), indent=1)
say("saved")
