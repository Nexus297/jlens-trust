"""Step 12. Take out ONE concept and leave the rest of the state alone (GPT-2 and Llama, which have public SAEs).
A state is a mix of concepts. A sparse autoencoder (SAE) splits it into features that mostly stand for one concept each.
Here we take the strongest feature in the slot. Very common ones (active on more than 1 word in 100) are skipped, as they hardly stand for a concept.

  slot only   = the feature is taken out of the slot
  everywhere  = it is taken out of all 24 words around the slot that have it
  once gone elsewhere = what taking it out of the slot does when it was already taken out of the other words

The lenses are asked about the feature alone. "Feature page" is the list of top words that Neuronpedia shows for a feature:
its direction read straight through the model's word table.
Usage: python experiments/12_single_concepts.py MODEL FOLDER STEM LENSFILE OUT [half] [n=300]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.rest import rest, states
from lenskit.sae import SAE
from lenskit.score import match
from lenskit.text import TEST, common_words, mixed, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
option = dict(a.split("=") for a in sys.argv[6:] if "=" in a); N = int(option.get("n", 300))
SLOT, LENGTH, BATCH, RARE = 16, 40, 50, 0.01
NEAR, FAR = slice(17, 32), slice(25, 40)
device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0); CUT = int(0.05 * len(vocab))
def words(final): return final @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"])
J = published("J-lens", folder, stem); J = {b: J[b].float().to(device) for b in blocks}
M = {b: saved["tables"]["removal: later"][b].float().to(device) for b in blocks}
fit_texts = mixed(model.tok, LENGTH, 2000, seed=9)

sae = {b: SAE(name, b, device) for b in blocks}
common = {b: 0 for b in blocks}
for i in range(0, len(fit_texts), BATCH):
    kept, _ = states(model, fit_texts[i:i + BATCH], blocks)
    for b in blocks: common[b] = common[b] + (sae[b].strengths(kept[b][:, 1:]) > 0).float().mean((0, 1)) / (len(fit_texts) / BATCH)
kept, _ = states(model, pieces(model.tok, TEST["news"], LENGTH, 50, seed=62), blocks)
say("loaded |", len(vocab), "words, top 5% =", CUT, "| share explained by the features:", {b + 1: round(sae[b].explained(kept[b][:, 1:].flatten(0, 1)), 2) for b in blocks})

keep, info = {}, {}
def grade(kind, b, key, claims, change):
    real = words(change); row = keep.setdefault((kind, b + 1, key), {}); row.setdefault("size", []).append(real.std(-1).cpu())
    for lens, claim in claims.items():
        ten = claim.topk(10, -1).indices; place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
        row.setdefault(lens, []).append(torch.stack([match(claim, real), (place < CUT).float().mean(-1), (place >= len(vocab) - CUT).float().mean(-1)]).cpu())

for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, N, seed=61)
    for i in range(0, len(texts), BATCH):
        ids = texts[i:i + BATCH]; n = len(ids); each = torch.arange(n, device=device)
        kept, final = states(model, ids, blocks); now, near, far = final[:, SLOT], final[:, NEAR].mean(1), final[:, FAR].mean(1)
        for b in blocks:
            h = kept[b]; x = h[:, SLOT]
            a = sae[b].strengths(h[:, 1:25])                                                   # texts x words 1 to 24 x features
            pick = (a[:, SLOT - 1] * sae[b].length * (common[b] < RARE)).argmax(-1)
            strength = a[each, :, pick]                                                   # how active the picked feature is in every word
            part = strength[..., None] * sae[b].direction(pick)[:, None]                   # what it adds to each state
            v = part[:, SLOT - 1]
            def without(which):
                g = h.clone(); g[:, 1:25] = g[:, 1:25] - part * which[None, :, None]; return rest(model, b, g)
            slot = torch.zeros(24, device=device); slot[SLOT - 1] = 1
            itself = words(model.word_rows[ids[:, SLOT].to(device)].float()); empty = saved["blank"][b].float().to(device)
            claims = {"J-lens": words(read(model, J[b], x, x - v, True)), "removal lens": words(v @ M[b].T), "feature page": words(v), "similar words": itself}
            whole = {"J-lens": words(read(model, J[b], x, empty, True)), "removal lens": words(read(model, M[b], x, empty, False)),
                     "feature page": words(x - empty), "similar words": itself}
            f_slot, f_else, f_all = without(slot), without(1 - slot), without(slot * 0 + 1)
            g = h.clone(); g[:, SLOT] = empty; f_cell = rest(model, b, g)
            grade(kind, b, "whole thought, next word", whole, now - f_cell[:, SLOT])
            grade(kind, b, "concept, slot only, next word", claims, now - f_slot[:, SLOT])
            grade(kind, b, "whole thought, near", whole, near - f_cell[:, NEAR].mean(1))
            grade(kind, b, "whole thought", whole, far - f_cell[:, FAR].mean(1))
            grade(kind, b, "concept, slot only, near", claims, near - f_slot[:, NEAR].mean(1))
            grade(kind, b, "concept, slot only", claims, far - f_slot[:, FAR].mean(1))
            grade(kind, b, "concept, everywhere", claims, far - f_all[:, FAR].mean(1))
            grade(kind, b, "concept, slot once gone elsewhere", claims, f_else[:, FAR].mean(1) - f_all[:, FAR].mean(1))
            others = (strength > 0).sum(-1) - (strength[:, SLOT - 1] > 0).long()
            info.setdefault((kind, b + 1), []).append(torch.stack([pick.float(), strength[:, SLOT - 1], others.float(), common[b][pick], (a[:, SLOT - 1] > 0).sum(-1).float()], 1).cpu())
    say("done", kind)

keep = {k: {q: torch.cat(v, -1) for q, v in row.items()} for k, row in keep.items()}; info = {k: torch.cat(v) for k, v in info.items()}
os.makedirs(out, exist_ok=True); torch.save({"keep": keep, "info": info, "words": len(vocab)}, f"{out}/single_concepts.pt")
kinds, result = list(TEST), {}
for b in blocks:
    r = result[b + 1] = {}
    ok = {s: info[(s, b + 1)][:, 1] > 0 for s in kinds}; shared = {s: ok[s] & (info[(s, b + 1)][:, 2] > 0) for s in kinds}
    r["has a concept"] = sum(ok[s].float().mean().item() for s in kinds) / len(kinds)
    r["shared with another word"] = sum((shared[s].sum() / ok[s].sum()).item() for s in kinds) / len(kinds)
    r["features active in the slot"] = sum(info[(s, b + 1)][:, 4].mean().item() for s in kinds) / len(kinds)
    print(f"\n== after block {b + 1}: {r['has a concept']:.0%} of texts have a concept in the slot, {r['shared with another word']:.0%} of those concepts are also in another word, {r['features active in the slot']:.0f} features active")
    for only, which in (("all", ok), ("shared", shared)):
        for key in sorted({k[2] for k in keep}):
            v = {q: [sum(keep[(s, b + 1, key)][q][j][which[s]].mean().item() for s in kinds) / len(kinds) for j in range(3)] for q in ("J-lens", "removal lens", "feature page", "similar words")}
            base = "concept, slot only, near" if key.endswith("near") else "concept, slot only, next word" if key.endswith("next word") else "concept, slot only"
            v["size compared with slot only"] = sum((keep[(s, b + 1, key)]["size"][which[s]] / keep[(s, b + 1, base)]["size"][which[s]]).median().item() for s in kinds) / len(kinds)
            r[f"{key} [{only}]"] = v
            print(f"  {only:6s} {key:34s} size x{v['size compared with slot only']:6.2f} | " + " | ".join(f"{q}: {100 * v[q][1]:4.1f} / {100 * v[q][2]:4.1f}" for q in ("J-lens", "removal lens", "feature page", "similar words")))
json.dump({"model": name, "texts": N * len(kinds), "blocks": result}, open(f"{out}/single_concepts.json", "w"), indent=1); say("saved")
