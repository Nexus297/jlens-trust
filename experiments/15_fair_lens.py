"""Step 15. Fit a second lens on fairer removals.
The removal lens learned from removals with every other word left in place, so words that share the idea could cover for the removed one.
The fair lens learns from the same thoughts after their 4 look-alikes were blanked. A twin is fitted on the usual removals, with the same texts
and the same 15 words to look at, so that the only difference between the two is what was blanked first.
All lenses are then scored on new texts with the usual key, with the fairer key, and (GPT-2 only) on single concepts.

Usage: python experiments/15_fair_lens.py MODEL FOLDER STEM LENSFILE OUT [half] [fit=20000] [n=300]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import fit_best, published, read
from lenskit.model import Model
from lenskit.rest import average_states, rest, states, with_blanks
from lenskit.score import match
from lenskit.text import TEST, common_words, mixed, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
option = dict(a.split("=") for a in sys.argv[6:] if "=" in a); N, FIT = int(option.get("n", 300)), int(option.get("fit", 20000))
SLOT, LENGTH, BATCH, K = 16, 40, 50, 4
AROUND, FAR = [i for i in range(1, 25) if i != SLOT], slice(25, 40)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)

model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0); CUT = int(0.05 * len(vocab))
def words(final): return final.to(device).float() @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"])
J = published("J-lens", folder, stem); J = {b: J[b].float().to(device) for b in blocks}
M = {b: saved["tables"]["removal: later"][b].float().to(device) for b in blocks}
blank, spread = average_states(model, mixed(model.tok, LENGTH, 4000, seed=9), blocks, BATCH)
for b in blocks: blank[b][SLOT] = saved["blank"][b].float().to(device)
say("loaded", name)

def alike_first(h, b):
    """The other words, most similar thought first."""
    t = (h - blank[b])[:, :25] / spread[b][1:25].mean(0); u = t / t.norm(dim=-1, keepdim=True)
    return torch.tensor(AROUND, device=device)[(u[:, AROUND] * u[:, SLOT, None]).sum(-1).argsort(-1, descending=True)]
def changes(h, normal, b):
    """What the thought in the slot does: as it is ("usual"), and once its look-alikes are gone ("fair")."""
    slot = torch.full((len(h), 1), SLOT, device=device); like = alike_first(h, b)[:, :K]
    def after_blanking(places): return rest(model, b, with_blanks(h, blank[b], places))[:, FAR].mean(1)
    return {"usual": normal - after_blanking(slot), "fair": after_blanking(like) - after_blanking(torch.cat([like, slot], 1))}

texts = mixed(model.tok, LENGTH, FIT + 1000, seed=21); data = {b: {"thought": [], "usual": [], "fair": []} for b in blocks}
for i in range(0, len(texts), BATCH):
    kept, final = states(model, texts[i:i + BATCH], blocks)
    for b in blocks:
        data[b]["thought"].append((kept[b][:, SLOT] - blank[b][SLOT]).half().cpu())
        for q, v in changes(kept[b], final[:, FAR].mean(1), b).items(): data[b][q].append(v.half().cpu())
    if i % 5000 == 0: say(i, "texts")
tables = {"usual": {}, "fair": {}}
for b in blocks:
    d = {q: torch.cat(v).float().to(device) for q, v in data[b].items()}
    for q in tables:
        real = words(d[q][FIT:])
        table, strength = fit_best(d["thought"][:FIT], d[q][:FIT], d["thought"][FIT:], lambda guess: match(words(guess), real).mean().item())
        tables[q][b] = table; say(f"{q} lens after block {b + 1}: strength {strength}")
os.makedirs(out, exist_ok=True)
torch.save({"model": name, "texts": FIT, "blank": {b: blank[b][SLOT].cpu() for b in blocks}, "tables": {q: {b: v.half().cpu() for b, v in t.items()} for q, t in tables.items()}}, f"{out}/fair_lens.pt")

sae = {}
if name.endswith("gpt2"):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    for b in blocks: sae[b] = {k: v.to(device) for k, v in load_file(hf_hub_download("jbloom/GPT2-Small-SAEs-Reformatted", f"blocks.{b + 1}.hook_resid_pre/sae_weights.safetensors")).items()}
    def features(h, b):
        s = sae[b]; h = h - h.mean(-1, keepdim=True); return torch.relu((h - s["b_dec"]) @ s["W_enc"] + s["b_enc"])
    common = {b: 0 for b in blocks}
    for i in range(0, 2000, BATCH):
        kept, _ = states(model, texts[i:i + BATCH], blocks)
        for b in blocks: common[b] = common[b] + (features(kept[b][:, 1:], b) > 0).float().mean((0, 1)) / (2000 / BATCH)

keep = {}
def grade(kind, b, key, claims, change):
    real = words(change); row = keep.setdefault((kind, b + 1, key), {})
    for lens, claim in claims.items():
        ten = claim.topk(10, -1).indices; place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
        row.setdefault(lens, []).append(torch.stack([match(claim, real), (place < CUT).float().mean(-1)]).cpu())
for kind in TEST:
    test = pieces(model.tok, TEST[kind], LENGTH, N, seed=61)
    for i in range(0, len(test), BATCH):
        ids = test[i:i + BATCH]; kept, final = states(model, ids, blocks); normal = final[:, FAR].mean(1); itself = words(model.word_rows[ids[:, SLOT].to(device)])
        for b in blocks:
            h = kept[b]; x = h[:, SLOT]; t = x - blank[b][SLOT]
            claims = {"J-lens": words(read(model, J[b], x, blank[b][SLOT], True)), "removal lens": words(t @ M[b].T), "usual twin": words(t @ tables["usual"][b].T), "fair lens": words(t @ tables["fair"][b].T), "similar words": itself}
            for q, v in changes(h, normal, b).items(): grade(kind, b, q, claims, v)
            if sae:
                a = features(x, b); pick = (a * (common[b] < 0.01)).argmax(-1); v = a.gather(1, pick[:, None]) * sae[b]["W_dec"][pick]
                g = h.clone(); g[:, SLOT] = x - v
                claims = {"J-lens": words(read(model, J[b], x, x - v, True)), "removal lens": words(v @ M[b].T), "usual twin": words(v @ tables["usual"][b].T), "fair lens": words(v @ tables["fair"][b].T), "similar words": itself}
                grade(kind, b, "one concept", claims, normal - rest(model, b, g)[:, FAR].mean(1))
    say("done", kind)
keep = {k: {q: torch.cat(v, -1) for q, v in row.items()} for k, row in keep.items()}
torch.save({"model": name, "keep": keep, "words": len(vocab)}, f"{out}/fair_scores.pt")
kinds, result = list(TEST), {}
for b in blocks:
    r = result[b + 1] = {}; print(f"\n== after block {b + 1}   (right words out of ten named, in %)")
    for key in ("usual", "fair", "one concept"):
        if (kinds[0], b + 1, key) not in keep: continue
        r[key] = {q: sum(keep[(s, b + 1, key)][q][1].mean().item() for s in kinds) / len(kinds) for q in keep[(kinds[0], b + 1, key)]}
        print(f"  key: {key:12s} | " + " | ".join(f"{q}: {100 * v:4.1f}" for q, v in r[key].items()))
json.dump({"model": name, "texts": N * len(kinds), "blocks": result}, open(f"{out}/fair_lens.json", "w"), indent=1); say("saved")
