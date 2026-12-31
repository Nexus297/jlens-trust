"""Step 14. How do other words cover for the one we remove?
Later words read earlier ones through attention, and attention is shared out: every word's attention adds up to 1. So when a word is
blanked, later words may simply look more at the others. To test this, remove the thought in the slot in two ways:

  usual     = attention is free to move, as in steps 1 to 13
  kept      = every attention pattern stays as it was in the untouched run, so nobody can look elsewhere

If moving attention is what covers for the word, its own words should come out much more clearly with the patterns kept.
Usage: python experiments/14_attention.py MODEL FOLDER STEM LENSFILE OUT [half] [n=300]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.rest import average_states, rest, states, with_blanks
from lenskit.score import match
from lenskit.text import TEST, common_words, mixed, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
option = dict(a.split("=") for a in sys.argv[6:] if "=" in a); N = int(option.get("n", 300))
SLOT, LENGTH, BATCH, K = 16, 40, 50, 4
AROUND, FAR = [i for i in range(1, 25) if i != SLOT], slice(25, 40)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)

memory, mode = {}, {"now": "free"}
def attention(module, query, key, value, mask, scaling=None, dropout=0.0, **kw):
    """The usual attention, written out, so that a pattern can be stored ("store") or used again ("reuse")."""
    share = getattr(module, "num_key_value_groups", 1)                                    # some models let several heads share their keys and values
    if share > 1: key, value = key.repeat_interleave(share, 1), value.repeat_interleave(share, 1)
    if mode["now"] == "reuse": pattern = memory[module.layer_idx]
    else:
        pattern = query @ key.transpose(-1, -2) * (query.shape[-1] ** -0.5 if scaling is None else scaling)
        if mask is not None: pattern = pattern + mask[..., :key.shape[-2]]
        pattern = pattern.softmax(-1, dtype=torch.float32).to(value.dtype)
        if mode["now"] == "store": memory[module.layer_idx] = pattern
    return (pattern @ value).transpose(1, 2).contiguous(), pattern
AttentionInterface.register("written out", attention)
AttentionMaskInterface.register("written out", eager_mask)

model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
check = pieces(model.tok, TEST["news"], LENGTH, 8, seed=61); before = states(model, check, [0])[1]
model.lm.set_attn_implementation("written out"); after = states(model, check, [0])[1]
gap = ((before - after).abs().mean() / before.abs().mean()).item()
say("written-out attention gives the same result as the usual one, up to", round(gap, 5)); assert gap < 0.02
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0); CUT = int(0.05 * len(vocab))
def words(final): return final @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"])
J = published("J-lens", folder, stem); J = {b: J[b].float().to(device) for b in blocks}
M = {b: saved["tables"]["removal: later"][b].float().to(device) for b in blocks}
blank, spread = average_states(model, mixed(model.tok, LENGTH, 4000, seed=9), blocks, BATCH)
for b in blocks: blank[b][SLOT] = saved["blank"][b].float().to(device)
say("loaded", name)

keep = {}
def grade(kind, b, key, claims, change):
    real = words(change); row = keep.setdefault((kind, b + 1, key), {}); row.setdefault("size", []).append(real.std(-1).cpu())
    for lens, claim in claims.items():
        ten = claim.topk(10, -1).indices; place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
        row.setdefault(lens, []).append(torch.stack([match(claim, real), (place < CUT).float().mean(-1), (place >= len(vocab) - CUT).float().mean(-1)]).cpu())
for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, N, seed=61)
    for i in range(0, len(texts), BATCH):
        ids = texts[i:i + BATCH]; n = len(ids); slot = torch.full((n, 1), SLOT, device=device)
        mode["now"] = "store"; kept, final = states(model, ids, blocks); normal = final[:, FAR].mean(1)
        for b in blocks:
            h = kept[b]; thought = (h - blank[b])[:, :25] / spread[b][1:25].mean(0)
            claims = {"J-lens": words(read(model, J[b], h[:, SLOT], blank[b][SLOT], True)), "removal lens": words(read(model, M[b], h[:, SLOT], blank[b][SLOT], False)),
                      "similar words": words(model.word_rows[ids[:, SLOT].to(device)].float())}
            u = thought / thought.norm(dim=-1, keepdim=True); alike = (u[:, AROUND] * u[:, SLOT, None]).sum(-1)
            order = torch.tensor(AROUND, device=device)[alike.argsort(-1, descending=True)][:, :K]
            def after_blanking(places, how):
                mode["now"] = how; return rest(model, b, with_blanks(h, blank[b], places))[:, FAR].mean(1)
            both = torch.cat([order, slot], 1)
            grade(kind, b, "alone, attention free", claims, normal - after_blanking(slot, "free"))
            grade(kind, b, "alone, attention kept", claims, normal - after_blanking(slot, "reuse"))
            grade(kind, b, "look-alikes gone, attention free", claims, after_blanking(order, "free") - after_blanking(both, "free"))
            grade(kind, b, "look-alikes gone, attention kept", claims, after_blanking(order, "reuse") - after_blanking(both, "reuse"))
    say("done", kind)
keep = {k: {q: torch.cat(v, -1) for q, v in row.items()} for k, row in keep.items()}
os.makedirs(out, exist_ok=True); torch.save({"model": name, "keep": keep, "words": len(vocab)}, f"{out}/attention.pt")
kinds, result = list(TEST), {}
for b in blocks:
    r = result[b + 1] = {}; print(f"\n== after block {b + 1}   (right words out of ten named, in %)")
    for key in ("alone, attention free", "alone, attention kept", "look-alikes gone, attention free", "look-alikes gone, attention kept"):
        v = r[key] = {q: [sum(keep[(s, b + 1, key)][q][j].mean().item() for s in kinds) / len(kinds) for j in range(3)] for q in ("J-lens", "removal lens", "similar words")}
        v["size compared with alone"] = sum((keep[(s, b + 1, key)]["size"] / keep[(s, b + 1, "alone, attention free")]["size"]).median().item() for s in kinds) / len(kinds)
        print(f"  {key:34s} size x{v['size compared with alone']:.2f} | " + " | ".join(f"{q}: {100 * v[q][1]:4.1f}" for q in ("J-lens", "removal lens", "similar words")))
json.dump({"model": name, "texts": N * len(kinds), "blocks": result}, open(f"{out}/attention.json", "w"), indent=1); say("saved")
