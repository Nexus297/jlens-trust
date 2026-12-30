"""Step 4. Can a lens still see a step the model never writes down?
Usage: python experiments/4_steps.py MODEL FOLDER STEM KINDS LENSFILE OUT [sums] [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from items import ITEMS, SUM_ITEMS
from lenskit.lens import published, read
from lenskit.model import Model, first
name, folder, stem, kinds, lensfile, out = sys.argv[1:7]; kinds = kinds.split(","); device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
P = {k: published(k, folder, stem) for k in kinds}; P = {k: {b: P[k][b].float().to(device) for b in blocks} for k in kinds}
all_rows = model.word_rows.float(); eye = torch.eye(model.width, device=device); tables = {k: {b: t.float().to(device) for b, t in T.items()} for k, T in saved["tables"].items()}
def token(w): return model.tok(w, add_special_tokens=False).input_ids


@torch.no_grad()
def readings(question):
    """The model's next word, and what every lens says at the last word of the question."""
    ids = torch.tensor([model.tok(question).input_ids]).to(device); kept, hooks = {}, []
    for b in blocks:
        def keep(m, i, o, b=b): kept[b] = first(o)[0, -1:].float()
        hooks.append(model.blocks[b].register_forward_hook(keep))
    final = model.core(ids).last_hidden_state[0, -1].float()
    for h in hooks: h.remove()
    R = {}
    for b in blocks:
        h = kept[b]
        R["logit lens", b] = read(model, eye, h, blank[b], True)
        for k in kinds: R[k, b] = read(model, P[k][b], h, blank[b], True); R[k + " (usual way, blank not subtracted)", b] = model.norm((h @ P[k][b].T).to(next(model.norm.parameters()).dtype)).float()
        for k, T in tables.items(): R[k, b] = read(model, T[b], h, blank[b], False)
    return (final @ all_rows.T).argmax().item(), {key: (v @ all_rows.T)[0] for key, v in R.items()}


result = {"model": name}
for label, items in [("facts", ITEMS)] + ([("sums", SUM_ITEMS)] if "sums" in sys.argv else []):
    items = [(q, token(m), token(a)) for q, m, a in items]; items = [(q, m[0], a[0]) for q, m, a in items if len(m) == 1]; ranks, control, right = {}, {}, []
    for i, (q, m, a) in enumerate(items):
        said, R = readings(q); right.append(said == a); wrong = items[(i + 7) % len(items)][1]                  # another question's middle step, as a control
        for key, s in R.items(): ranks.setdefault(key, []).append((s > s[m]).sum().item() + 1); control.setdefault(key, []).append((s > s[wrong]).sum().item() + 1)
    ok = torch.tensor(right); print(f"\n{label}: right answer to {ok.sum().item()} of {len(items)} questions; only those count"); res = {}
    if ok.sum() == 0: continue
    for k in dict.fromkeys(key[0] for key in ranks):
        r = torch.tensor([ranks[k, b] for b in blocks])[:, ok]; c = torch.tensor([control[k, b] for b in blocks])[:, ok]; best = r.min(0).values
        res[k] = dict(top10=(best <= 10).float().mean().item(), control_top10=(c.min(0).values <= 10).float().mean().item(), typical=best.float().log().mean().exp().item(), by_block={b + 1: (r[i] <= 10).float().mean().item() for i, b in enumerate(blocks)})
        print(f"  {k:52s} middle step in the top 10: {res[k]['top10']:.0%} (another question's step: {res[k]['control_top10']:.0%})  typical best place {res[k]['typical']:.0f}   by block " + " ".join(f"{b}:{v:.0%}" for b, v in res[k]["by_block"].items()))
    result[label] = dict(asked=len(items), right=int(ok.sum()), lenses=res)
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/steps.json", "w"), indent=1)
