"""Step 13. Which part of GPT-2 pushes the J-lens's words down?
Late in GPT-2, many words the J-lens names fall because of the thought instead of rising. GPT-2 has two heads that are known to
push down words that already appeared (McDougall and others, "Copy Suppression"): head 10.7 and head 11.10, counting from 0.
The test: remove the thought as before, but keep some heads from reacting, by giving them the output they had in the untouched run.
If a head is behind the push, the pushed-down words should go away when it can't react.

Usage: python experiments/13_pushed_down.py LENSFILE OUT [n=300]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.rest import rest, states
from lenskit.text import TEST, common_words, pieces

lensfile, out = sys.argv[1:3]
option = dict(a.split("=") for a in sys.argv[3:] if "=" in a); N = int(option.get("n", 300))
SLOT, LENGTH, BATCH = 16, 32, 50
KNOWN = ((10, 7), (11, 10))
device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()
model = Model("openai-community/gpt2", device)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0); CUT = int(0.05 * len(vocab))
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
J = published("J-lens", "gpt2-small", "gpt2"); M = saved["tables"]["removal: later"]
SIZE = model.width // 12                                                                  # numbers per head

usual, frozen = {}, []                                                                    # each head's output in the untouched run; the heads to freeze now
def heads(block):
    def hook(module, inputs):
        z = inputs[0]
        if frozen == ["record"]: usual[block] = z.clone(); return None
        mine = [h for q, h in frozen if q == block]
        if not mine: return None
        z = z.clone()
        for h in mine: z[..., h * SIZE:(h + 1) * SIZE] = usual[block][..., h * SIZE:(h + 1) * SIZE]
        return (z,)
    return hook
for q in range(12): model.blocks[q].attn.c_proj.register_forward_pre_hook(heads(q))

pairs = [((10, i), (11, j)) for i in range(12) for j in range(12)]
some = [KNOWN] + [p for p in (((10, 1), (11, 4)), ((10, 3), (11, 6)), ((10, 9), (11, 1)), ((10, 5), (11, 8)), ((10, 11), (11, 3)))]
tests = {b: {"nothing frozen": []} | {" + ".join(f"{q}.{h}" for q, h in p): list(p) for p in (pairs if b == 9 else some)} | ({f"{q}.{h}": [(q, h)] for q in (10, 11) for h in range(12)} if b == 9 else {"10.7": [KNOWN[0]], "11.10": [KNOWN[1]]}) for b in blocks}
score = {}
for kind in TEST:
    texts = pieces(model.tok, TEST[kind], LENGTH, N, seed=61)
    for i in range(0, len(texts), BATCH):
        ids = texts[i:i + BATCH]
        frozen[:] = ["record"]; kept, final = states(model, ids, blocks); frozen[:] = []
        for b in blocks:
            x = kept[b][:, SLOT]; h = kept[b].clone(); h[:, SLOT] = blank[b]
            claim = {"J-lens": read(model, J[b].float().to(device), x, blank[b], True) @ rows.T, "removal lens": read(model, M[b].float().to(device), x, blank[b], False) @ rows.T}
            for label, which in tests[b].items():
                frozen[:] = which
                real = (final[:, SLOT + 1:].mean(1) - rest(model, b, h)[:, SLOT + 1:].mean(1)) @ rows.T
                frozen[:] = []
                row = score.setdefault((b + 1, label), {}).setdefault(kind, {"size": []}); row["size"].append(real.std(-1).cpu())
                for lens, c in claim.items():
                    ten = c.topk(10, -1).indices; place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
                    row.setdefault(lens, []).append(torch.stack([(place < CUT).float().mean(-1), (place >= len(vocab) - CUT).float().mean(-1)]).cpu())
    print(f"[{time.time() - start:5.0f}s] done", kind, flush=True)
os.makedirs(out, exist_ok=True); result = {}
for (b, label), by_kind in score.items():
    r = result.setdefault(b, {})[label] = {lens: [sum(torch.cat(v[lens], -1)[j].mean().item() for v in by_kind.values()) / len(by_kind) for j in range(2)] for lens in ("J-lens", "removal lens")}
    r["size"] = sum(torch.cat(v["size"]).mean().item() for v in by_kind.values()) / len(by_kind)
torch.save({k: {s: {q: torch.cat(v, -1) for q, v in row.items()} for s, row in by.items()} for k, by in score.items()}, f"{out}/pushed_down.pt")
json.dump({"model": "openai-community/gpt2", "texts": N * len(TEST), "blocks": result}, open(f"{out}/pushed_down.json", "w"), indent=1)
for b, r in result.items():
    print(f"\n== after block {b}   (right / pushed down, in %)")
    order = sorted(r, key=lambda k: r[k]["J-lens"][1])
    for label in [k for k in ("nothing frozen", "10.7 + 11.10", "10.7", "11.10") if k in r] + order[:8] + order[-3:]:
        v = r[label]; print(f"  frozen: {label:18s} J-lens {100 * v['J-lens'][0]:4.1f} / {100 * v['J-lens'][1]:4.1f} | removal lens {100 * v['removal lens'][0]:4.1f} / {100 * v['removal lens'][1]:4.1f} | size {v['size']:.3f}")
