"""Step 17. Are the numbers exact enough?
Big models are often run with short, 16-bit numbers. We measure small changes, so rounding could blur the answer key. This runs the main test
three times on the same texts and compares the keys: bfloat16 (used for the two bigger models), the other 16-bit kind (float16), and full
32-bit numbers. To save space, the 32-bit run keeps the model in bfloat16, the form its files come in, and only the block that is at work
gets 32-bit numbers.

Usage: python experiments/17_precision.py MODEL FOLDER STEM LENSFILE OUT [tight] [n=30] [batch=35]"""
import gc, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.lens import published, read
from lenskit.model import Model, WordTable
from lenskit.rest import rest, states, with_blanks
from lenskit.score import match
from lenskit.text import TEST, common_words, pieces

name, folder, stem, lensfile, out = sys.argv[1:6]
option = dict(a.split("=") for a in sys.argv[6:] if "=" in a); N = int(option.get("n", 30))
SLOT, NEAR, BATCH, TIGHT = 16, slice(17, 32), int(option.get("batch", 35)), "tight" in sys.argv
device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()
def say(*a): print(f"[{time.time() - start:5.0f}s]", *a, flush=True)
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"])


def exact(name):
    """Every block turns into 32-bit just before it runs, and back again afterwards. Nothing is lost, because the files hold bfloat16 numbers."""
    model = Model(name, device, torch.bfloat16, TIGHT)
    for part in model.core.children():
        if isinstance(part, WordTable): part.table[0] = part.table[0].float()
        elif part is not model.blocks: part.to(torch.float32)
    for block in model.blocks:
        block.register_forward_pre_hook(lambda m, x: m.to(torch.float32) and None)
        block.register_forward_hook(lambda m, x, y: m.to(torch.bfloat16) and None)
    return model


def keys(model):
    """What removing the thought in the slot really does, and what each lens says, for every text and block."""
    J = published("J-lens", folder, stem); result = {b: {"real": [], "J-lens": [], "removal lens": []} for b in blocks}
    vocab = common_words(model.tok, model.word_rows.shape[0]); rows = model.rows_of(vocab); rows = rows - rows.mean(0)
    ids = torch.cat([pieces(model.tok, TEST[kind], 40, N, seed=61)[:N] for kind in TEST])
    for i in range(0, len(ids), BATCH):
        kept, final = states(model, ids[i:i + BATCH], blocks)
        for b in blocks:
            h, blank = kept[b], saved["blank"][b].float().to(device); every = blank.expand(h.shape[1], -1)
            gone = rest(model, b, with_blanks(h, every, torch.full((len(h), 1), SLOT, device=device)))
            result[b]["real"].append(((final - gone)[:, NEAR].mean(1) @ rows.T).cpu())
            result[b]["J-lens"].append((read(model, J[b].float().to(device), h[:, SLOT], blank, True) @ rows.T).cpu())
            result[b]["removal lens"].append(((h[:, SLOT] - blank) @ saved["tables"]["removal: later"][b].float().to(device).T @ rows.T).cpu())
    return {b: {k: torch.cat(v) for k, v in r.items()} for b, r in result.items()}


def right(claim, real):
    ten = claim.topk(10, -1).indices; place = (real[:, None, :] > real.gather(-1, ten)[..., None]).sum(-1)
    return (place < int(0.05 * real.shape[1])).float().mean().item()


found = {}
for kind, make in (("fp32", lambda: exact(name)), ("fp16", lambda: Model(name, device, torch.float16, TIGHT)), ("bf16", lambda: Model(name, device, torch.bfloat16, TIGHT))):
    model = make(); found[kind] = keys(model); say(kind, "done, any broken numbers:", bool(torch.isnan(found[kind][blocks[-1]]["real"]).any()))
    del model; gc.collect(); torch.cuda.empty_cache()
best, result = "fp32", {}
for b in blocks:
    r = result[b + 1] = {k: {"match of the key with the best one": match(v[b]["real"], found[best][b]["real"]).mean().item(),
                             "right words, J-lens": right(v[b]["J-lens"], v[b]["real"]), "right words, removal lens": right(v[b]["removal lens"], v[b]["real"])} for k, v in found.items()}
    print(f"after block {b + 1:2d} | " + " | ".join(f"{k}: key match {v['match of the key with the best one']:.3f}, J {100 * v['right words, J-lens']:.1f}, removal {100 * v['right words, removal lens']:.1f}" for k, v in r.items()))
os.makedirs(out, exist_ok=True); json.dump({"model": name, "texts": N * len(TEST), "compared with": best, "blocks": result}, open(f"{out}/precision.json", "w"), indent=1); say("saved")
