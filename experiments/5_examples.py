"""Step 5. Real readings to look at, chosen at random (not picked by hand). Feeds the interactive page.
Usage: python experiments/5_examples.py MODEL FOLDER STEM KIND LENSFILE OUR_LENS OUT [half]"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import match, unit
from lenskit.text import TEST, common_words, pieces

name, folder, stem, kind, lensfile, ours, out = sys.argv[1:8]
SLOT, AFTER, LENGTH = 16, 15, 32
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model(name, device, torch.bfloat16 if "half" in sys.argv else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
def words(final): return final.float().to(device) @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
J = published(kind, folder, stem)
examples = []
for source, how_many in (("wikipedia", 24), ("news", 12), ("stories", 12), ("chats", 12)):
    texts = pieces(model.tok, TEST[source], LENGTH, 400, seed=11)
    # keep places where the slot holds a whole ordinary word
    good = [i for i in range(len(texts)) if (w := model.tok.decode(texts[i, SLOT:SLOT + 1])).startswith(" ") and w[1:].isalpha() and len(w) > 4 and model.tok.decode(texts[i, SLOT + 1:SLOT + 2])[:1] in " .,;:?!"]
    texts = texts[good[:how_many]]
    T = removals(model, texts, SLOT, AFTER, blocks, blank, 32)
    for i in range(len(texts)):
        examples.append(dict(kind=source, before=model.tok.decode(texts[i, :SLOT]), word=model.tok.decode(texts[i, SLOT:SLOT + 1]), after=model.tok.decode(texts[i, SLOT + 1:]), depths={}))
    for b in blocks:
        real = words(T[b]["later"]); top = int(0.05 * len(vocab))
        guesses = {"J-lens": words(read(model, J[b].float().to(device), T[b]["state"], blank[b], True))}
        g = words(read(model, saved["tables"][ours][b].float().to(device), T[b]["state"], blank[b], False))
        guesses["ours"] = g
        agree = match(guesses["J-lens"], guesses["ours"])
        for i in range(len(texts)):
            row = {"agree": round(agree[i].item(), 3), "really": [model.tok.decode([vocab[j].item()]) for j in real[i].topk(10).indices]}
            for k, q in guesses.items():
                best = q[i].topk(10).indices
                row[k] = dict(words=[model.tok.decode([vocab[j].item()]) for j in best], right=[bool((real[i] > real[i][j]).sum() < top) for j in best], stand_out=round((unit(q[i]).topk(10).values.mean() * len(vocab) ** 0.5).item(), 2))
            examples[len(examples) - len(texts) + i]["depths"][b + 1] = row
os.makedirs(out, exist_ok=True); json.dump({"model": name, "blocks": len(model.blocks), "examples": examples}, open(f"{out}/examples.json", "w"), indent=0); print(len(examples), "examples saved")
