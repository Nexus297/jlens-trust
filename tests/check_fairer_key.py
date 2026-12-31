"""A second, separately written version of the fairer key, compared text by text with the saved scores of GPT-2.
It uses plain full runs and loops, and none of the shortcuts in lenskit/rest.py and lenskit/backup.py.
The blanks have to be measured first, which takes a few minutes on a CPU. Usage: python tests/check_fairer_key.py"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.backup import blanks
from lenskit.lens import published
from lenskit.model import Model, first
from lenskit.text import TEST, common_words, pieces

model = Model("openai-community/gpt2", device="cpu")
saved, fair = torch.load("lenses/gpt2.pt", weights_only=True), torch.load("lenses/gpt2_fair.pt", weights_only=True)
blank, spread = blanks(model, saved["blank"], 50, "out/blanks_gpt2.pt")
scores = {name: torch.load(f"results/gpt2/{name}.pt", weights_only=True)["right"] for name in ("backup_words", "fair_scores")}
J = published("J-lens", "gpt2-small", "gpt2")
words = common_words(model.tok, 50257).tolist(); rows = model.word_rows[words]; rows = rows - rows.mean(0)


def run(ids, block, new):
    """One full run with some states replaced after a block. Returns the states as they were, and the final states."""
    seen = {}
    def swap(module, inputs, output):
        h = first(output).clone(); seen["states"] = h.clone()
        for place, state in new.items():
            h[0, place] = state
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    hook = model.blocks[block].register_forward_hook(swap)
    final = model.core(ids[None]).last_hidden_state[0]; hook.remove()
    return seen["states"][0], final


same = total = 0
for kind in ("stories", "maths"):
    texts = pieces(model.tok, TEST[kind], 40, 300, seed=61)[:12]
    for block in (1, 7):
        usual_size = spread[block][1:25].mean(0)
        for t, ids in enumerate(texts):
            h, _ = run(ids, block, {})
            slot, alike = (h[16] - blank[block][16]) / usual_size, []
            for place in range(1, 25):
                if place != 16:
                    other = (h[place] - blank[block][place]) / usual_size
                    alike.append((torch.dot(other, slot).item() / (other.norm() * slot.norm()).item(), place))
            four = [place for _, place in sorted(alike, reverse=True)[:4]]
            _, before = run(ids, block, {p: blank[block][p] for p in four})
            _, without = run(ids, block, {p: blank[block][p] for p in four + [16]})
            key = (before - without)[25:].mean(0) @ rows.T
            cut_off = key.sort(descending=True).values[int(0.05 * len(words)) - 1]
            thought, table = h[16] - blank[block][16], J[block].float()
            claims = {("backup_words", "look-alikes gone, 4", "J-lens"): model.norm(h[16] @ table.T) - model.norm(blank[block][16] @ table.T),
                      ("backup_words", "look-alikes gone, 4", "removal lens"): thought @ saved["tables"]["removal: later"][block].float().T,
                      ("fair_scores", "fair", "fair lens"): thought @ fair["tables"]["fair"][block].float().T}
            for (file, name, lens), claim in claims.items():
                right = sum((key[i] >= cut_off).item() for i in (claim @ rows.T).topk(10).indices.tolist())
                total += 1; same += right == scores[file][(kind, block + 1, name, lens)][t].item()
print(f"{same} of {total} readings get the same number of right words")
