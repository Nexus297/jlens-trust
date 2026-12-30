"""Step 1. Fit our own lenses on real removals.
Usage: python experiments/1_fit.py MODEL FOLDER STEM KINDS BLOCKS TEXTS OUT [SLOPE_TEXTS SLOPE_BATCH] [half] [later] [seed=N]
SLOPE_TEXTS > 0 also builds our own J-lens on the same mix of texts, as a fair comparison (`later`: only for the later words).
Another seed draws other texts for fitting.
Saves lenses.pt: the blank and one table per block for each lens."""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import TIMES, average_state, removals
from lenskit.lens import fit_best
from lenskit.model import Model
from lenskit.score import match
from lenskit.slope import slope_tables
from lenskit.text import common_words, mixed

name, folder, stem, kinds, blocks, n, out = sys.argv[1:8]
kinds, blocks, n = kinds.split(","), [int(b) for b in blocks.split(",")], int(n)
slope_texts, slope_batch = (int(sys.argv[8]), int(sys.argv[9])) if len(sys.argv) > 9 else (0, 0)
half = "half" in sys.argv; slope_times = ("later",) if "later" in sys.argv else TIMES
seed = 0
for option in sys.argv:
    if option.startswith("seed="):
        seed = int(option[5:])
SLOT, AFTER, LENGTH, BATCH = 16, 15, 32, 128          # the slot is word 17; we follow the next 15 words
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
start = time.time()
def say(*a): print(f"[{time.time()-start:5.0f}s]", *a, flush=True)

model = Model(name, device, torch.bfloat16 if half else torch.float32)
vocab = common_words(model.tok, model.word_rows.shape[0]).to(device)
rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0)
def words(final): return final.to(device).float() @ rows.T
everything = mixed(model.tok, LENGTH, n + slope_texts + 1000, seed)
texts, slope_ids, check_texts = everything[:n], everything[n:n + slope_texts], everything[-1000:]          # no overlap
say("loaded", name, "with", len(model.blocks), "blocks")

blank = average_state(model, texts[:4000], SLOT, AFTER, blocks, BATCH)
data = removals(model, texts, SLOT, AFTER, blocks, blank, BATCH, store="cpu"); say("removed", n, "thoughts at", len(blocks), "depths")
check = removals(model, check_texts, SLOT, AFTER, blocks, blank, BATCH)
tables = {}
for t in TIMES:
    for b in blocks:
        thoughts, held_out = data[b]["state"].to(device).float() - blank[b], check[b]["state"] - blank[b]
        real = words(check[b][t])
        M, s = fit_best(thoughts, data[b][t].to(device), held_out, lambda guess: match(words(guess), real).mean().item())
        tables.setdefault("removal: " + t, {})[b] = M.half().cpu()
        say(f"{t}: after block {b+1}, strength {s}")
os.makedirs(out, exist_ok=True)
def save(): torch.save({"model": name, "texts": n, "blank": {b: v.cpu() for b, v in blank.items()}, "tables": tables}, f"{out}/lenses.pt"); say("saved")
save()
if slope_texts:
    del data; torch.cuda.empty_cache()
    S = slope_tables(model, slope_ids, SLOT, AFTER, blocks, slope_batch, times=slope_times); say("slopes done")
    for t in slope_times:
        tables["slope: " + t] = {b: S[t][b].half().cpu() for b in blocks}
    save()
