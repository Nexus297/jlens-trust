"""Writes and runs walkthrough.ipynb, so that the notebook always matches the code."""
import nbformat as nbf
from nbclient import NotebookClient
cells = []
def text(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

text("""
# What does a thought really do? A walkthrough on GPT-2

This notebook goes through the whole project on one sentence, one small step at a time. It runs on a normal CPU in a few minutes.

**Words used here**
- **Block**: GPT-2 is a stack of 12 blocks. After each block, every word has a list of 768 numbers, its *state*.
- **Slot**: the one word whose state we look at.
- **Blank**: the average state in the slot over many texts. It stands for "nothing in particular".
- **Thought**: the state in the slot minus the blank. It is what makes this word, in this sentence, different from the average.
- **Lens**: a table of numbers that turns a thought into a score for every word.
""")
code("""
# On Colab, run these two lines first:
# !git clone https://github.com/Nexus297/jlens-trust
# %cd jlens-trust
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, ".")

import torch
from lenskit.model import Model
from lenskit.lens import published, read, fit_best
from lenskit.score import match, hits, unit

model = Model("openai-community/gpt2", device="cpu")
print(len(model.blocks), "blocks,", model.width, "numbers per state")
""")
text("## 1. One sentence, one slot\n\nWe look after block 8, at the word \"Paris\".")
code("""
sentence = "She had always wanted to live abroad, so last spring she finally moved to Paris and found a small flat near the river. Every morning she"
ids = torch.tensor([model.tok.encode(sentence)])

words_in_sentence = []
for number in ids[0]:
    words_in_sentence.append(model.tok.decode([number]))

slot = words_in_sentence.index(" Paris")
after = len(words_in_sentence) - slot - 1      # how many words come after the slot
block = 7                                      # Python counts from 0, so this is the 8th block
print("the slot is word", slot, "->", words_in_sentence[slot], "| words after it:", after)
""")
text("## 2. The thought\n\nWe take the state in the slot and subtract the blank. The blank was measured on 4,000 texts and saved with our lens.")
code("""
saved = torch.load("lenses/gpt2.pt", weights_only=True)
blank = saved["blank"][block].float()

final, states = model.clean(ids, slot, after, [block])     # run the sentence untouched
state = states[block]
thought = state - blank
print("size of the state:", tuple(state.shape), "| length of the thought:", round(thought.norm().item(), 1))
""")
text("## 3. Take the thought away\n\nWe run the same sentence again, but with the blank in the slot. Then we compare the scores of the later words. The words that lose the most are the ones the thought was pushing up.")
code("""
def top_words(scores, how_many=10):
    best = scores.topk(how_many).indices
    result = []
    for number in best:
        result.append(model.tok.decode([number]))
    return result

final_without = model.swapped(ids, slot, after, block, blank.expand(1, -1))
change = final["later"] - final_without["later"]           # what the thought did to the words after the next one
real = (change @ model.word_rows.T)[0]                     # one number for every word in the vocabulary
real = real - real.mean()
print("really pushed up by the thought:", top_words(real))
""")
text("""
## 4. What the J-lens says

The J-lens never removes anything. It is an average *slope*: what would a tiny nudge to this state do, on average over many texts?

One detail matters a lot. The J-lens aims at the state before GPT-2's last scaling step, so its guess has to go through that step. `read(..., before_norm=True)` does this. An early version of this project forgot that step, and the J-lens looked much worse than it is.
""")
code("""
J = published("J-lens", "gpt2-small", "gpt2")[block].float()
guess = read(model, J, state, blank, before_norm=True)
j_lens = (guess @ model.word_rows.T)[0]
print("J-lens names:", top_words(j_lens))
""")
text("## 5. What our lens says\n\nThe removal lens was fitted on 20,000 real removals: thought in, change out. It is one table per block, used in exactly the same way.")
code("""
M = saved["tables"]["removal: later"][block].float()
guess = read(model, M, state, blank, before_norm=False)     # the same as: thought @ M.T
removal_lens = (guess @ model.word_rows.T)[0]
print("removal lens names:", top_words(removal_lens))
""")
text("## 6. Who is right?\n\nA named word counts as right if it is among the 5% most pushed up in reality. Guessing would give 0.5 out of ten. Paris is an easy case, so both lenses should do well. One sentence proves nothing, which is why the real test uses thousands.")
code("""
vocabulary = len(real)
def count_right(lens_scores):
    right = 0
    for number in lens_scores.topk(10).indices:
        place = (real > real[number]).sum().item()          # how many words were pushed up more
        if place < 0.05 * vocabulary:
            right = right + 1
    return right

print("J-lens:", count_right(j_lens), "of 10 | removal lens:", count_right(removal_lens), "of 10")
""")
text("""
## 7. Should you trust this reading?

In GPT-2 there is a free sign: how far the ten named words stand out from all the others, in standard deviations. Readings that stand out are right far more often. Compare "Paris" with a word that carries little meaning of its own.

**Don't rely on this in other models.** The same sign failed in all three bigger models we tested. The check that always works is step 3: run the model once more without the thought.
""")
code("""
def stand_out(lens_scores):
    best_ten = lens_scores.topk(10).values.mean()
    return ((best_ten - lens_scores.mean()) / lens_scores.std()).item()

for word in [" Paris", " so", " river"]:
    place = words_in_sentence.index(word)
    _, s = model.clean(ids, place, 1, [block])
    scores = (read(model, J, s[block], blank, True) @ model.word_rows.T)[0]
    print(word, "| stand-out score", round(stand_out(scores), 2), "|", top_words(scores, 5))
""")
text("""
## 8. Fit a small removal lens yourself

This is the whole recipe. For 600 short texts: take the thought out, write down what changed, then let ridge regression find the table that best turns one into the other. With only 600 texts it will be weak. The real one used 20,000.
""")
code("""
from lenskit.text import mixed, pieces, TEST
from lenskit.effect import average_state, removals

SLOT, AFTER = 16, 15
texts = mixed(model.tok, 32, 700)
small_blank = average_state(model, texts, SLOT, AFTER, [block], 50)
examples = removals(model, texts, SLOT, AFTER, [block], small_blank, 50)[block]
thoughts = examples["state"] - small_blank[block]
changes = examples["later"]
print("examples:", tuple(thoughts.shape), "->", tuple(changes.shape))

def quality(guess):                                         # match on the 100 texts kept aside
    return match(guess @ model.word_rows.T, changes[600:] @ model.word_rows.T).mean().item()

small_table, strength = fit_best(thoughts[:600], changes[:600], thoughts[600:], quality)
print("best strength:", strength, "| match on texts kept aside:", round(quality(thoughts[600:] @ small_table.T), 2))
print("the full removal lens on the same texts:", round(quality(thoughts[600:] @ M.T), 2))
""")
text("""
## Check yourself

1. Why do we compare with a blank instead of setting the state to zero?
2. The J-lens and the removal lens are both one table per block. What is different about how they were made?
3. Why does the fit use one set of texts and the score another?
4. A reading names ten words and four are right. Is that good? What would you compare it with? (One idea: name ten words similar to the one on the page, without any lens.)
5. The J-lens is worse at saying what a thought does, but better at showing hidden steps. How can both be true?
""")
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
for c in nb.cells:                                          # drop download messages
    if c.cell_type == "code": c.outputs = [o for o in c.outputs if o.output_type != "stream" or o.name != "stderr"]
nbf.write(nb, "notebooks/walkthrough.ipynb")
for c in nb.cells:
    if c.cell_type == "code":
        for o in c.outputs: print(o.get("text", "") or o.get("traceback", ""))
