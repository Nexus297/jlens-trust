# When can you trust the J-lens?

A lens turns a language model's inner state at one word into a list of words. This project checks the J-lens's lists against what really happens when the state is taken away, fits a new lens to real removals, and looks for a sign that tells which readings to believe.

**Work in progress.** GPT-2 is done. Qwen2.5 1.5B, Llama 3.1 8B and Qwen3 4B are running now, and [the predictions for them](PREDICTIONS.md) were written first. The full write-up comes with those results.

- **Start with** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb): the whole idea on one sentence, in small steps
- `lenskit/`: the building blocks, one job per file
- `experiments/`: the steps in order, `1_fit.py` to `6_cutoffs.py`

![GPT-2: how many of the ten named words were right](figures/right_words.png)

The code was written and run with the help of Claude, an AI assistant.
