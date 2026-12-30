"""Public texts, cut into equal pieces of `length` tokens.

Lenses are fitted on five kinds of text and scored on fresh text of the same kinds,
and on three kinds that were never used for fitting."""
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

STORIES = ("roneneldan/TinyStories", "data/validation-00000-of-00001-869c898b519ad725.parquet", "text")
FIT = {  # kind: (dataset, file, column, which part of the file)
    "wikipedia": ("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", "text", (0, 1)),
    "stories": (*STORIES, (0, 0.5)),
    "news": ("abisee/cnn_dailymail", "3.0.0/validation-00000-of-00001.parquet", "article", (0, 1)),
    "code": ("iamtarun/python_code_instructions_18k_alpaca", "data/train-00000-of-00001-8b6e212f3e1ece96.parquet", "output", (0, 1)),
    "reviews": ("stanfordnlp/imdb", "plain_text/train-00000-of-00001.parquet", "text", (0, 1)),
}
TEST = {
    "wikipedia": ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", "text", (0, 1)),
    "stories": (*STORIES, (0.5, 1)),
    "news": ("abisee/cnn_dailymail", "3.0.0/test-00000-of-00001.parquet", "article", (0, 1)),
    "code": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", "prompt+canonical_solution", (0, 1)),
    "chats": ("knkarthick/samsum", "test.csv", "dialogue", (0, 1)),                                              # never fitted on
    "maths": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "question", (0, 1)),                           # never fitted on
    "government": ("ccdv/govreport-summarization", "document/test-00000-of-00001.parquet", "report", (0, 1)),     # never fitted on
}
NEW_KINDS = ("chats", "maths", "government")


def all_tokens(tok, source, max_chars=4_000_000):
    """Read one source, drop very short texts, and turn the rest into one long row of tokens."""
    dataset, file, column, (begin, end) = source
    path = hf_hub_download(dataset, file, repo_type="dataset")
    table = pd.read_csv(path) if file.endswith(".csv") else pd.read_parquet(path)
    texts = table[column.split("+")[0]].astype(str)
    if "+" in column:
        texts = texts + table[column.split("+")[1]].astype(str)
    texts = [t.strip() for t in texts[int(begin * len(texts)): int(end * len(texts))] if len(t) > 100]
    return torch.tensor(tok("\n".join(texts)[:max_chars], add_special_tokens=False).input_ids)


def pieces(tok, source, length, how_many, seed=0):
    ids = all_tokens(tok, source)
    ids = ids[: len(ids) // length * length].view(-1, length)
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
    return ids[order[:how_many]]


def mixed(tok, length, how_many, seed=0):
    """The same number of pieces from each of the five fitting kinds, shuffled together."""
    each = -(-how_many // len(FIT))
    ids = torch.cat([pieces(tok, source, length, each, seed) for source in FIT.values()])
    return ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed + 1))][:how_many]


def common_words(tok, size, at_least=5):
    """Vocabulary words that appear at least 5 times in the test texts taken together. All scores use only these."""
    counts = sum(torch.bincount(all_tokens(tok, source, 700_000), minlength=size) for source in TEST.values())
    return (counts >= at_least).nonzero()[:, 0]
