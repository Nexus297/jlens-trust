"""Writes the numbers that the web page shows. Usage: python experiments/page_data.py OUT.json results/MODEL ..."""
import json, os, sys
import torch

KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]
TITLE = {"gpt2": "GPT-2 small", "qwen15": "Qwen2.5 1.5B", "qwen3_4": "Qwen3 4B", "llama8": "Llama 3.1 8B"}


def percent(x):
    return round(100 * x)


models = []
for folder in sys.argv[2:]:
    key = os.path.basename(folder.rstrip("/"))
    scores = torch.load(f"{folder}/per_thought.pt", weights_only=True)
    blocks = [int(b) for b in json.load(open(f"{folder}/evaluate.json"))["blocks"]]

    def average(block, time, lens):
        return percent(sum(scores[k, block, time, lens][1].float().mean().item() for k in KINDS) / len(KINDS))

    model = {"id": key, "name": TITLE.get(key, key), "blocks": blocks}
    model["later"] = {"Removal lens": [average(b, "later", "removal: later") for b in blocks],
                      "J-lens": [average(b, "later", "J-lens") for b in blocks]}
    plain = json.load(open(f"{folder}/ordinary_words.json"))["blocks"]
    model["later"]["No lens"] = [percent(plain[str(b)]["all words"]["the word itself"]) for b in blocks]
    model["nextWord"] = [average(b, "now", "J-lens") for b in blocks]
    trust = json.load(open(f"{folder}/trust.json"))["blocks"]
    model["agreement"] = [[percent(v) for v in trust[str(b)]["agreement"]["thirds"]] for b in blocks]
    changes = json.load(open(f"{folder}/other_changes.json"))["blocks"]
    model["changes"] = {way: {"J-lens": [percent(changes[str(b)][way]["J-lens"]) for b in blocks],
                              "Removal lens": [percent(changes[str(b)][way]["removal: later"]) for b in blocks]}
                        for way in ("removed", "swapped", "doubled", "trimmed")}
    models.append(model)

json.dump(models, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], "for", ", ".join(m["name"] for m in models))
