"""Writes the numbers that the web page shows. Usage: python experiments/page_data.py OUT.json results/MODEL ..."""
import json, os, sys
import torch
KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]
TITLE = {"gpt2": "GPT-2 small", "qwen15": "Qwen2.5 1.5B", "qwen3_4": "Qwen3 4B", "llama8": "Llama 3.1 8B"}
def percent(x): return round(100 * x)
models = []
for folder in sys.argv[2:]:
    key = os.path.basename(folder.rstrip("/"))
    S = torch.load(f"{folder}/per_thought.pt", weights_only=True)
    blocks = [int(b) for b in json.load(open(f"{folder}/evaluate.json"))["blocks"]]
    trust = json.load(open(f"{folder}/trust.json"))["blocks"]
    def average(b, lens): return percent(sum(S[s, b, "later", lens][1].float().mean().item() for s in KINDS) / len(KINDS))
    model = dict(id=key, name=TITLE.get(key, key), blocks=blocks)
    model["lines"] = {"Removal lens": [average(b, "removal: later") for b in blocks],
                      "J-lens": [average(b, "J-lens") for b in blocks],
                      "Logit lens": [average(b, "logit lens") for b in blocks]}
    model["agreement"] = [[percent(v) for v in trust[str(b)]["agreement"]["thirds"]] for b in blocks]
    model["standOut"] = [[percent(v) for v in trust[str(b)]["stand-out"]["thirds"]] for b in blocks]
    models.append(model)
json.dump(models, open(sys.argv[1], "w"), indent=1); print(json.dumps(models)[:700])
