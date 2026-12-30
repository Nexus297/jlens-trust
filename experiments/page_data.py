"""Writes the numbers that the web page shows. Usage: python experiments/page_data.py OUT.json results/MODEL ..."""
import json, os, sys
import torch
KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]
TITLE = {"gpt2": "GPT-2 small", "qwen15": "Qwen2.5 1.5B", "qwen3_4": "Qwen3 4B", "llama8": "Llama 3.1 8B"}
models = []
for folder in sys.argv[2:]:
    S = torch.load(f"{folder}/per_thought.pt", weights_only=True); R = json.load(open(f"{folder}/evaluate.json")); blocks = [int(b) for b in R["blocks"]]
    def average(b, lens): return round(100 * sum(S[s, b, "later", lens][1].float().mean().item() for s in KINDS) / len(KINDS))
    def thirds(b, lens):
        stand = torch.cat([S[s, b, "later", lens][2].float() for s in KINDS]); right = torch.cat([S[s, b, "later", lens][1].float() for s in KINDS])
        return [round(100 * right[i].mean().item()) for i in stand.argsort().chunk(3)]
    models.append(dict(id=os.path.basename(folder.rstrip("/")), name=TITLE.get(os.path.basename(folder.rstrip("/")), folder), blocks=blocks,
                       lines={"Removal lens": [average(b, "removal: later") for b in blocks], "J-lens": [average(b, "J-lens") for b in blocks], "Logit lens": [average(b, "logit lens") for b in blocks]},
                       trust=[thirds(b, "J-lens") for b in blocks]))
json.dump(models, open(sys.argv[1], "w"), indent=1); print(json.dumps(models)[:600])
