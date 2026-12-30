"""Draws the three charts in the write-up from the saved scores.
Usage: python experiments/figures.py results/gpt2 [results/OTHER ...]"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"removal: later": "#f47230", "J-lens": "#257de0", "logit lens": "#00b894"}
NAME = {"removal: later": "Removal lens (ours)", "J-lens": "J-lens", "logit lens": "Logit lens"}
KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]
TITLE = {"gpt2": "GPT-2 small", "qwen15": "Qwen2.5 1.5B", "qwen3_4": "Qwen3 4B", "llama8": "Llama 3.1 8B"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)


folders = sys.argv[1:]; data = {os.path.basename(f.rstrip("/")): (torch.load(f"{f}/per_thought.pt", weights_only=True), json.load(open(f"{f}/evaluate.json"))) for f in folders}
os.makedirs("figures", exist_ok=True)
def share(S, b, lens): return 100 * sum(S[s, b, "later", lens][1].float().mean() for s in KINDS).item() / len(KINDS)

# 1. how many of the ten named words were right
fig, axes = plt.subplots(1, len(data), figsize=(3.6 * len(data) + 0.8, 3.7), sharey=True, squeeze=False)
for ax, (m, (S, R)) in zip(axes[0], data.items()):
    blocks = [int(b) for b in R["blocks"]]
    for lens in ("logit lens", "J-lens", "removal: later"):
        y = [share(S, b, lens) for b in blocks]
        ax.plot(range(len(blocks)), y, color=COLOR[lens], lw=2, marker="o", ms=8, mec="white", mew=2, label=NAME[lens])
        if lens != "logit lens": ax.annotate(f"{y[-1]:.0f}%", (len(blocks) - 1, y[-1]), xytext=(8, -3), textcoords="offset points", fontsize=9)
    ax.axhline(5, color=SOFT, lw=1.5, ls=(0, (6, 4))); ax.set_xticks(range(len(blocks)), blocks); ax.set_xlim(-0.3, len(blocks) - 0.45); ax.set_ylim(0, 100); ax.set_title(TITLE.get(m, m), loc="left", fontsize=11, fontweight="bold"); ax.set_xlabel("read after block"); clean(ax)
axes[0][0].set_ylabel("right words out of ten named (%)"); axes[0][0].annotate("chance 5%", (-0.25, 7), fontsize=8.5, color=SOFT)
axes[0][0].legend(frameon=False, loc="upper left", fontsize=9, bbox_to_anchor=(0, 0.99)); fig.tight_layout(); fig.savefig("figures/right_words.png", dpi=180); plt.close(fig)

# 2. the free trust score: do the ten words stand out from the rest?
fig, axes = plt.subplots(1, len(data), figsize=(3.6 * len(data) + 0.8, 3.7), sharey=True, squeeze=False); shades = ["#c5dcf7", "#7db0ec", "#1c5fae"]
for ax, (m, (S, R)) in zip(axes[0], data.items()):
    blocks = [int(b) for b in R["blocks"]]
    for i, b in enumerate(blocks):
        stand = torch.cat([S[s, b, "later", "J-lens"][2].float() for s in KINDS]); right = torch.cat([S[s, b, "later", "J-lens"][1].float() for s in KINDS])
        for k, idx in enumerate(stand.argsort().chunk(3)):
            v = 100 * right[idx].mean().item(); ax.bar(i + (k - 1) * 0.27, v, width=0.25, color=shades[k], label=["stand out least", "middle third", "stand out most"][k] if i == 0 else None)
            if k == 2: ax.annotate(f"{v:.0f}%", (i + 0.27, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(blocks)), blocks); ax.set_ylim(0, 100); ax.set_title(TITLE.get(m, m), loc="left", fontsize=11, fontweight="bold"); ax.set_xlabel("read after block"); clean(ax)
axes[0][0].set_ylabel("J-lens: right words out of ten (%)"); axes[0][0].legend(frameon=False, loc="upper left", fontsize=9); fig.tight_layout(); fig.savefig("figures/trust.png", dpi=180); plt.close(fig)

# 3. how steady a thought's effect is from sentence to sentence
why = json.load(open(f"{folders[0]}/why.json"))["blocks"]; blocks = list(why)
fig, ax = plt.subplots(figsize=(5.4, 3.7))
for way, color, name in (("emptied 100%", "#f47230", "alone in an emptied spot"), ("on top 5%", "#257de0", "a nudge on top of another thought\n(how the J-lens is averaged)")):
    y = [why[b][way]["later"] for b in blocks]; ax.plot(range(len(blocks)), y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    ax.annotate(f"{y[-1]:.2f}", (len(blocks) - 1, y[-1]), xytext=(8, -3), textcoords="offset points", fontsize=9)
ax.set_xticks(range(len(blocks)), blocks); ax.set_xlim(-0.2, len(blocks) - 0.5); ax.set_ylim(0, 1); ax.set_xlabel("GPT-2, after block"); ax.set_ylabel("agreement between two sentences (1 = same)"); ax.legend(frameon=False, loc="upper left", fontsize=9); clean(ax)
fig.tight_layout(); fig.savefig("figures/steadiness.png", dpi=180); plt.close(fig); print("drew figures for", ", ".join(data))
