"""Draws the charts in the write-up from the saved results.
Usage: python experiments/figures.py results/gpt2 [results/OTHER ...]"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
OURS, JLENS, LOGIT = "#f47230", "#257de0", "#00b894"
KINDS = ["home", "stories", "news", "code", "chats", "maths", "government"]
TITLE = {"gpt2": "GPT-2 small", "qwen15": "Qwen2.5 1.5B", "qwen3_4": "Qwen3 4B", "llama8": "Llama 3.1 8B"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})
folders = [f.rstrip("/") for f in sys.argv[1:]]
os.makedirs("figures", exist_ok=True)


def load(folder, name):
    return json.load(open(f"{folder}/{name}.json"))["blocks"]


def panels(height=3.7):
    """One small chart per model, side by side."""
    fig, axes = plt.subplots(1, len(folders), figsize=(3.1 * len(folders) + 0.6, height), sharey=True, squeeze=False)
    return fig, axes[0]


def finish(ax, folder, blocks):
    ax.set_xticks(range(len(blocks)), blocks)
    ax.set_ylim(0, 100)
    ax.set_title(TITLE.get(os.path.basename(folder), folder), loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("read after block")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def line(ax, values, color, name, end=True):
    ax.plot(range(len(values)), values, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    if end:
        ax.annotate(f"{values[-1]:.0f}%", (len(values) - 1, values[-1]), xytext=(8, -3), textcoords="offset points", fontsize=9)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# 1. How many of the ten named words were right?
fig, axes = panels()
for ax, folder in zip(axes, folders):
    scores = torch.load(f"{folder}/per_thought.pt", weights_only=True)
    blocks = [int(b) for b in load(folder, "evaluate")]
    for lens, color, name in (("logit lens", LOGIT, "Logit lens"), ("J-lens", JLENS, "J-lens"), ("removal: later", OURS, "Removal lens (ours)")):
        share = [100 * sum(scores[k, b, "later", lens][1].float().mean().item() for k in KINDS) / len(KINDS) for b in blocks]
        line(ax, share, color, name, end=lens != "logit lens")
    plain = load(folder, "ordinary_words")
    ax.plot(range(len(blocks)), [100 * plain[str(b)]["all words"]["the word itself"] for b in blocks], color=SOFT, lw=2, ls=(0, (2, 2)), label="No lens: the word itself")
    ax.axhline(5, color=SOFT, lw=1, ls=(0, (6, 4)))
    ax.set_xlim(-0.3, len(blocks) - 0.35)
    finish(ax, folder, blocks)
axes[0].annotate("chance 5%", (-0.25, 7), fontsize=8.5, color=SOFT)
axes[0].set_ylabel("right words out of ten named (%)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncols=4, fontsize=9.5, bbox_to_anchor=(0.5, -0.045))
save(fig, "right_words")

# 2. Does it hold for other ways of changing the state? One strip per way.
WAYS = {"removed": "Thought taken out", "swapped": "Swapped with another text's thought", "doubled": "Made twice as strong", "trimmed": "Made a fifth weaker"}
fig = plt.figure(figsize=(3.1 * len(folders) + 0.6, 10.5), layout="constrained")
strips = fig.subfigures(len(WAYS), 1, hspace=0.04)
for strip, (way, title) in zip(strips, WAYS.items()):
    strip.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    axes = strip.subplots(1, len(folders), sharey=True, squeeze=False)[0]
    for ax, folder in zip(axes, folders):
        changes = load(folder, "other_changes")
        for lens, color, name in (("J-lens", JLENS, "J-lens"), ("removal: later", OURS, "Removal lens (ours)")):
            line(ax, [100 * changes[b][way][lens] for b in changes], color, name, end=False)
        ax.set_xlim(-0.3, len(changes) - 0.7)
        finish(ax, folder, list(changes))
        ax.title.set_text("")
        ax.set_title(TITLE.get(os.path.basename(folder), folder), loc="left", fontsize=10, color=SOFT)
    axes[0].set_ylabel("right words (%)")
    if way == "removed":
        axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.savefig("figures/other_changes.png", dpi=150)
plt.close(fig)

# 3. Does agreement between the two lenses tell which J-lens readings to believe?
fig, axes = panels()
shades = ["#c5dcf7", "#7db0ec", "#1c5fae"]
names = ["agree least", "middle third", "agree most"]
for ax, folder in zip(axes, folders):
    trust = load(folder, "trust")
    for i, b in enumerate(trust):
        for k, value in enumerate(trust[b]["agreement"]["thirds"]):
            ax.bar(i + (k - 1) * 0.27, 100 * value, width=0.25, color=shades[k], label=names[k] if i == 0 else None)
        ax.annotate(f"{100 * value:.0f}%", (i + 0.27, 100 * value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    finish(ax, folder, list(trust))
axes[0].set_ylabel("J-lens: right words out of ten (%)")
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "agreement")

# 4. How steady is a thought's effect from sentence to sentence? (GPT-2)
why = load(folders[0], "why")
blocks = list(why)
fig, ax = plt.subplots(figsize=(5.4, 3.7))
for way, color, name in (("emptied 100%", OURS, "the whole thought, put in an emptied spot"), ("on top 5%", JLENS, "a small nudge, on top of another thought")):
    values = [why[b][way]["later"] for b in blocks]
    ax.plot(range(len(blocks)), values, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    ax.annotate(f"{values[-1]:.2f}", (len(blocks) - 1, values[-1]), xytext=(8, -3), textcoords="offset points", fontsize=9)
finish(ax, folders[0], blocks)
ax.set_xlim(-0.2, len(blocks) - 0.5)
ax.set_ylim(0, 1)
ax.set_ylabel("match between two sentences")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "steadiness")
# 5. How far ahead of the J-lens is the removal lens, once the words that could cover for the removed one are gone?
fig, axes = plt.subplots(1, len(folders), figsize=(3.1 * len(folders) + 0.6, 3.9), sharey=True, squeeze=False)
for ax, folder in zip(axes[0], folders):
    if not os.path.exists(f"{folder}/backup_words.pt"): ax.set_visible(False); continue
    right = torch.load(f"{folder}/backup_words.pt", weights_only=True)["right"]
    kinds, blocks = sorted({k[0] for k in right}), sorted({k[1] for k in right})
    def lead(right, key, lens):
        return [10 * sum((right[(s, b, key, lens)].float() - right[(s, b, key, "J-lens")].float()).mean().item() for s in kinds) / len(kinds) for b in blocks]
    line(ax, lead(right, "alone", "removal lens"), "#f9bd9d", "Removal lens, only the word removed", end=False)
    line(ax, lead(right, "look-alikes gone, 4", "removal lens"), OURS, "Removal lens, similar words removed first", end=False)
    if os.path.exists(f"{folder}/fair_scores.pt"):
        line(ax, lead(torch.load(f"{folder}/fair_scores.pt", weights_only=True)["right"], "fair", "fair lens"), LOGIT, "Fair lens, similar words removed first", end=False)
    finish(ax, folder, blocks)
    ax.set_ylim(-20, 30); ax.axhline(0, color=INK, lw=1); ax.set_xlim(-0.3, len(blocks) - 0.7)
axes[0][0].set_ylabel("points ahead of the J-lens")
fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, loc="lower center", ncols=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.045))
save(fig, "backup_words")
print("drew figures for", ", ".join(TITLE.get(os.path.basename(f), f) for f in folders))
