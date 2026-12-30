"""Scores every lens on text it has never seen, and looks for signs that tell which readings to trust.
Usage: python experiments/2_evaluate.py MODEL FOLDER STEM KINDS LENSFILE OUT [small] [half]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lenskit.effect import TIMES, average_state, placed, removals
from lenskit.lens import published, read
from lenskit.model import Model
from lenskit.score import hits, match, rank_match, steadiness, unit
from lenskit.text import TEST, common_words, pieces
name, folder, stem, kinds, lensfile, out = sys.argv[1:7]; small = "small" in sys.argv; kinds = kinds.split(",")
device = "cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cuda.matmul.allow_tf32 = True; start = time.time(); say = lambda *a: print(f"[{time.time()-start:5.0f}s]", *a, flush=True)
SLOT, AFTER, LENGTH, BATCH, NUDGE = 16, 15, 32, 100, 0.05
half = "half" in sys.argv
model = Model(name, device, torch.bfloat16 if half else torch.float32); vocab = common_words(model.tok, model.word_rows.shape[0]).to(device); rows = model.word_rows[vocab].float(); rows = rows - rows.mean(0); words = lambda f: f.float().to(device) @ rows.T
saved = torch.load(lensfile, weights_only=True); blocks = sorted(saved["blank"]); blank = {b: v.float().to(device) for b, v in saved["blank"].items()}
L = {"logit lens": ({b: torch.eye(model.width, device=device) for b in blocks}, True)}                       # name: (tables, is it fitted before the last norm?)
for k in kinds: P = published(k, folder, stem); L[k] = ({b: P[b].float().to(device) for b in blocks}, True)
for k, T in saved["tables"].items(): L[k] = ({b: T[b].float().to(device) for b in blocks}, "before norm" in k)
def guess(k, b, state, zero): return read(model, L[k][0][b], state, zero, L[k][1])                           # what lens k says
say("loaded", name, "| lenses:", ", ".join(L))


n = 40 if small else 400; test = pieces(model.tok, TEST["wikipedia"], LENGTH, n + 24, seed=1); home_ids, others = test[:n], test[n:]
sets = {"home": (home_ids, SLOT, AFTER)}                                                                     # "home" = Wikipedia test text
if not small:
    sets["next 90 words"] = (pieces(model.tok, TEST["wikipedia"], 128, 300, seed=3), 32, 90)
    for s in TEST:
        if s != "wikipedia": sets[s] = (pieces(model.tok, TEST[s], LENGTH, 300, seed=2), SLOT, AFTER)
result = {"model": name, "blocks": {b + 1: {} for b in blocks}}; keep = {}
for s, (ids, slot, after) in sets.items():
    zero = blank                                                                                             # one blank for every kind of text
    batch = BATCH * LENGTH // ids.shape[1]                                                                   # longer texts go in smaller groups, so they fit in memory
    T = removals(model, ids, slot, after, blocks, zero, batch, NUDGE if s == "home" and not half else 0); say("ran", s)
    for b in blocks:
        res = result["blocks"][b + 1].setdefault(s, {}); reads = {k: words(guess(k, b, T[b]["state"], zero[b])) for k in L}
        usual = words(model.norm((T[b]["state"] @ L[kinds[0]][0][b].T).to(next(model.norm.parameters()).dtype)))                       # the J-lens as people normally read it, blank not subtracted
        size = {k: words((T[b]["state"] - zero[b]) @ L[k][0][b].T * (model.norm.weight.float() if L[k][1] else 1)).std(-1) for k in L}      # loudness, before the last norm evens it out
        for t in TIMES:
            real = words(T[b][t]); R = {**reads, "J-lens, usual reading": usual}
            if s == "home":
                if not half: R["nudge in this sentence"] = words(T[b]["nudge " + t])
                R["the word itself"] = words(model.word_rows[ids[:, slot].to(device)].float())
            for k, q in R.items():
                m, h = match(q, real), hits(q, real); keep[(s, b + 1, t, k)] = torch.stack([m, h, unit(q).topk(10).values.mean(-1)]).half().cpu()
                res.setdefault(k, {})[t] = dict(match=m.mean().item(), hits=h.mean().item(), found=((unit(q) @ unit(real).T).argmax(0) == torch.arange(len(q), device=device)).float().mean().item())
            if s == "home": keep[("signals", b + 1, t)] = {k: {"loudness": size[k].cpu(), "peakedness": unit(q).topk(10).values.mean(-1).cpu(), **({} if half else {"agrees with nudge": match(q, R["nudge in this sentence"]).cpu()})} for k, q in reads.items()}
    if s == "home": H = T
# the same thoughts placed in 24 other sentences: how steady is what they do, and how much of it can an averaged reading catch?
m = 40 if small else 240; k = len(others)
for b in blocks:
    E = placed(model, H[b]["state"][:m], others, SLOT, AFTER, b, blank[b])
    for t in TIMES:
        e = E[t]; w = [words(v) for v in e.split(20)]; steady = torch.cat([steadiness(v) for v in w]); usual = words(e.mean(1)); real = words(H[b][t][:m]); res = result["blocks"][b + 1]
        res["home"].setdefault("usual effect (24 other sentences)", {})[t] = dict(match=match(usual, real).mean().item(), hits=hits(usual, real).mean().item()); keep[("home", b + 1, t, "usual effect (24 other sentences)")] = torch.stack([match(usual, real), hits(usual, real)]).half().cpu()
        away = {q: torch.cat([match(words(guess(q, b, H[b]["state"][i * 20:i * 20 + len(v)], blank[b]))[:, None].expand(-1, k, -1), v).mean(1) for i, v in enumerate(w)]).mean().item() for q in L}
        res.setdefault("other sentences", {})[t] = dict(steadiness=steady.mean().item(), best_possible=steady.clamp(0).sqrt().mean().item(), match=away); keep[("steadiness", b + 1, t)] = steady.cpu()
say("placed thoughts in other sentences")
for b in blocks:
    r = result["blocks"][b + 1]; print(f"\n== {name}, after block {b+1} of {len(model.blocks)}")
    for t in TIMES:
        o = r["other sentences"][t]; print(f" {t.upper()}   steadiness {o['steadiness']:.2f}, best possible averaged reading in other sentences {o['best_possible']:.2f}")
        for q in sorted(r["home"], key=lambda q: -r["home"][q][t]["match"]): print(f"   {q:36s} " + "  ".join(f"{s}: {r[s][q][t]['match']:.2f} {r[s][q][t]['hits']:.0%}" for s in sets if q in r[s]) + (f"  other sentences: {o['match'][q]:.2f}" if q in o["match"] else ""))
        trust = r.setdefault("trust", {}).setdefault(t, {})
        for q in L:
            h = keep[("home", b + 1, t, q)][1].float(); sig = {**keep[("signals", b + 1, t)][q], "steadiness": keep[("steadiness", b + 1, t)]}
            trust[q] = {g: dict(rank=rank_match(v, h[:len(v)]), thirds=[h[:len(v)][i].mean().item() for i in v.argsort().chunk(3)]) for g, v in sig.items()}
            if t == "later" and (q in kinds or "later" in q): print(f"   trust in {q}: " + " | ".join(f"{g} {v['rank']:+.2f} ({v['thirds'][0]:.0%} {v['thirds'][1]:.0%} {v['thirds'][2]:.0%})" for g, v in trust[q].items()))
os.makedirs(out, exist_ok=True); json.dump(result, open(f"{out}/evaluate.json", "w"), indent=1); torch.save(keep, f"{out}/per_thought.pt"); say("done")
