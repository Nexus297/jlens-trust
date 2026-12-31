"""Makes the score files of steps 11 to 16 small enough to share: for every text, how many of a lens's ten words were right (0 to 10).
Usage: python experiments/shrink.py BIG_FILE SMALL_FILE"""
import sys
import torch

big = torch.load(sys.argv[1], weights_only=True)
rows = big["keep"] if "keep" in big else big
small = {"model": big.get("model", "") if "keep" in big else "", "right": {}, "size": {}}
for key, row in rows.items():
    if not isinstance(row, dict):                                  # step 16 keeps one row per lens already
        small["right"][key] = (row * 10 if row.dim() == 1 else row[1] * 10).round().to(torch.int8); continue
    if key[2].startswith(("look-alikes only", "others only")) or " and slot, " in key[2]: continue      # effects of the neighbours, not of the slot
    for lens, v in row.items():
        if lens == "size": small["size"][key] = v.half()
        elif "places" not in lens: small["right"][(*key, lens)] = (v[1] * 10).round().to(torch.int8)
if "info" in big: small["info"] = {k: v.half() if v.is_floating_point() else v.to(torch.int8) for k, v in big["info"].items()}
torch.save(small, sys.argv[2]); print(sys.argv[2], len(small["right"]), "rows")
