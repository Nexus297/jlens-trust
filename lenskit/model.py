"""Loads a model and does the one experiment everything rests on:
swap the model's state at one word (the "slot") and see what happens to its next words.

Two effects are kept apart everywhere:
  "now"   = the model's guess for the very next word, made in the slot itself
  "later" = its guesses at the words after that (the average over the next `after` words)"""
import glob
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def first(output):
    """Some models return (state, extras) from a block, others just the state."""
    return output[0] if isinstance(output, tuple) else output


def number_type(options):
    """32-bit numbers by default; "half" = 16-bit (bfloat16, for A100s and L4s); "fp16" = the other 16-bit kind, which older GPUs like the T4 are fast at."""
    return torch.bfloat16 if "half" in options else torch.float16 if "fp16" in options else torch.float32


class WordTable(torch.nn.Module):
    """The table that turns words into states, kept in ordinary memory. It is big, and each run needs only a few of its rows."""
    def __init__(self, table, device):
        super().__init__()
        self.table, self.device = [table], device                  # in a list, so it stays behind when the model moves

    def forward(self, ids):
        return self.table[0][ids.cpu()].to(self.device)


def load_tight(name, device, dtype):
    """For a model that only just fits: read the files piece by piece, straight onto the GPU, and leave the two word tables in ordinary memory.
    Works for models built like Llama, Qwen included."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    import os
    folder = name if os.path.isdir(name) else snapshot_download(name, allow_patterns=["*.safetensors", "*.json"])
    config = AutoConfig.from_pretrained(folder)
    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(config, dtype=dtype)
    for file in sorted(glob.glob(f"{folder}/*.safetensors")):
        with safe_open(file, "pt") as f:
            for key in f.keys():
                owner, part = key.rsplit(".", 1)
                place = "cpu" if "embed_tokens" in key or "lm_head" in key else device
                setattr(lm.get_submodule(owner), part, torch.nn.Parameter(f.get_tensor(key).to(dtype).to(place), requires_grad=False))
    if lm.lm_head.weight.is_meta:                                  # some models use one table for both jobs
        lm.lm_head.weight = lm.model.embed_tokens.weight
    lm.model.rotary_emb = type(lm.model.rotary_emb)(config).to(device)
    lm.model.embed_tokens = WordTable(lm.model.embed_tokens.weight.detach(), device)
    missing = [n for n, v in lm.named_parameters() if v.is_meta]
    assert not missing, missing
    return lm


class Model:
    def __init__(self, name, device="cuda", dtype=torch.float32, tight=False):
        self.name, self.device = name, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = load_tight(name, device, dtype).eval() if tight else AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.lm.requires_grad_(False)
        core = self.lm.transformer if hasattr(self.lm, "transformer") else self.lm.model
        self.core = getattr(core, "language_model", core)          # some models wrap the text part
        self.blocks = self.core.h if hasattr(self.core, "h") else self.core.layers
        self.norm = self.core.ln_f if hasattr(self.core, "ln_f") else self.core.norm      # the last scaling step
        self.word_rows = self.lm.lm_head.weight.detach()           # one row per vocabulary word
        self.width = self.word_rows.shape[1]

    def rows_of(self, words):
        """The rows of the output table for these words, on the GPU and with full numbers."""
        return self.word_rows[words.to(self.word_rows.device)].float().to(self.device)

    def split(self, final, slot, after):
        return {"now": final[:, slot].float() + 0, "later": final[:, slot + 1: slot + 1 + after].float().mean(1)}

    @torch.no_grad()
    def clean(self, ids, slot, after, blocks):
        """Run the text untouched. Returns the final states (now, later) and the state in the slot after each block."""
        kept, hooks = {}, []
        for b in blocks:
            def keep(module, inputs, output, b=b):
                kept[b] = first(output)[:, slot].float().clone()      # a copy, so the full output can be freed
            hooks.append(self.blocks[b].register_forward_hook(keep))
        final = self.core(ids.to(self.device)).last_hidden_state
        for h in hooks:
            h.remove()
        return self.split(final, slot, after), kept

    @torch.no_grad()
    def swapped(self, ids, slot, after, block, state):
        """Same run, but the state in the slot after `block` is replaced by `state` first."""
        def swap(module, inputs, output):
            h = first(output).clone()
            h[:, slot] = state.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        hook = self.blocks[block].register_forward_hook(swap)
        final = self.core(ids.to(self.device)).last_hidden_state
        hook.remove()
        return self.split(final, slot, after)
