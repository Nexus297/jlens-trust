"""Loads a model and does the one experiment everything rests on:
swap the model's state at one word (the "slot") and see what happens to its next words.

Two effects are kept apart everywhere:
  "now"   = the model's guess for the very next word, made in the slot itself
  "later" = its guesses at the words after that (the average over the next `after` words)"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def first(output):
    """Some models return (state, extras) from a block, others just the state."""
    return output[0] if isinstance(output, tuple) else output


class Model:
    def __init__(self, name, device="cuda", dtype=torch.float32):
        self.name, self.device = name, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.lm.requires_grad_(False)
        core = self.lm.transformer if hasattr(self.lm, "transformer") else self.lm.model
        self.core = getattr(core, "language_model", core)          # some models wrap the text part
        self.blocks = self.core.h if hasattr(self.core, "h") else self.core.layers
        self.norm = self.core.ln_f if hasattr(self.core, "ln_f") else self.core.norm      # the last scaling step
        self.word_rows = self.lm.lm_head.weight.detach()           # one row per vocabulary word
        self.width = self.word_rows.shape[1]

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
