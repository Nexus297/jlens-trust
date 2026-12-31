"""Sparse autoencoders (SAEs) split a state into features that mostly stand for one concept each.
Two public sets are used, both trained on the state after a block:
  GPT-2 small    jbloom/GPT2-Small-SAEs-Reformatted (24,576 features)
  Llama 3.1 8B   OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x, "Llama Scope" (32,768 features)"""
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


class SAE:
    def __init__(self, model_name, block, device):
        if model_name.endswith("gpt2"):
            w = load_file(hf_hub_download("jbloom/GPT2-Small-SAEs-Reformatted", f"blocks.{block + 1}.hook_resid_pre/sae_weights.safetensors"))
            self.read, self.bias, self.write = w["W_enc"], w["b_enc"], w["W_dec"]          # numbers x features, features, features x numbers
            self.middle, self.scale, self.gate, self.centre = w["b_dec"], 1.0, 0.0, True
        elif "Llama-3.1-8B" in model_name:
            repo, place = "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x", f"Llama3_1-8B-Base-L{block}R-8x"
            w = load_file(hf_hub_download(repo, f"{place}/checkpoints/final.safetensors")); setting = json.load(open(hf_hub_download(repo, f"{place}/hyperparams.json")))
            self.read, self.bias, self.write = w["encoder.weight"].T, w["encoder.bias"], w["decoder.weight"].T
            self.middle, self.scale = torch.zeros(1), self.read.shape[0] ** 0.5 / setting["dataset_average_activation_norm"]["in"]
            self.gate, self.centre, self.out = setting["jump_relu_threshold"], False, w["decoder.bias"]
        else:
            raise ValueError("no SAE known for " + model_name)
        for k in ("read", "bias", "write", "middle"): setattr(self, k, getattr(self, k).to(device))
        self.length = self.write.float().norm(dim=-1)

    def strengths(self, h):
        """How strongly each feature is active in each state (0 = not active)."""
        if self.centre: h = h - h.mean(-1, keepdim=True)                                   # these SAEs expect states whose numbers average to zero
        a = (h - self.middle) * self.scale @ self.read.float() + self.bias.float()
        return torch.where(a * self.length > self.gate, a, 0).clamp(min=0)

    def direction(self, feature):
        """What one unit of the feature adds to the state."""
        return self.write[feature].float() / self.scale

    def explained(self, h):
        """Share of the states' variation that all features together explain. 1 = all of it."""
        back = self.strengths(h) @ self.write.float() / self.scale; want = h - h.mean(-1, keepdim=True) if self.centre else h
        rest = want - back; return 1 - (rest - rest.mean(0)).pow(2).sum().item() / (want - want.mean(0)).pow(2).sum().item()
