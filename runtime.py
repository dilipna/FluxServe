"""Single-device FP16 Qwen2.5 runtime for aligned, unpadded batches."""
import json

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from baseline import FILES, digest


def norm(x, weight, eps):
    values = x.float()
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return (values * scale).to(x.dtype) * weight


def rotate(x, cosine, sine):
    a, b = x.chunk(2, dim=-1)
    return x * cosine + torch.cat((-b, a), dim=-1) * sine


class Session:
    """One fixed-size KV arena per batch, shared positions across rows."""

    def __init__(self, engine, batch, capacity):
        if batch < 1 or not 1 <= capacity <= engine.limit:
            raise ValueError("invalid batch or context capacity")
        self.engine = engine
        self.length = 0
        self.batch = batch
        self.capacity = capacity
        self.kv = engine.embedding.new_empty(
            (engine.layers, 2, batch, engine.kv_heads, capacity, engine.width))

    def reset(self):
        # Written prefixes alone are visible on subsequent calls.
        self.length = 0

    @torch.inference_mode()
    def step(self, ids):
        """Append a prompt, chunk or decode token and return next-token logits."""
        e = self.engine
        if ids.ndim != 2 or ids.size(0) != self.batch or ids.size(1) == 0:
            raise ValueError("expected one nonempty token sequence per batch row")
        start = self.length
        end = start + ids.size(1)
        if end > self.capacity:
            raise ValueError("KV capacity exceeded")
        cos, sin = e.cos[start:end], e.sin[start:end]
        mask = None
        if start and ids.size(1) > 1:
            positions = torch.arange(end, device=ids.device)
            mask = positions[None, :] <= positions[start:, None]
        x = F.embedding(ids, e.embedding)
        for i, w in enumerate(e.blocks):
            h = norm(x, w["input_layernorm.weight"], e.eps)

            def project(name):
                key = "self_attn." + name + "_proj"
                y = F.linear(h, w[key + ".weight"], w[key + ".bias"])
                return y.view(self.batch, ids.size(1), -1, e.width).transpose(1, 2)

            q = rotate(project("q"), cos, sin)
            k, v = self.kv[i].unbind()
            k[:, :, start:end].copy_(rotate(project("k"), cos, sin))
            v[:, :, start:end].copy_(project("v"))
            attn = F.scaled_dot_product_attention(
                q, k[:, :, :end].repeat_interleave(e.groups, dim=1),
                v[:, :, :end].repeat_interleave(e.groups, dim=1),
                attn_mask=mask, is_causal=start == 0 and end > 1)
            merged = attn.transpose(1, 2).reshape_as(x)
            x = x + F.linear(merged, w["self_attn.o_proj.weight"])
            h = norm(x, w["post_attention_layernorm.weight"], e.eps)
            gate = F.silu(F.linear(h, w["mlp.gate_proj.weight"]))
            x = x + F.linear(gate * F.linear(h, w["mlp.up_proj.weight"]),
                             w["mlp.down_proj.weight"])
        logits = F.linear(norm(x[:, -1:], e.final, e.eps), e.embedding)
        self.length = end
        return logits[:, 0]


class Engine:
    def __init__(self, path):
        for name, checksum in FILES.items():
            if digest(path / name) != checksum:
                raise ValueError(f"unexpected file: {name}")
        c = json.loads((path / "config.json").read_text())
        self.layers = c["num_hidden_layers"]
        self.limit = c["max_position_embeddings"]
        self.width = c["hidden_size"] // c["num_attention_heads"]
        self.kv_heads = c["num_key_value_heads"]
        self.groups = c["num_attention_heads"] // self.kv_heads
        self.eps = c["rms_norm_eps"]
        weights = {key: value.to(device="cuda", dtype=torch.float16)
                   for key, value in load_file(path / "model.safetensors").items()}
        self.embedding = weights["model.embed_tokens.weight"]
        self.final = weights["model.norm.weight"]
        self.blocks = []
        for i in range(self.layers):
            prefix = f"model.layers.{i}."
            self.blocks.append({k[len(prefix):]: v for k, v in weights.items()
                                if k.startswith(prefix)})
        inv = 1 / (c["rope_theta"] ** (torch.arange(0, self.width, 2).float() / self.width))
        phase = torch.outer(torch.arange(self.limit, device="cuda").float(), inv.cuda())
        phase = torch.cat((phase, phase), dim=-1)
        self.cos, self.sin = phase.cos().half(), phase.sin().half()
