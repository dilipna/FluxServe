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
        logits = self._forward(ids, self.kv, cos, sin, mask, start, end)
        self.length = end
        return logits

    def _forward(self, ids, kv, cos, sin, mask, start, end, offsets=None, pages=None,
                 project_logits=True, direct=None):
        e = self.engine
        x = F.embedding(ids, e.embedding)
        for i, w in enumerate(e.blocks):
            h = norm(x, w["input_layernorm.weight"], e.eps)

            def project(name):
                key = "self_attn." + name + "_proj"
                y = F.linear(h, w[key + ".weight"], w[key + ".bias"])
                return y.view(ids.size(0), ids.size(1), -1, e.width).transpose(1, 2)

            q = rotate(project("q"), cos, sin)
            k, v = kv[i].unbind()
            keys = rotate(project("k"), cos, sin)
            values = project("v")
            if pages is not None:
                writes, reads = pages
                k.index_copy_(0, writes, keys.transpose(1, 2).flatten(0, 1))
                v.index_copy_(0, writes, values.transpose(1, 2).flatten(0, 1))
                if direct is not None:
                    kernel, mapping, positions = direct
                    attn = kernel(q, k, v, mapping, positions, end)
                elif reads is None:
                    k, v = keys, values
                else:
                    shape = (ids.size(0), end, e.kv_heads, e.width)
                    k = k.index_select(0, reads).view(shape).transpose(1, 2)
                    v = v.index_select(0, reads).view(shape).transpose(1, 2)
            elif offsets is None:
                k[:, :, start:end].copy_(keys)
                v[:, :, start:end].copy_(values)
            else:
                rows, positions = offsets
                k[rows, :, positions] = keys[:, :, 0]
                v[rows, :, positions] = values[:, :, 0]
            if direct is None:
                attn = F.scaled_dot_product_attention(
                    q, k[:, :, :end].repeat_interleave(e.groups, dim=1),
                    v[:, :, :end].repeat_interleave(e.groups, dim=1),
                    attn_mask=mask, is_causal=mask is None and offsets is None and start == 0 and end > 1)
            merged = attn.transpose(1, 2).reshape_as(x)
            x = x + F.linear(merged, w["self_attn.o_proj.weight"])
            h = norm(x, w["post_attention_layernorm.weight"], e.eps)
            gate = F.silu(F.linear(h, w["mlp.gate_proj.weight"]))
            x = x + F.linear(gate * F.linear(h, w["mlp.up_proj.weight"]),
                             w["mlp.down_proj.weight"])
        if not project_logits:
            return None
        logits = F.linear(norm(x[:, -1:], e.final, e.eps), e.embedding)
        return logits[:, 0]


class BatchPool(Session):
    """Dense active prefix. Move the last row into a hole on departure."""

    capture_limit = 128

    def __init__(self, engine, slots=4, capacity=2560):
        super().__init__(engine, slots, capacity)
        self.kv.zero_()  # Masked, unfilled lanes must never contain NaNs.
        self.rows = torch.arange(slots, device=self.kv.device)
        self.columns = torch.arange(capacity, device=self.kv.device)
        self.lengths = []
        self.graphs = {}

    @torch.inference_mode()
    def prepare_graphs(self):
        """Capture each active batch width before serving any requests."""
        if self.lengths or self.graphs:
            raise ValueError("capture requires a fresh pool")
        self.graph_width = min(self.capacity, self.capture_limit)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in range(1, self.batch + 1):
                buf = self.rows.new_zeros((2, n))
                for _ in range(3):
                    self._decode_tensor(buf, self.graph_width)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self._decode_tensor(buf, self.graph_width)
                self.graphs[n] = graph, buf, output
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def admit(self, tokens):
        row, n = len(self.lengths), len(tokens)
        if row >= self.batch or not 0 < n <= self.capacity:
            raise ValueError("no space for prompt")
        ids = torch.tensor([tokens], device=self.kv.device)
        e = self.engine
        logits = self._forward(ids, self.kv[:, :, row:row+1], e.cos[:n],
                               e.sin[:n], None, 0, n)
        token = logits.argmax(-1).item()
        self.lengths.append(n)
        return token

    @torch.inference_mode()
    def decode(self, tokens):
        n = len(tokens)
        if not n or n != len(self.lengths) or max(self.lengths) >= self.capacity:
            raise ValueError("invalid decode batch")
        end = max(self.lengths) + 1
        inputs = torch.tensor([tokens, self.lengths], device=self.kv.device)
        if self.graphs and end <= self.graph_width:
            graph, buf, result = self.graphs[n]
            buf.copy_(inputs)
            graph.replay()
            output = result.tolist()
        else:
            output = self._decode_tensor(inputs, end).tolist()
        self.lengths = [x + 1 for x in self.lengths]
        return output

    def _decode_tensor(self, inputs, end):
        ids, pos = inputs
        n = ids.size(0)
        e = self.engine
        cos = e.cos[pos][:, None, None, :]
        sin = e.sin[pos][:, None, None, :]
        mask = (self.columns[:end] <= pos[:, None])[:, None, None, :]
        logits = self._forward(ids[:, None], self.kv[:, :, :n], cos, sin,
                               mask, 0, end, (self.rows[:n], pos))
        return logits.argmax(-1)

    @torch.inference_mode()
    def release(self, row):
        last = len(self.lengths) - 1
        if not 0 <= row <= last:
            raise IndexError(row)
        if row != last:
            n = self.lengths[last]
            self.kv[:, :, row, :, :n].copy_(self.kv[:, :, last, :, :n])
            self.lengths[row] = n
        self.lengths.pop()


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
