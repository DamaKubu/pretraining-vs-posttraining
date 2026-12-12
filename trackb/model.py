import torch
import torch.nn as nn
import torch.nn.functional as F

from trackb.game import MAX_LEN
from trackb.vocab import VOCAB_SIZE

D_MODEL = 256
N_LAYERS = 6
N_HEADS = 8
SIZES = {"5m": (256, 6, 8), "25m": (512, 8, 8), "85m": (768, 12, 12)}


class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.out = nn.Linear(4 * d_model, d_model)

    def forward(self, h):
        b, t, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).split(d, dim=2)
        q = q.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)
        k = k.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)
        v = v.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(a.transpose(1, 2).reshape(b, t, d))
        h = h + self.out(F.gelu(self.fc(self.ln2(h))))
        return h

    def forward_cached(self, h, pos, k_cache, v_cache):
        b, t, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).split(d, dim=2)
        q = q.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)
        k = k.view(b, t, self.n_heads, d // self.n_heads)
        v = v.view(b, t, self.n_heads, d // self.n_heads)
        rows = torch.arange(b, device=h.device)[:, None]
        k_cache[rows, :, pos] = k.to(k_cache.dtype)
        v_cache[rows, :, pos] = v.to(v_cache.dtype)
        width = int(pos.max().item()) + 1
        keys = torch.arange(width, device=h.device)
        mask = (keys[None, None, :] <= pos[:, :, None])[:, None]
        a = F.scaled_dot_product_attention(q, k_cache[:, :, :width].to(q.dtype), v_cache[:, :, :width].to(q.dtype), attn_mask=mask)
        h = h + self.proj(a.transpose(1, 2).reshape(b, t, d))
        h = h + self.out(F.gelu(self.fc(self.ln2(h))))
        return h


class GPT(nn.Module):
    def __init__(self, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, vocab_size=VOCAB_SIZE, max_len=MAX_LEN):
        super().__init__()
        self.config = {"d_model": d_model, "n_layers": n_layers, "n_heads": n_heads, "vocab_size": vocab_size, "max_len": max_len}
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(Block(d_model, n_heads))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.ablate = None
        self.steer = None

    def forward(self, ids, return_hidden=False):
        positions = torch.arange(ids.shape[1], device=ids.device)
        h = self.tok(ids) + self.pos(positions)
        hidden = []
        for layer, block in enumerate(self.blocks):
            h = block(h)
            if self.ablate is not None:
                u = self.ablate[layer].to(h.dtype)
                h = h - (h @ u) @ u.T
            if self.steer is not None and layer in self.steer:
                h = h + self.steer[layer].to(h.dtype)
            if return_hidden:
                hidden.append(h)
        logits = self.head(self.ln(h))
        if return_hidden:
            return logits, hidden
        return logits

    def new_cache(self, n, device, dtype):
        d = self.config["d_model"]
        heads = self.config["n_heads"]
        cache = []
        for _ in self.blocks:
            k = torch.zeros(n, heads, self.max_len, d // heads, device=device, dtype=dtype)
            v = torch.zeros(n, heads, self.max_len, d // heads, device=device, dtype=dtype)
            cache.append((k, v))
        return cache

    def forward_cached(self, ids, start, cache):
        offsets = torch.arange(ids.shape[1], device=ids.device)
        pos = torch.clamp(start[:, None] + offsets[None, :], max=self.max_len - 1)
        h = self.tok(ids) + self.pos(pos)
        for layer, block in enumerate(self.blocks):
            h = block.forward_cached(h, pos, cache[layer][0], cache[layer][1])
            if self.ablate is not None:
                u = self.ablate[layer].to(h.dtype)
                h = h - (h @ u) @ u.T
            if self.steer is not None and layer in self.steer:
                h = h + self.steer[layer].to(h.dtype)
        return self.head(self.ln(h))


def model_of_size(size, vocab_size=VOCAB_SIZE, max_len=MAX_LEN):
    d_model, n_layers, n_heads = SIZES[size]
    return GPT(d_model, n_layers, n_heads, vocab_size, max_len)


def n_params(model):
    total = 0
    for p in model.parameters():
        total += p.numel()
    return total


def save_model(model, path, arm, extra):
    torch.save({"config": model.config, "arm": arm, "extra": extra, "state": model.state_dict()}, path)


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    model = GPT(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, checkpoint["arm"]
