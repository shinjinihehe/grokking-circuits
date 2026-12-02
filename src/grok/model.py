"""The 1-layer transformer from Nanda et al. 2023, written out by hand.

No LayerNorm and no biases, as in the paper, so every computation is a plain matrix product,
a softmax or a ReLU, which keeps the circuit analysis exact. Every intermediate activation
has a name, and `forward` can record them (`cache`) or rewrite them (`hooks`) for ablations
and activation patching:

  logits = model(x)
  logits, cache = model(x, cache=True)                 # cache["mlp.post"]: (batch, pos, d_mlp)
  logits = model(x, hooks={"mlp.post": fn})           # fn(activation) -> replacement

Hook names: embed, pos_embed, resid_pre, attn.q, attn.k, attn.v, attn.pattern, attn.z,
attn_out, resid_mid, mlp.pre, mlp.post, mlp_out, resid_post.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    d_vocab: int          # p numbers + "="
    p: int                # outputs: numbers only
    n_ctx: int = 3
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512
    act_fn: str = "relu"


class OneLayerTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg

        def init(*shape, fan_in):
            return nn.Parameter(torch.randn(*shape) / fan_in ** 0.5)

        self.W_E = init(c.d_vocab, c.d_model, fan_in=c.d_model)
        self.W_pos = init(c.n_ctx, c.d_model, fan_in=c.d_model)
        self.W_Q = init(c.n_heads, c.d_model, c.d_head, fan_in=c.d_model)
        self.W_K = init(c.n_heads, c.d_model, c.d_head, fan_in=c.d_model)
        self.W_V = init(c.n_heads, c.d_model, c.d_head, fan_in=c.d_model)
        self.W_O = init(c.n_heads, c.d_head, c.d_model, fan_in=c.n_heads * c.d_head)
        self.W_in = init(c.d_model, c.d_mlp, fan_in=c.d_model)
        self.W_out = init(c.d_mlp, c.d_model, fan_in=c.d_mlp)
        self.W_U = init(c.d_model, c.p, fan_in=c.d_model)
        self.register_buffer("mask", torch.tril(torch.ones(c.n_ctx, c.n_ctx, dtype=torch.bool)), persistent=False)
        if c.act_fn != "relu":
            raise ValueError("only relu is implemented (the paper's choice)")

    def forward(self, x: torch.Tensor, cache: bool = False,
                hooks: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None):
        store: dict[str, torch.Tensor] = {}
        hooks = hooks or {}

        def h(name: str, act: torch.Tensor) -> torch.Tensor:
            if name in hooks:
                act = hooks[name](act)
            if cache:
                store[name] = act.detach()
            return act

        T = x.shape[1]
        embed = h("embed", self.W_E[x])                                  # (b, T, d)
        pos = h("pos_embed", self.W_pos[:T].expand_as(embed))
        resid = h("resid_pre", embed + pos)

        q = h("attn.q", torch.einsum("btd,hde->bhte", resid, self.W_Q))
        k = h("attn.k", torch.einsum("btd,hde->bhte", resid, self.W_K))
        v = h("attn.v", torch.einsum("btd,hde->bhte", resid, self.W_V))
        scores = torch.einsum("bhqe,bhke->bhqk", q, k) / self.cfg.d_head ** 0.5
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        pattern = h("attn.pattern", scores.softmax(-1))
        z = h("attn.z", torch.einsum("bhqk,bhke->bhqe", pattern, v))
        attn_out = h("attn_out", torch.einsum("bhte,hed->btd", z, self.W_O))
        resid = h("resid_mid", resid + attn_out)

        pre = h("mlp.pre", resid @ self.W_in)
        post = h("mlp.post", torch.relu(pre))
        mlp_out = h("mlp_out", post @ self.W_out)
        resid = h("resid_post", resid + mlp_out)

        logits = resid @ self.W_U
        return (logits, store) if cache else logits


def build_model(d_vocab: int, p: int, d_model: int = 128, n_heads: int = 4, d_head: int = 32,
                d_mlp: int = 512, act_fn: str = "relu", model_seed: int = 0, device: str = "cpu") -> OneLayerTransformer:
    torch.manual_seed(model_seed)
    model = OneLayerTransformer(ModelConfig(d_vocab, p, 3, d_model, n_heads, d_head, d_mlp, act_fn))
    return model.to(device)
