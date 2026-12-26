"""Kaveri: a small text encoder with a script switch.

Text containing Indic-script characters uses the main weights only. Any other text
(English, or Indian languages typed in English letters) also uses a low-rank add-on
in every layer. The switch reads the token ids, so callers do nothing special.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

from .configuration_kaveri import KaveriConfig


class SwitchLinear(nn.Module):
    def __init__(self, size_in, size_out, rank):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size_out, size_in))
        self.bias = nn.Parameter(torch.zeros(size_out))
        self.addon_down = nn.Parameter(torch.zeros(rank, size_in))
        self.addon_up = nn.Parameter(torch.zeros(size_out, rank))
        self.addon_bias = nn.Parameter(torch.zeros(size_out))

    def forward(self, x, on):
        extra = F.linear(F.linear(x, self.addon_down), self.addon_up, self.addon_bias)
        return F.linear(x, self.weight, self.bias) + on * extra


class SwitchEmbedding(nn.Module):
    def __init__(self, count, size, rank):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(count, size))
        self.addon_up = nn.Parameter(torch.zeros(count, rank))
        self.addon_down = nn.Parameter(torch.zeros(rank, size))

    def forward(self, ids, on):
        return F.embedding(ids, self.weight) + on * (F.embedding(ids, self.addon_up) @ self.addon_down)


class SwitchNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))
        self.addon_weight = nn.Parameter(torch.zeros(size))
        self.addon_bias = nn.Parameter(torch.zeros(size))

    def forward(self, x, on):
        x = F.layer_norm(x, self.weight.shape, eps=self.eps)
        return x * (self.weight + on * self.addon_weight) + self.bias + on * self.addon_bias


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, r = c.hidden_size, c.addon_rank
        self.heads = c.num_attention_heads
        self.query, self.key, self.value, self.attention_out = (SwitchLinear(d, d, r) for _ in range(4))
        self.attention_norm = SwitchNorm(d, c.layer_norm_eps)
        self.expand = SwitchLinear(d, c.intermediate_size, r)
        self.shrink = SwitchLinear(c.intermediate_size, d, r)
        self.output_norm = SwitchNorm(d, c.layer_norm_eps)

    def forward(self, x, mask, on):
        b, n, d = x.shape
        q, k, v = (f(x, on).view(b, n, self.heads, d // self.heads).transpose(1, 2) for f in (self.query, self.key, self.value))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, d)
        x = self.attention_norm(x + self.attention_out(a, on), on)
        return self.output_norm(x + self.shrink(F.gelu(self.expand(x, on)), on), on)


class KaveriModel(PreTrainedModel):
    config_class = KaveriConfig
    base_model_prefix = "kaveri"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        d, r = config.hidden_size, config.addon_rank
        self.words = SwitchEmbedding(config.vocab_size, d, r)
        self.positions = SwitchEmbedding(config.max_position_embeddings, d, r)
        self.segment = nn.Parameter(torch.zeros(d))
        self.addon_segment = nn.Parameter(torch.zeros(d))
        self.norm = SwitchNorm(d, config.layer_norm_eps)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.num_hidden_layers))
        self.register_buffer("indic_tokens", torch.zeros(config.vocab_size, dtype=torch.bool))
        self.post_init()

    def _init_weights(self, module):
        pass  # every weight comes from the checkpoint

    def get_input_embeddings(self):
        return self.words

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        indic = self.indic_tokens[input_ids].any(dim=1)
        on = (~indic).to(self.words.weight.dtype)[:, None, None]
        place = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        x = self.words(input_ids, on) + self.segment + on * self.addon_segment + self.positions(place, on)
        x = self.norm(x, on)
        mask = attention_mask[:, None, None, :].bool()
        for layer in self.layers:
            x = layer(x, mask, on)
        return BaseModelOutput(last_hidden_state=x)
