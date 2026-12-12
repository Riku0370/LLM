"""Transformer ブロックと GPT-2 のモデル全体の forward。"""

import torch.nn as nn

from attention import CausalSelfAttention
from embedding import GPT


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.attention = CausalSelfAttention(config)

        self.ln_2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)

        hidden_dim = 4 * config.d_model
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, config.d_model),
        )

    def forward(self, x):
        normalized = self.ln_1(x)
        attention_output = self.attention(normalized)
        x = x + attention_output
        ffn_output = self.ffn(self.ln_2(x))
        return x + ffn_output


class transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = GPT(config)
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        self.ln_3 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.output_layer = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.ln_3(x)
        x = self.output_layer(x)
        return x
