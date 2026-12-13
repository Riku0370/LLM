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
            nn.Dropout(config.dropout),
        )

        nn.init.normal_(self.attention.qkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ffn[0].weight, mean=0.0, std=0.02)

        # 1ブロックに2つある残差経路の出力を小さく初期化する。
        residual_std = 0.02 / (2 * config.n_layers) ** 0.5
        nn.init.normal_(self.attention.out_proj.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.ffn[2].weight, mean=0.0, std=residual_std)

        for layer in (self.attention.qkv, self.attention.out_proj, self.ffn[0], self.ffn[2]):
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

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
        if config.tie_weights:
            self.output_layer.weight = self.embedding.token_embedding.weight
        else:
            nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.ln_3(x)
        x = self.output_layer(x)
        return x
