"""マスク付きマルチヘッド Self-Attention。"""

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_heads = config.n_heads
        if self.n_heads <= 0 or config.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by a positive n_heads")
        self.head_dim = config.d_model // self.n_heads

        self.qkv = nn.Linear(
            config.d_model,
            3 * config.d_model,
            bias=config.qkv_bias,
        )
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        batch_size, seq_length, d_model = x.shape
        head_shape = (batch_size, seq_length, self.n_heads, self.head_dim)

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(head_shape).transpose(1, 2)
        k = k.reshape(head_shape).transpose(1, 2)
        v = v.reshape(head_shape).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        future_mask = torch.ones(
            (seq_length, seq_length), dtype=torch.bool, device=scores.device
        ).triu(diagonal=1)

        scores = scores.masked_fill(future_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        heads = weights @ v

        # Group the heads by token before merging them into d_model features.
        combined_heads = heads.transpose(1, 2).reshape(batch_size, seq_length, d_model)
        return self.resid_dropout(self.out_proj(combined_heads))