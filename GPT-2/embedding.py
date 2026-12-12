"""トークン埋め込みと学習可能な位置埋め込み。"""

import torch
import torch.nn as nn


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.d_model
        )

    def forward(self, x):
        batch_size, seq_length = x.size()

        token_embeddings = self.token_embedding(x)
        position_ids = torch.arange(seq_length, device=x.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, seq_length)
        position_embeddings = self.position_embedding(position_ids)

        embeddings = token_embeddings + position_embeddings

        return embeddings
