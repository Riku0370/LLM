"""GPT-2 tokenizer による文章とトークン ID の相互変換。"""

import tiktoken
import torch

tokenizer = tiktoken.get_encoding("gpt2")


def encode_text(text):
    token_ids = tokenizer.encode(text)
    encode_ids = torch.tensor([token_ids], dtype=torch.long)
    return encode_ids


def decode_tokens(tokens):
    return tokenizer.decode(tokens)
