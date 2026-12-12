"""保存済みの文章を、学習・検証に使うトークン系列へ変換する。"""

import torch
from datasets import load_dataset
from torch.utils.data import TensorDataset

import config as settings
from tokenizer import encode_text, tokenizer


def make_training_dataset(seq_length, data_path=None):
    data_path = data_path or settings.TRAIN_DATA
    stories = load_dataset("json", data_files=str(data_path), split="train")
    token_ids = []
    for story in stories:
        token_ids.extend(encode_text(story["text"])[0].tolist())
        token_ids.append(tokenizer.eot_token)

    tokens = torch.tensor(token_ids, dtype=torch.long)
    if len(tokens) < seq_length + 1:
        raise ValueError("Training data is too short for the requested sequence length")

    windows = tokens.unfold(0, seq_length + 1, seq_length)
    x = windows[:, :-1]
    y = windows[:, 1:]
    return TensorDataset(x, y)
