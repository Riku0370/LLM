"""学習済みモデルの読み込みと次のトークンの生成。"""

import argparse
from pathlib import Path

import torch

import config as settings
from checkpoint import load_model
from tokenizer import decode_tokens, encode_text
from transformer import transformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint or settings.MODEL_PATH

    torch.manual_seed(settings.MODEL_SEED)
    if args.checkpoint is not None or checkpoint_path.exists():
        model = load_model(checkpoint_path)
        print(f"学習済みモデル: {checkpoint_path}")
    else:
        config = settings.GPTConfig()
        model = transformer(config)
        print("モデル: ランダム初期化")
    model.eval()

    input_text = input("書き出し=>")
    input_ids = encode_text(input_text)
    print("エンコード結果:", input_ids)
    with torch.inference_mode():
        logits = model(input_ids)
        next_logits = logits[:, -1, :]
        probabilities = torch.softmax(next_logits, dim=-1)
        next_ids = torch.multinomial(probabilities, num_samples=1)

    print("Transformer 出力の形:", next_ids.shape)
    print("デコード結果:", decode_tokens(next_ids[0].tolist()))


if __name__ == "__main__":
    main()
