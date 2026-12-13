"""学習済みモデルを Validation データで再評価する（重みは更新しない）。"""

import argparse
import csv
import time
from pathlib import Path

from torch.utils.data import DataLoader

import config as settings
from checkpoint import load_model
from data_loader import make_training_dataset
from evaluation import evaluate_metrics, save_position_records, save_step_record
from train import select_device


def find_saved_epoch(metadata):
    if "epoch" in metadata:
        return metadata["epoch"]
    # 旧 checkpoint に epoch がない場合は、元の Validation CSV から探す。
    filename = metadata.get("val_metrics_file")
    if filename:
        path = settings.METRICS_DIR / Path(filename).name
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    if row.get("step") == str(metadata.get("steps")):
                        return row.get("epoch", "")
    return ""  # 不明な epoch を現在の学習設定から推測しない。


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=settings.MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--seq-length", type=int)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default=settings.DEVICE)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if settings.POSITION_BIN_SIZE < 1:
        raise ValueError("POSITION_BIN_SIZE must be positive")

    device = select_device(args.device)
    model, metadata = load_model(args.checkpoint, return_metadata=True)
    seq_length = args.seq_length if args.seq_length is not None else metadata.get("seq_length")
    if seq_length is None:
        raise ValueError("Checkpoint has no sequence length; specify --seq-length")
    if not 1 <= seq_length <= metadata["config"]["context_length"]:
        raise ValueError("Sequence length must be within the model context length")

    dataset = make_training_dataset(seq_length, settings.VAL_DATA)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = model.to(device).eval()
    print(
        f"device: {device}, sequence length: {seq_length}, validation sequences: {len(dataset)}",
        flush=True,
    )
    loss, accuracy, top5_accuracy, positions = evaluate_metrics(
        model, loader, device, settings.POSITION_BIN_SIZE
    )

    # 元の評価結果を上書きせず、再評価専用のファイルに保存する。
    settings.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.checkpoint.stem}_recheck_{time.time_ns()}"
    val_file = settings.METRICS_DIR / f"{run_name}_val.csv"
    position_file = settings.METRICS_DIR / f"{run_name}_val_positions.csv"
    val_file.touch(exist_ok=False)
    position_file.touch(exist_ok=False)
    step = metadata["steps"]
    epoch = find_saved_epoch(metadata)
    save_step_record(val_file, step, epoch, loss, accuracy, top5_accuracy)
    save_position_records(position_file, step, epoch, positions)

    print(f"Val loss: {loss:.4f}, accuracy: {accuracy:.4f}, top5 accuracy: {top5_accuracy:.4f}")
    print(f"Val metrics: {val_file}")
    print(f"Val position metrics: {position_file}")


if __name__ == "__main__":
    main()
