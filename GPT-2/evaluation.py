"""Loss・PPL・Accuracy の計算、検証、CSV 記録。"""

import csv
import math
import time

import torch


def calculate_loss(logits, targets, criterion):
    return criterion(logits.flatten(0, 1), targets.flatten())


def _correct_predictions(logits, targets):
    return logits.detach().argmax(dim=-1) == targets


def calculate_accuracy(logits, targets):
    return _correct_predictions(logits, targets).float().mean().item()


def calculate_perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


@torch.inference_mode()
def evaluate_metrics(model, loader, criterion, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    try:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = calculate_loss(logits, y, criterion)
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
            correct += _correct_predictions(logits, y).sum().item()
    finally:
        model.train(was_training)

    mean_loss = total_loss / total_tokens
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite validation loss")
    return mean_loss, correct / total_tokens


def create_metrics_files(directory, checkpoint_path):
    directory.mkdir(parents=True, exist_ok=True)
    metrics_name = checkpoint_path.stem
    if any((directory / f"{metrics_name}_{split}.csv").exists() for split in ("train", "val")):
        metrics_name = f"{metrics_name}_{time.time_ns()}"
    train_file = directory / f"{metrics_name}_train.csv"
    val_file = directory / f"{metrics_name}_val.csv"
    train_file.touch(exist_ok=False)
    val_file.touch(exist_ok=False)
    return train_file, val_file


def save_step_record(path, step, epoch, loss, accuracy):
    ppl = calculate_perplexity(loss)
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["step", "epoch", "loss", "ppl", "accuracy"])
        writer.writerow([step, epoch, loss, ppl, accuracy])
