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


def _top5_correct_predictions(logits, targets):
    top5 = logits.detach().topk(min(5, logits.size(-1)), dim=-1).indices
    return (top5 == targets.unsqueeze(-1)).any(dim=-1)


def calculate_perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


@torch.inference_mode()
def evaluate_metrics(model, loader, device, position_bin_size=16):
    if position_bin_size < 1:
        raise ValueError("POSITION_BIN_SIZE must be positive")

    # 各トークンの Loss を取得し、全系列で位置ごとに合計する。
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    was_training = model.training
    model.eval()
    position_loss_sum = None
    position_correct = None
    position_top5_correct = None
    total_sequences = 0
    try:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            token_losses = calculate_loss(logits, y, criterion).reshape_as(y)
            loss_sum = token_losses.sum(dim=0).cpu().double()
            correct_count = _correct_predictions(logits, y).sum(dim=0).cpu()
            top5_count = _top5_correct_predictions(logits, y).sum(dim=0).cpu()

            if position_loss_sum is None:
                position_loss_sum = loss_sum
                position_correct = correct_count
                position_top5_correct = top5_count
            else:
                position_loss_sum += loss_sum
                position_correct += correct_count
                position_top5_correct += top5_count
            # 最後のバッチが小さくても、実際に評価した系列数で集計する。
            total_sequences += y.size(0)
    finally:
        model.train(was_training)

    if total_sequences == 0:
        raise ValueError("Validation data is empty")

    seq_length = len(position_loss_sum)
    total_tokens = total_sequences * seq_length
    mean_loss = position_loss_sum.sum().item() / total_tokens
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite validation loss")
    accuracy = position_correct.sum().item() / total_tokens
    top5_accuracy = position_top5_correct.sum().item() / total_tokens

    position_metrics = []
    for start in range(0, seq_length, position_bin_size):
        end = min(start + position_bin_size, seq_length)
        token_count = total_sequences * (end - start)
        loss = position_loss_sum[start:end].sum().item() / token_count
        position_metrics.append({
            "position_start": start + 1,
            "position_end": end,
            "token_count": token_count,
            "loss": loss,
            "ppl": calculate_perplexity(loss),
            "accuracy": position_correct[start:end].sum().item() / token_count,
            "top5_accuracy": position_top5_correct[start:end].sum().item() / token_count,
        })

    return mean_loss, accuracy, top5_accuracy, position_metrics


def create_metrics_files(directory, checkpoint_path):
    directory.mkdir(parents=True, exist_ok=True)
    metrics_name = checkpoint_path.stem
    suffixes = ("train", "val", "val_positions")
    if any((directory / f"{metrics_name}_{suffix}.csv").exists() for suffix in suffixes):
        metrics_name = f"{metrics_name}_{time.time_ns()}"
    files = tuple(directory / f"{metrics_name}_{suffix}.csv" for suffix in suffixes)
    for path in files:
        path.touch(exist_ok=False)
    return files


def save_step_record(path, step, epoch, loss, accuracy, top5_accuracy=None,
                     grad_norm=None, update_ratio=None, update_ratios=None):
    ppl = calculate_perplexity(loss)
    header = ["step", "epoch", "loss", "ppl", "accuracy"]
    row = [step, epoch, loss, ppl, accuracy]
    if top5_accuracy is not None:
        header.append("top5_accuracy")
        row.append(top5_accuracy)
    if grad_norm is not None:
        header.append("grad_norm")
        row.append(grad_norm)
    if update_ratios is not None:
        update_ratio = update_ratios.get("update_ratio")
    if update_ratio is not None:
        header.append("update_ratio")
        row.append(update_ratio)
    if update_ratios is not None:
        for name, value in update_ratios.items():
            if name != "update_ratio":
                header.append(name)
                row.append(format(value, ".8g"))
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(header)
        writer.writerow(row)


def save_position_records(path, step, epoch, position_metrics):
    fields = [
        "step", "epoch", "position_start", "position_end", "token_count",
        "loss", "ppl", "accuracy", "top5_accuracy",
    ]
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if file.tell() == 0:
            writer.writeheader()
        for metrics in position_metrics:
            writer.writerow({"step": step, "epoch": epoch, **metrics})
