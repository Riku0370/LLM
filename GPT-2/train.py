"""Optimizer の作成とモデルの学習ループ。"""

import argparse
import math
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import config as settings
from checkpoint import save_model
from data_loader import make_training_dataset
from evaluation import (
    calculate_accuracy,
    calculate_loss,
    create_metrics_files,
    evaluate_metrics,
    save_position_records,
    save_step_record,
)
from transformer import transformer


def select_device(name):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(device for device, enabled in available.items() if enabled)
    if name not in available or not available[name]:
        raise RuntimeError(f"Requested device is not available: {name}")
    return torch.device(name)


def make_optimizer(model, learning_rate):
    parameter_groups = [
        {"params": model.embedding.parameters(), "lr": settings.EMBEDDING_LR},
        {"params": model.blocks.parameters(), "lr": settings.BLOCKS_LR},
        {"params": model.ln_3.parameters(), "lr": settings.FINAL_LN_LR},
    ]
    # 共有した重みは embedding 側だけで登録する。
    if model.output_layer.weight is not model.embedding.token_embedding.weight:
        parameter_groups.append(
            {"params": model.output_layer.parameters(), "lr": settings.OUTPUT_LR}
        )
    for group in parameter_groups:
        if group["lr"] is None:
            group["lr"] = learning_rate
        if not math.isfinite(group["lr"]) or group["lr"] < 0:
            raise ValueError("Learning rates must be finite and non-negative")
    return torch.optim.AdamW(parameter_groups, lr=learning_rate, foreach=False)


def train(config, args):
    if not 1 <= args.seq_length <= config.context_length:
        raise ValueError("Sequence length must be within the model context length")
    if args.batch_size < 1 or args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("Batch size, epochs and max steps must be positive")
    if settings.VAL_INTERVAL < 1:
        raise ValueError("VAL_INTERVAL must be positive")
    if settings.POSITION_BIN_SIZE < 1:
        raise ValueError("POSITION_BIN_SIZE must be positive")
    if args.checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {args.checkpoint}")
    best_checkpoint = args.checkpoint.with_name(
        f"{args.checkpoint.stem}_best{args.checkpoint.suffix}"
    )
    if best_checkpoint.exists():
        raise FileExistsError(f"Best checkpoint already exists: {best_checkpoint}")

    torch.manual_seed(settings.MODEL_SEED)
    device = select_device(args.device)
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"GPU: {gpu.name}, VRAM: {gpu.total_memory / 1024**3:.1f} GiB", flush=True)
    training_data = make_training_dataset(args.seq_length)
    loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True)
    val_data = make_training_dataset(args.seq_length, settings.VAL_DATA)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    model = transformer(config).to(device).train()
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, args.learning_rate)
    train_metrics_file, val_metrics_file, val_position_file = create_metrics_files(
        settings.METRICS_DIR, args.checkpoint
    )

    print(f"device: {device}, training sequences: {len(training_data)}, validation sequences: {len(val_data)}", flush=True)
    print(f"Train metrics: {train_metrics_file}", flush=True)
    print(f"Val metrics: {val_metrics_file}", flush=True)
    print(f"Val position metrics: {val_position_file}", flush=True)
    print(f"Best checkpoint: {best_checkpoint}", flush=True)
    total_steps = len(loader) * args.epochs
    max_steps = min(args.max_steps or total_steps, total_steps)
    steps = 0
    best_val_loss = math.inf
    best_step = None
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        for x, y in islice(loader, max_steps - steps):
            x, y = x.to(device), y.to(device)

            steps += 1
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = calculate_loss(logits, y, criterion)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite loss at step {steps}")
            train_accuracy = calculate_accuracy(logits, y)
            loss.backward()
            grad_norm = torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters()
                if p.grad is not None]
            )

            weight = model.blocks[0].attention.out_proj.weight
            weight_before = weight.detach().clone()

            optimizer.step()
            weight_after = weight.detach()
            update_ratio = (
                (weight_after - weight_before).norm()
                / weight_before.norm().clamp_min(1e-12)
            )
            save_step_record(train_metrics_file, steps, epoch, loss_value, train_accuracy, grad_norm=grad_norm.item(), update_ratio=update_ratio.item())
            if steps == 1 or steps % settings.LOG_INTERVAL == 0:
                print(f"epoch {epoch}, step {steps}, loss: {loss_value:.4f}", flush=True)
            if steps == 1 or steps % settings.VAL_INTERVAL == 0 or steps == max_steps:
                val_loss, val_accuracy, val_top5_accuracy, position_metrics = evaluate_metrics(
                    model, val_loader, device, settings.POSITION_BIN_SIZE
                )
                save_step_record(val_metrics_file, steps, epoch, val_loss, val_accuracy, val_top5_accuracy)
                save_position_records(val_position_file, steps, epoch, position_metrics)
                print(f"step {steps}, val loss: {val_loss:.4f}, top5 accuracy: {val_top5_accuracy:.4f}", flush=True)

                # Validation Loss が改善した場合だけ、その時点のモデルを保存する。
                if val_loss < best_val_loss:
                    save_model(
                        model, config, best_checkpoint, steps, loss_value, args.seq_length,
                        train_metrics_file, val_metrics_file, val_position_file, epoch=epoch,
                        val_loss=val_loss, val_accuracy=val_accuracy,
                        val_top5_accuracy=val_top5_accuracy,
                        replace_existing=best_step is not None,
                    )
                    best_val_loss = val_loss
                    best_step = steps
                    best_epoch = epoch
                    print(
                        f"Saved best checkpoint: epoch {epoch}, step {steps}, val loss: {val_loss:.4f}",
                        flush=True,
                    )
        if steps == max_steps:
            break

    save_model(
        model, config, args.checkpoint, steps, loss_value, args.seq_length,
        train_metrics_file, val_metrics_file, val_position_file, epoch=epoch,
        val_loss=val_loss, val_accuracy=val_accuracy,
        val_top5_accuracy=val_top5_accuracy,
    )
    print(f"Saved {args.checkpoint} after {steps} steps, loss: {loss_value:.4f}", flush=True)
    print(
        f"Best validation: epoch {best_epoch}, step {best_step}, loss: {best_val_loss:.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-length", type=int, default=settings.SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=settings.EPOCHS)
    parser.add_argument("--max-steps", type=int, default=settings.MAX_STEPS)
    parser.add_argument("--learning-rate", type=float, default=settings.LEARNING_RATE)
    parser.add_argument("--checkpoint", type=Path, default=settings.MODEL_PATH)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default=settings.DEVICE)
    train(settings.GPTConfig(), parser.parse_args())


if __name__ == "__main__":
    main()
