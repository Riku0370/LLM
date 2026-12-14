"""学習したモデルの重みと設定を保存・読み込みする。"""

import os
import tempfile
from pathlib import Path

import torch

from config import GPTConfig
from transformer import transformer


def save_model(
    model, config, path, steps, loss, seq_length=None, metrics_file=None,
    val_metrics_file=None, val_position_metrics_file=None, epoch=None,
    *, val_loss=None, val_accuracy=None, val_top5_accuracy=None,
    replace_existing=False,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    if config.tie_weights:
        # 共有重みは保存時も同じテンソルを参照する。
        state_dict["output_layer.weight"] = state_dict["embedding.token_embedding.weight"]
    checkpoint = {
        "config": vars(config),
        "model_state_dict": state_dict,
        "steps": steps,
        "loss": loss,
    }
    if seq_length is not None:
        checkpoint["seq_length"] = seq_length
    if metrics_file is not None:
        checkpoint["metrics_file"] = metrics_file.name
    if val_metrics_file is not None:
        checkpoint["val_metrics_file"] = val_metrics_file.name
    if val_position_metrics_file is not None:
        checkpoint["val_position_metrics_file"] = val_position_metrics_file.name
    if epoch is not None:
        checkpoint["epoch"] = epoch
    if val_loss is not None:
        checkpoint["val_loss"] = val_loss
    if val_accuracy is not None:
        checkpoint["val_accuracy"] = val_accuracy
    if val_top5_accuracy is not None:
        checkpoint["val_top5_accuracy"] = val_top5_accuracy
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / path.name
        torch.save(checkpoint, temporary_path)
        temporary_path.chmod(0o600)
        if replace_existing:
            # 書き込み完了後に置換し、途中で停止しても前の最良モデルを残す。
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)


def load_model(path, *, return_metadata=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config_values = dict(checkpoint["config"])
    # 旧モデルは入力と出力の重みを別々に学習していた。
    config_values.setdefault("tie_weights", False)
    config = GPTConfig(**config_values)
    model = transformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    if return_metadata:
        metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
        return model, metadata
    return model
