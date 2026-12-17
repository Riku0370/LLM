"""optimizer.step() の前後で、モデル全体・Block・各層の更新率を測る。"""

import math
from collections import defaultdict

import torch


@torch.no_grad()
def snapshot_parameters(model):
    # named_parameters は入力と出力で共有する重みを一度だけ返す。
    return {name: p.clone() for name, p in model.named_parameters()}


@torch.no_grad()
def calculate_update_ratios(model, before):
    """更新率 = ||更新後 - 更新前||₂ / ||更新前||₂。before は計算中に使い切る。"""
    names, norms = [], []
    for name, param in model.named_parameters():
        old = before.pop(name)
        weight_norm = old.norm()
        # コピーを差分に再利用。符号を逆にしてもノルムは同じ。
        delta_norm = old.sub_(param).norm()
        names.append(name)
        norms.extend((weight_norm, delta_norm))

    # GPU から数値をまとめて取り出し、パラメータごとの同期待ちを避ける。
    values = torch.stack(norms).reshape(-1, 2).tolist()
    groups = defaultdict(list)
    for name, pair in zip(names, values):
        groups["all"].append(pair)
        layer = name.rsplit(".", 1)[0]
        if name.startswith("blocks."):
            block = ".".join(name.split(".")[:2])
            groups[block].append(pair)
        groups[layer].append(pair)  # 同じ層の weight と bias を合わせる
        if name == "blocks.0.attention.out_proj.weight":
            # 過去の train.csv と同じ、重みだけの更新率も残す。
            groups["legacy"].append(pair)

    ratios = {}
    for group, pairs in groups.items():
        # 各層の比率を平均せず、全要素を連結した場合と同じ L2 ノルムを取る。
        weights, deltas = zip(*pairs)
        ratio = math.hypot(*deltas) / max(math.hypot(*weights), 1e-12)
        column = "update_ratio" if group == "legacy" else f"update_ratio.{group}"
        ratios[column] = ratio
    return ratios
