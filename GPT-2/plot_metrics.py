import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

model_name = "model_v3_50k_lr1e-4"
project_dir = Path(__file__).resolve().parent
metrics_dir = project_dir / "metrics"
result_dir = project_dir / "results" / model_name
result_dir.mkdir(parents=True, exist_ok=True)


train = pd.read_csv(metrics_dir / f"{model_name}_train.csv")
val = pd.read_csv(metrics_dir / f"{model_name}_val.csv")
train_loss = train["loss"].rolling(window=60, min_periods=1).mean()

position = pd.read_csv(metrics_dir / f"{model_name}_val_positions.csv")

# 最終ValidationのPosition別データを取り出す。
last_step = position["step"].max()
latest = position[position["step"] == last_step].sort_values("position_start")
print(latest)

plt.plot(train["step"], train_loss, label="Train")
plt.plot(val["step"], val["loss"], label="Validation")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss")
plt.legend()
plt.savefig(result_dir / "loss.png", dpi=150)

train_ppl = np.exp(train_loss)

plt.figure()
plt.plot(train["step"], train_ppl, label="Train")
plt.plot(val["step"], val["ppl"], label="Validation")

plt.xlabel("Step")
plt.ylabel("Perplexity")
plt.title("Train vs Validation PPL")
plt.yscale("log")
plt.legend()
plt.savefig(result_dir / "ppl.png", dpi=150)


train_accuracy = train["accuracy"].rolling(
    window=500, min_periods=1
).mean()

plt.figure()
plt.plot(train["step"], train_accuracy, label="Train")
plt.plot(val["step"], val["accuracy"], label="Validation")

plt.xlabel("Step")
plt.ylabel("Accuracy")
plt.title("Train vs Validation Accuracy")
plt.legend()
plt.savefig(result_dir / "accuracy.png", dpi=150)

plt.figure()

plt.plot(val["step"], val["accuracy"], label="Top-1")
plt.plot(val["step"], val["top5_accuracy"], label="Top-5")

plt.xlabel("Step")
plt.ylabel("Accuracy")
plt.title("Top-1 vs Top-5 Accuracy")
plt.legend()
plt.savefig(result_dir / "top5_accuracy.png", dpi=150)


# Position別グラフの横軸を作る（1-16、17-32、...）。
labels = (
    latest["position_start"].astype(str)
    + "-"
    + latest["position_end"].astype(str)
)
x = np.arange(len(latest))

# Position別 Top-1 / Top-5 Accuracy
plt.figure(figsize=(8, 5))
plt.bar(x - 0.2, latest["accuracy"], width=0.4, label="Top-1")
plt.bar(x + 0.2, latest["top5_accuracy"], width=0.4, label="Top-5")
plt.xticks(x, labels, rotation=30)
plt.xlabel("Position")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.title(f"Accuracy by Position (step {last_step})")
plt.legend()
plt.tight_layout()
plt.savefig(result_dir / "position_accuracy.png", dpi=150)

# Position別 Loss
plt.figure(figsize=(8, 5))
plt.plot(x, latest["loss"], marker="o")
plt.xticks(x, labels, rotation=30)
plt.xlabel("Position")
plt.ylabel("Loss")
plt.title(f"Loss by Position (step {last_step})")
plt.tight_layout()
plt.savefig(result_dir / "position_loss.png", dpi=150)

# Position別 PPL
plt.figure(figsize=(8, 5))
plt.plot(x, latest["ppl"], marker="o")
plt.xticks(x, labels, rotation=30)
plt.xlabel("Position")
plt.ylabel("Perplexity")
plt.title(f"PPL by Position (step {last_step})")
plt.tight_layout()
plt.savefig(result_dir / "position_ppl.png", dpi=150)

train_grad_norm = train["grad_norm"].rolling(
    window=500, min_periods=1
).median()

train_grad_norm = train["grad_norm"].rolling(
    window=500, min_periods=1
).mean()

plt.figure(figsize=(10, 5))

plt.scatter(
    train["step"],
    train["grad_norm"],
    s=2,
    alpha=0.2,
    label="Raw"
)

plt.plot(
    train["step"],
    train_grad_norm,
    color="red",
    label="Moving Average"
)

plt.xlabel("Step")
plt.ylabel("Gradient Norm")
plt.yscale("log")
plt.title("Train Gradient Norm")
plt.legend()
plt.savefig(result_dir / "grad_norm.png", dpi=150)

# 最初のTransformer BlockのAttention出力層の更新割合
train_update_ratio = train["update_ratio"].rolling(
    window=500, min_periods=1
).mean()

plt.figure(figsize=(10, 5))

plt.scatter(
    train["step"],
    train["update_ratio"],
    s=2,
    alpha=0.2,
    label="Raw"
)

plt.plot(
    train["step"],
    train_update_ratio,
    color="red",
    label="Moving Average (500 steps)"
)

plt.xlabel("Step")
plt.ylabel("Update Ratio")
if train["update_ratio"].min() > 0:
    plt.yscale("log")
plt.title("Train Update Ratio (Block 0 - Attention Output)")
plt.legend()
plt.tight_layout()
plt.savefig(result_dir / "update_ratio.png", dpi=150)


def plot_layer_updates(train, result_dir):
    """全体の更新率と、層ごとの更新率を同じ Step 軸で表示する。"""
    from matplotlib.colors import AsinhNorm

    # CSV は比率、図は %。旧形式の update_ratio は比較用なのでここでは除く。
    ratios = train.set_index("step").filter(regex=r"^update_ratio\.").mul(100)
    ratios.columns = ratios.columns.str.replace("update_ratio.", "", regex=False)
    overall = ratios.pop("all")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(overall.index, overall, s=3, alpha=0.25, label="Raw")
    ax.plot(overall.rolling(500, min_periods=1).mean(), color="teal",
            label="Moving average (500 steps)")
    ax.set(xlabel="Step", ylabel="Update ratio (%)", title="All parameters")
    ax.legend()
    fig.tight_layout()
    fig.savefig(result_dir / "update_ratio_all.png", dpi=150)

    # 序盤は毎 Step、全期間は最大 500 区間にまとめて中央値を表示。
    width = max(1, int(np.ceil(ratios.index.max() / 500)))
    grouped = ratios.groupby((ratios.index - 1) // width).median()
    grouped = grouped.reindex(range(int(grouped.index.max()) + 1))
    early = ratios.reindex(range(1, min(200, ratios.index.max()) + 1))
    # 小さな変化も読めるように、大きな値ほど色の変化を緩やかにする。
    # 左右で同じ色には同じ更新率を割り当てる。
    scale = max(float(np.nanmedian(ratios.values)), 1e-12)
    norm = AsinhNorm(linear_width=scale, vmin=0, vmax=max(ratios.max().max(), scale))
    height = max(6, 0.21 * len(ratios.columns) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(15, height), sharey=True,
                             width_ratios=[1, 2], layout="constrained")
    full_title = "Full run | raw" if width == 1 else f"Full run | median per {width} steps"
    for ax, data, title, bin_width, last in [
        (axes[0], early, f"First {len(early)} steps | raw", 1, early.index.max()),
        (axes[1], grouped, full_title, width, ratios.index.max()),
    ]:
        # 最後の区間だけ短い場合も、実際の Step に合わせる。
        edges = np.append(np.arange(0, last, bin_width), last) + 0.5
        heatmap = ax.pcolormesh(edges, np.arange(len(data.columns) + 1) - 0.5,
                                data.T, norm=norm, cmap="viridis")
        ax.set(xlabel="Step", title=title)
    axes[0].invert_yaxis()
    axes[0].set_yticks(range(len(ratios.columns)), ratios.columns, fontsize=9)
    for label in axes[0].get_yticklabels():
        if label.get_text().count(".") == 1 and label.get_text().startswith("blocks."):
            label.set_weight("bold")
    fig.colorbar(heatmap, ax=axes, label="Update ratio (%)", shrink=0.55)
    fig.suptitle("Update ratio by layer   |   Bold rows show block totals")
    fig.savefig(result_dir / "update_ratio_layers.png", dpi=150)


# 旧実験には全層の記録がないため、以前のグラフだけを作成する。
if "update_ratio.all" in train:
    plot_layer_updates(train, result_dir)

# 全ての画像を保存してから、画面に表示する。
plt.show()
