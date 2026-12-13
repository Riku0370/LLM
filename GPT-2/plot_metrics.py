import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

model_name = "model_v2_1797081270535499791"
result_dir = Path(__file__).resolve().parent / "results" / model_name
result_dir.mkdir(parents=True, exist_ok=True)


train = pd.read_csv(f"metrics/{model_name}_train.csv")
val = pd.read_csv(f"metrics/{model_name}_val.csv")
train_loss = train["loss"].rolling(window=500, min_periods=1).mean()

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