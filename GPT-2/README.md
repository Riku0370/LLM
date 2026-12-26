# GPT-2型モデルの実行手順

[学習率の比較結果に戻る](../README.md)

`GPT-2/` 内で実行します。モデル構成は12層、12ヘッド、隠れ次元768です。トークン化には `tiktoken` のGPT-2用語彙を使います。

## 前提と環境構築

リポジトリのルートから、以下の手順で専用の仮想環境を作成します。例はmacOSまたはLinuxのシェル向けです。

```bash
cd GPT-2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## CPUで自己注意機構を確認する

1層の小型モデルに、末尾だけが異なる2つの系列を渡します。未来のトークンを参照していなければ、先頭2位置の予測は一致します。データセットや学習済みの重みは不要です。

```bash
python - <<'PY'
import torch
from config import GPTConfig
from transformer import transformer

torch.manual_seed(42)
config = GPTConfig(vocab_size=32, context_length=8, d_model=16, n_heads=2, n_layers=1)
model = transformer(config).eval()
with torch.no_grad():
    a = model(torch.tensor([[1, 2, 3]]))
    b = model(torch.tensor([[1, 2, 9]]))
torch.testing.assert_close(a[:, :2], b[:, :2])
print(a.shape)
PY
```

想定出力は `torch.Size([1, 3, 32])` です。各軸はバッチサイズ、系列長、語彙数を表します。

## 学習率の比較を試す

データ取得とトークナイザーの初回利用にはネットワーク接続が必要です。全量の学習にはGPU環境を推奨します。過去の実験ログを読むだけなら以下の実行は不要です。

1. 新しい環境で [TinyStoriesの分割処理](dataset.py) を実行します。既存の `data/train.jsonl`、`data/val.jsonl`、`data/test.jsonl` は上書きされます。同じデータを使う場合はこの手順を省略してください。

   ```bash
   python dataset.py
   ```

2. 現在の既定値は20エポックです。掲載した実験に合わせて3エポックを指定し、条件ごとに保存先を分けます。既存のチェックポイントと同じ名前を指定すると停止します。

   ```bash
   python train.py --epochs 3 --learning-rate 3e-4 --checkpoint checkpoints/repro_3e-4.pt
   python train.py --epochs 3 --learning-rate 1e-4 --checkpoint checkpoints/repro_1e-4.pt
   ```

3. [検証ログ](metrics/)の `*_val.csv` で同じステップの `loss` と `accuracy` を比較します。保存したモデルを再評価する場合は、次のように実行します。

   ```bash
   python evaluate_checkpoint.py --checkpoint checkpoints/repro_1e-4.pt
   ```

`*_best.pt` は検証損失が最小だった時点、上のコマンドで指定したファイルは最終時点の重みです。[main.py](main.py) は書き出しから次の1トークンをサンプリングします。学習済みの重みを使うには `python main.py --checkpoint checkpoints/repro_1e-4_best.pt` と指定します。
