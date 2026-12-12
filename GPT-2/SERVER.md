# 学科サーバーで GPT-2 を学習する

以前の学科サーバー実験（Slurm の `tesla:1`、CUDA 12.6）を参考にした実行手順。
現在の GPU の型番・VRAM・利用枠は、実際のサーバーで確認する。

## 1. サーバーで環境を作成する

SSH で学科サーバーへ接続し、Git から取得した LLM リポジトリの GPT-2 ディレクトリで実行する。
Mac の仮想環境は転送しない。

```bash
cd ~/LLM/GPT-2  # 実際に clone した場所に合わせる
uv venv --python 3.12
uv pip install --python .venv/bin/python --torch-backend=cu126 -r requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

Python 3.12 は既存の依存関係に合わせた設定。PyTorch 2.8.0 の CUDA 12.6 版を使用する。
ログインノードでは GPU を認識しないことがあるので、CUDA の動作確認は Slurm ジョブ内で行う。
現在の GPU リソースと時間上限は `sinfo -o "%P %D %G %l"` で確認できる。

## 2. データと tokenizer を準備する

データは Git では管理していない。Mac の `data/train.jsonl`、`data/val.jsonl`、`data/test.jsonl` を転送するか、
新規環境で以下を実行して `config.py` の件数で TinyStories を取得する（外部ネットワーク接続が必要）。
既存のデータを保持したい場合は `dataset.py` を再実行しない。

```bash
.venv/bin/python dataset.py
```

初回は tokenizer のデータも取得し、同じキャッシュをジョブから利用できるようにする。

```bash
export TIKTOKEN_CACHE_DIR="$PWD/.cache/tiktoken"
.venv/bin/python -c 'from tokenizer import tokenizer; print(tokenizer.n_vocab)'
ls data/train.jsonl data/val.jsonl data/test.jsonl
mkdir -p logs
```

`logs/` は Slurm がジョブを開始する前に作成しておく。

## 3. GPU 上で1ステップだけ動作確認

```bash
sbatch --time=00:20:00 run_train.sbatch --smoke
squeue -u "$USER"
```

GPU 1枚、CPU 4コア、バッチサイズ1、最大1ステップ。
モデル構造は本学習と同一で、train と validation の評価まで行う（test は使用しない）。
結果は `checkpoints/smoke_<job-id>.pt` と `metrics/smoke_<job-id>_*.csv` に保存される。
確認後、本学習に進む。

## 4. 本学習

`config.py` の学習設定およびモデル名を確認してから実行する。

```bash
sbatch run_train.sbatch
```

必要に応じて実行時間や学習設定を指定できる。例えば次は最大100ステップで終了する。

```bash
sbatch --time=02:00:00 run_train.sbatch --max-steps 100 --checkpoint checkpoints/model_trial.pt
```

既存の checkpoint は上書きされない。モデル名は実験ごとに変更する。
モデルは現時点では学習完了時に保存される仕様のため、時間制限で途中終了すると保存されない場合がある。
GPU メモリ不足の場合は、まず `BATCH_SIZE` や `SEQ_LENGTH` を小さくする。

## 5. 状況・結果の確認

```bash
squeue -u "$USER"
JOB_ID=12345  # sbatch が表示した Job ID に置き換える
tail -f "logs/gpt2-${JOB_ID}.log"
# エラーの確認は別ターミナルで実行
tail -f "logs/gpt2-${JOB_ID}.err"
```

ログには実際の GPU 名、VRAM、学習・検証の loss が表示される。
学習結果は `checkpoints/` と `metrics/` に分かれて保存される。
検証（validation）の Loss・PPL・Accuracy を確認する。
test データは最終モデルの評価まで使用しない。

モデル、データ、ログ、仮想環境、キャッシュは Git で管理しない。
