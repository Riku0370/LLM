"""モデル構造・学習・データセット・保存先の設定。"""

from pathlib import Path


# 学習設定
SEQ_LENGTH = 124
BATCH_SIZE = 8
EPOCHS = 10
MAX_STEPS = None  # None の場合は EPOCHS で指定した回数まで学習する
LEARNING_RATE = 3e-4
MODEL_SEED = 42
DEVICE = "auto"  # auto / cuda / mps / cpu
LOG_INTERVAL = 50000  # loss を表示するステップ間隔（1以上）
VAL_INTERVAL = 500  # val を評価するステップ間隔（1以上）
POSITION_BIN_SIZE = 16  # 位置別評価を何トークンずつ集計するか

# 部品ごとの学習率（None の場合は LEARNING_RATE を使う）
EMBEDDING_LR = None
BLOCKS_LR = None
FINAL_LN_LR = None
OUTPUT_LR = None  # 重み共有をしない場合のみ使用

# モデルの保存名
MODEL_NAME = "model_v3.pt"

# データセット設定
DATASET_NAME = "roneneldan/TinyStories"
TRAIN_SIZE = 50000
VAL_SIZE = 10000
TEST_SIZE = 10000
SPLIT_SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TRAIN_DATA = DATA_DIR / "train.jsonl"
VAL_DATA = DATA_DIR / "val.jsonl"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
METRICS_DIR = PROJECT_DIR / "metrics"
MODEL_PATH = CHECKPOINT_DIR / MODEL_NAME


# モデル構造の設定
class GPTConfig:
    def __init__(
        self,
        vocab_size=50257,
        context_length=1024,
        d_model=768,
        n_heads=12,
        n_layers=12,
        dropout=0.1,
        layer_norm_eps=1e-5,
        qkv_bias=True,
        tie_weights=True,
    ):
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.layer_norm_eps = layer_norm_eps
        self.qkv_bias = qkv_bias
        self.tie_weights = tie_weights
