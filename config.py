"""
ミニLLM 設定ファイル
-------------------
モデルのハイパーパラメータを一元管理する。
"""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 100    # トークナイザーが動的に設定する
    embed_dim: int = 128     # 埋め込みベクトルの次元数
    num_heads: int = 4       # Multi-Head Attention のヘッド数
    num_layers: int = 4      # Transformer ブロックの積み重ね数
    context_len: int = 128   # 1回に処理できる最大トークン数
    ff_dim: int = 512        # Feed-Forward 層の中間次元 (通常 embed_dim × 4)
    dropout: float = 0.1     # ドロップアウト率（推論時は 0.0 に設定）
