# mini_llm

LLM の仕組みを理解するために作った最小実装。
Token → Embedding → Attention → FeedForward の流れを Python + PyTorch で実装している。

## 構成

```
mini_llm/
├── config.py      # ハイパーパラメータ設定
├── tokenizer.py   # 文字レベルトークナイザー
├── model.py       # Transformer モデル本体
├── data.py        # 学習データ（事前学習テキスト / Q&A / RLHF 選好データ）
├── train.py       # 事前学習
├── finetune.py    # ファインチューニング
├── rlhf.py        # 強化学習（報酬モデル + REINFORCE）
├── chat.py        # 対話インターフェース
└── run_all.py     # 全ステップ一括実行
```

## モデルの構造

```
Token IDs
  ↓ TokenEmbedding      整数 → 密なベクトル
  ↓ PositionalEncoding  位置情報を加算
  ↓ TransformerBlock × N
      ├─ MultiHeadAttention  どのトークンに注目するか
      └─ FeedForward         情報を非線形変換
  ↓ LM Head
Logits（次トークンの確率分布）
```

## 学習パイプライン

| ステップ | 内容 |
|---|---|
| **事前学習** | テキストを読ませて次トークン予測を学ぶ。日本語の文章構造を習得する。 |
| **ファインチューニング** | Q&A 形式のデータで質問に答える形式を学ぶ。回答部分のみで損失を計算。 |
| **RLHF** | 「良い回答 / 悪い回答」の選好データで報酬モデルを学習し、REINFORCE で改善する。 |

## セットアップ

```bash
pip install torch
```

## 使い方

### 全ステップ一括実行（学習 → テスト）

```bash
python run_all.py
```

### 対話

```bash
python chat.py
```

```
あなた: 日本の首都はどこですか？
AI   : 日本の首都は東京です。

あなた: quit
```

### 個別実行

```bash
python train.py      # 事前学習
python finetune.py   # ファインチューニング
python rlhf.py       # RLHF
```

## 学習データのカスタマイズ

`data.py` を編集して独自の知識を学習させられる。

```python
# PRETRAIN_TEXT に知識を追記
"猫はネコ科の哺乳動物です。鳴き声は「にゃー」です。\n"

# FINETUNE_QA に Q&A を追加
("猫はどんな動物ですか？", "猫はネコ科の哺乳動物です。"),
```

編集後に `python run_all.py` で再学習する。
