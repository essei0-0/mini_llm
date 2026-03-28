"""
全ステップ一括実行
------------------
実行順序:
  Step 1: 事前学習   (Pre-training)      ~ 2-5 分 (CPU)
  Step 2: ファインチューニング            ~ 1-2 分
  Step 3: 報酬モデル学習 + RLHF          ~ 1-2 分
  Step 4: 生成テスト

使い方:
  python run_all.py
"""
import os
import torch

from config import ModelConfig
from tokenizer import CharTokenizer
from model import MiniLLM
from data import PRETRAIN_TEXT
from train import pretrain
from finetune import finetune
from rlhf import RewardModel, train_reward_model, rlhf_train
from chat import load_model, ask


def make_model(tokenizer: CharTokenizer) -> tuple[ModelConfig, MiniLLM]:
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=64,    # 128→64 で高速化（概念理解には十分）
        num_heads=4,     # head_dim = 64/4 = 16
        num_layers=2,    # 4→2 で高速化
        context_len=128,
        ff_dim=256,      # embed_dim × 4
        dropout=0.1,
    )
    return config, MiniLLM(config)


def main() -> None:
    print("\n" + "=" * 50)
    print("  ミニ LLM 学習パイプライン")
    print("=" * 50)

    # ── Step 1: 事前学習 ─────────────────────────────────────────
    print("\n[Step 1] 事前学習 (Pre-training)")
    print("  次トークン予測でテキストのパターンを学習します\n")

    tokenizer = CharTokenizer()
    tokenizer.build_vocab(PRETRAIN_TEXT)
    os.makedirs("checkpoints", exist_ok=True)
    tokenizer.save("checkpoints/tokenizer.json")

    _, model = make_model(tokenizer)
    pretrain(model, tokenizer, PRETRAIN_TEXT, epochs=10)

    # ── Step 2: ファインチューニング ─────────────────────────────
    print("[Step 2] ファインチューニング (Instruction Fine-tuning)")
    print("  Q&A 形式の回答生成を学習します\n")

    _, model = make_model(tokenizer)
    finetune(model, tokenizer, epochs=30)

    # ── Step 3: RLHF ─────────────────────────────────────────────
    print("[Step 3] RLHF (Reward Model + REINFORCE)")
    print("  選好データで報酬モデルを学習し、強化学習で改善します\n")

    _, model = make_model(tokenizer)
    ckpt = torch.load("checkpoints/finetuned.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    reward_model = RewardModel(model)
    train_reward_model(reward_model, tokenizer, epochs=15)

    rlhf_train(model, reward_model, tokenizer, epochs=10)

    # ── Step 4: テスト ────────────────────────────────────────────
    print("[Step 4] 生成テスト")

    for path in ["checkpoints/rlhf.pt", "checkpoints/finetuned.pt"]:
        if os.path.exists(path):
            test_model, test_tok = load_model(path)
            break

    questions = [
        "日本の首都はどこですか？",
        "水の化学式は何ですか？",
        "あなたは何ですか？",
        "富士山の高さは？",
        "重力を発見したのは誰ですか？",
        "人工知能とは何ですか？",
    ]

    print("\n  ── テスト結果 ───────────────────────────────")
    for q in questions:
        a = ask(test_model, test_tok, q)
        print(f"  Q: {q}")
        print(f"  A: {a}")
        print()

    print("=" * 50)
    print("  完了！  対話するには: python chat.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
