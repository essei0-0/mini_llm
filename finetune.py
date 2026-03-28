"""
ファインチューニング (Instruction Fine-tuning)
----------------------------------------------
事前学習済みモデルを Q&A 形式に特化させる。

ポイント: 損失計算をプロンプト部分を除外して行う
  入力: "質問：東京とは？\n回答："
  出力: "質問：東京とは？\n回答：東京は日本最大の都市です。\n"
  損失: ↑↑↑↑↑↑↑↑↑↑↑↑↑↑ ここを除外  ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑ ここだけ計算

  プロンプト部分のラベルを -100 (ignore_index) にセットすることで
  Cross-Entropy から除外できる。
  モデルは「回答の生成方法」だけを効率的に学べる。

これは Instruction Tuning / SFT (Supervised Fine-tuning) と呼ばれる
RLHF の最初のステップでもある。
"""
import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import ModelConfig
from tokenizer import CharTokenizer
from model import MiniLLM
from data import FINETUNE_QA, format_qa


class QADataset(Dataset):
    """Q&A ファインチューニング用データセット"""

    def __init__(self, qa_pairs: list, tokenizer: CharTokenizer, context_len: int):
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for question, answer in qa_pairs:
            full_text = format_qa(question, answer)
            prompt_text = format_qa(question)          # 「回答：」まで

            full_ids = tokenizer.encode(full_text)
            prompt_len = len(tokenizer.encode(prompt_text))

            if len(full_ids) > context_len:
                continue

            # context_len + 1 にパディングして x, y を作る
            padded = full_ids + [0] * (context_len + 1 - len(full_ids))
            x = torch.tensor(padded[:-1], dtype=torch.long)
            y = torch.tensor(padded[1:],  dtype=torch.long)

            # プロンプト部分を ignore_index=-100 でマスク
            # y[i] はトークン i+1 の正解。プロンプトの最後のトークン「：」まで除外。
            y[: prompt_len - 1] = -100

            self.samples.append((x, y))

        print(f"ファインチューニングサンプル数: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def finetune(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4,
    load_path: str = "checkpoints/pretrained.pt",
    save_path: str = "checkpoints/finetuned.pt",
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 事前学習済みの重みをロード
    if os.path.exists(load_path):
        ckpt = torch.load(load_path, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  事前学習済みモデルをロード: {load_path}  (Loss: {ckpt['loss']:.4f})")

    dataset = QADataset(FINETUNE_QA, tokenizer, model.config.context_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ファインチューニングは低い学習率で慎重に
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    print(f"\n{'='*50}")
    print(f"  ファインチューニング開始")
    print(f"{'='*50}")

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in loader:
            optimizer.zero_grad()
            logits = model(x)

            # プロンプト部分 (y=-100) を除外して損失計算
            loss = F.cross_entropy(
                logits.view(-1, model.config.vocab_size),
                y.view(-1),
                ignore_index=-100,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"model_state": model.state_dict(), "config": model.config,
                 "epoch": epoch, "loss": avg_loss},
                save_path,
            )

    print(f"\n  完了 → 最良 Loss: {best_loss:.4f}  保存先: {save_path}\n")


if __name__ == "__main__":
    tokenizer = CharTokenizer()
    tokenizer.load("checkpoints/tokenizer.json")

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128, num_heads=4, num_layers=4,
        context_len=128, ff_dim=512, dropout=0.1,
    )
    model = MiniLLM(config)
    finetune(model, tokenizer)
