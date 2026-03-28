"""
事前学習 (Pre-training)
-----------------------
タスク: 次トークン予測 (Next Token Prediction)

モデルはテキストの各位置で「次の文字は何か？」を予測することで、
言語のパターンと知識を学習する。

損失: Cross-Entropy
  各位置の予測分布と正解トークンの負の対数尤度を最小化する。
  Loss = -log P(正解トークン | これまでのトークン)

最適化: AdamW + コサイン学習率スケジューラ
"""
import os
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import ModelConfig
from tokenizer import CharTokenizer
from model import MiniLLM
from data import PRETRAIN_TEXT


class TextDataset(Dataset):
    """
    テキストをスライディングウィンドウで切り出すデータセット。

    例: context_len=4, tokens=[A,B,C,D,E,F,G]
      idx=0 → x=[A,B,C,D], y=[B,C,D,E]
      idx=1 → x=[B,C,D,E], y=[C,D,E,F]
      ...

    各 x[i] の正解ラベルは y[i] = x[i+1] （次のトークン）。
    """
    def __init__(self, tokens: list[int], context_len: int):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.context_len = context_len

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.context_len)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[idx : idx + self.context_len + 1]
        return chunk[:-1], chunk[1:]  # (入力, 正解ラベル)


def pretrain(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    text: str,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 3e-4,
    save_path: str = "checkpoints/pretrained.pt",
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    tokens = tokenizer.encode(text)
    dataset = TextDataset(tokens, model.config.context_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # AdamW: Adam + Weight Decay（L2 正則化）
    optimizer = optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95)
    )
    # コサイン学習率: 最初は大きく、徐々に小さくなる
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(loader)
    )

    print(f"\n{'='*50}")
    print(f"  事前学習開始")
    print(f"  データ: {len(tokens):,} トークン / バッチ数: {len(loader)}")
    print(f"{'='*50}")

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in loader:
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            # 勾配クリッピング: 勾配爆発を防ぐ
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if epoch % 10 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{epochs}  Loss: {avg_loss:.4f}  LR: {lr_now:.2e}")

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
    tokenizer.build_vocab(PRETRAIN_TEXT)
    os.makedirs("checkpoints", exist_ok=True)
    tokenizer.save("checkpoints/tokenizer.json")

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128, num_heads=4, num_layers=4,
        context_len=128, ff_dim=512, dropout=0.1,
    )
    model = MiniLLM(config)

    pretrain(model, tokenizer, PRETRAIN_TEXT, epochs=50)
