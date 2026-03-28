"""
RLHF (Reinforcement Learning from Human Feedback) 簡易実装
-----------------------------------------------------------
実際の ChatGPT/InstructGPT の学習パイプライン:

  Step 1: SFT (Supervised Fine-Tuning)  ← finetune.py で完了
  Step 2: Reward Model Training         ← このファイルの前半
  Step 3: RL with PPO                   ← このファイルの後半 (REINFORCE で近似)

── Step 2: 報酬モデル (Reward Model) ────────────────────────────────
人間の「good/bad」評価データから、回答の品質スコアを予測するモデル。

学習データ: (プロンプト, chosen 回答, rejected 回答) のトリプレット
損失 (Bradley-Terry モデル):
  L = -log σ(r_chosen - r_rejected)
  → chosen の報酬スコアが rejected より高くなるよう学習

── Step 3: 強化学習 (REINFORCE) ─────────────────────────────────────
REINFORCE アルゴリズム (Monte Carlo Policy Gradient):
  for each episode (プロンプト):
    1. 現在のモデル (policy) で回答を生成
    2. 報酬モデルでスコア R を計算
    3. 勾配更新: θ ← θ + α * R * ∇ log π(a | s)

  → R が大きい（良い回答）ほど、その生成確率を上げる

実際の PPO との違い:
  - PPO: クリッピングで更新幅を制限。Value Function でベースラインを計算。
  - REINFORCE: よりシンプル。分散が大きいため学習が不安定になりやすい。
  ※ 本実装では概念理解を優先し REINFORCE を使用

KL ペナルティ (本実装では省略):
  RL 更新が大きすぎると SFT 段階で学んだ能力を忘れる（破滅的忘却）。
  実際には KL(π || π_sft) ペナルティを報酬に加算して防ぐ。
  R_adjusted = R - β * KL(π(a|s) || π_sft(a|s))
"""
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import ModelConfig
from tokenizer import CharTokenizer
from model import MiniLLM
from data import RLHF_PREFERENCES, format_qa


# ─────────────────────────────────────────────────────────────────────
# 報酬モデル
# ─────────────────────────────────────────────────────────────────────

class RewardModel(nn.Module):
    """
    (プロンプト + 回答) のトークン列を受け取り、
    回答の品質スコア (スカラー) を返すモデル。

    SFT モデルの重みをコピーして初期化し、出力層だけ差し替える
    （転移学習）。これにより学習済みの言語表現を活用できる。
    """

    def __init__(self, base_model: MiniLLM):
        super().__init__()
        self.config = base_model.config

        # SFT モデルの重みを完全コピー（共有しない）
        base = copy.deepcopy(base_model)
        self.token_emb = base.token_emb
        self.pos_emb = base.pos_emb
        self.blocks = base.blocks
        self.ln_f = base.ln_f

        # スカラー報酬を出力するヘッド (新規追加)
        self.reward_head = nn.Linear(self.config.embed_dim, 1, bias=False)
        nn.init.zeros_(self.reward_head.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T) トークン ID 列 (プロンプト + 回答)
        Returns:
            reward: (B,) 各シーケンスの報酬スコア
        """
        B, T = x.shape
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)

        h = self.token_emb(x)
        h = self.pos_emb(h)
        for block in self.blocks:
            h = block(h, mask)
        h = self.ln_f(h)

        # 系列の最後のトークンの隠れ状態を使ってスコアを計算
        # （EOS トークンが全体を要約している、という直感）
        return self.reward_head(h[:, -1, :]).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────
# 選好データセット
# ─────────────────────────────────────────────────────────────────────

class PreferenceDataset(Dataset):
    """chosen / rejected ペアのデータセット"""

    def __init__(self, preferences: list, tokenizer: CharTokenizer, context_len: int):
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for pref in preferences:
            chosen_ids   = tokenizer.encode(format_qa(pref["prompt"], pref["chosen"]))
            rejected_ids = tokenizer.encode(format_qa(pref["prompt"], pref["rejected"]))

            def pad(ids: list[int]) -> torch.Tensor:
                ids = ids[:context_len]
                ids = ids + [0] * (context_len - len(ids))
                return torch.tensor(ids, dtype=torch.long)

            self.samples.append((pad(chosen_ids), pad(rejected_ids)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


# ─────────────────────────────────────────────────────────────────────
# Step 2: 報酬モデルの学習
# ─────────────────────────────────────────────────────────────────────

def train_reward_model(
    reward_model: RewardModel,
    tokenizer: CharTokenizer,
    epochs: int = 40,
    lr: float = 1e-4,
    save_path: str = "checkpoints/reward_model.pt",
) -> None:
    """
    Bradley-Terry 損失で報酬モデルを学習する。

    L = -log σ(r_chosen - r_rejected)

    σ(x) = 1 / (1 + e^(-x))  (シグモイド関数)
    → r_chosen > r_rejected のとき L が小さくなる
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    dataset = PreferenceDataset(RLHF_PREFERENCES, tokenizer, reward_model.config.context_len)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 報酬ヘッドのみを更新（Transformer 部分は固定）
    # ※ 小データなので全体を学習すると過学習しやすい
    optimizer = optim.AdamW(reward_model.reward_head.parameters(), lr=lr)

    print(f"\n{'='*50}")
    print(f"  報酬モデル学習開始  (選好データ: {len(dataset)} 件)")
    print(f"{'='*50}")

    for epoch in range(1, epochs + 1):
        reward_model.train()
        total_loss = 0.0
        correct = 0

        for chosen_ids, rejected_ids in loader:
            optimizer.zero_grad()

            r_chosen   = reward_model(chosen_ids)
            r_rejected = reward_model(rejected_ids)

            # Bradley-Terry 損失: chosen > rejected を学習
            loss = -F.logsigmoid(r_chosen - r_rejected).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # 精度: chosen の報酬 > rejected の報酬 の割合
            correct += (r_chosen > r_rejected).float().mean().item()

        if epoch % 10 == 0 or epoch == 1:
            avg_loss = total_loss / len(loader)
            acc = correct / len(loader) * 100
            print(f"  Epoch {epoch:3d}/{epochs}  Loss: {avg_loss:.4f}  Accuracy: {acc:.1f}%")

    torch.save(reward_model.reward_head.state_dict(), save_path)
    print(f"\n  完了 → {save_path}\n")


# ─────────────────────────────────────────────────────────────────────
# Step 3: REINFORCE による強化学習
# ─────────────────────────────────────────────────────────────────────

def rlhf_train(
    model: MiniLLM,
    reward_model: RewardModel,
    tokenizer: CharTokenizer,
    epochs: int = 30,
    lr: float = 5e-5,
    save_path: str = "checkpoints/rlhf.pt",
) -> None:
    """
    REINFORCE アルゴリズムで言語モデルを最適化する。

    各エポックで全プロンプトに対して:
      1. モデルで回答をサンプリング生成
      2. 報酬モデルでスコアを取得
      3. 勾配更新: ∇L = -R * ∇ log π(生成系列)

    ベースライン (分散低減):
      バッチ内の平均報酬を引くことで勾配のノイズを減らす。
      R_adjusted = R - mean(R_batch)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    prompts = [p["prompt"] for p in RLHF_PREFERENCES]

    print(f"\n{'='*50}")
    print(f"  RLHF (REINFORCE) 開始  (プロンプト数: {len(prompts)})")
    print(f"{'='*50}")

    best_reward = float("-inf")

    for epoch in range(1, epochs + 1):
        model.train()
        reward_model.eval()

        rewards: list[float] = []
        log_probs_list: list[torch.Tensor] = []

        # ── Phase 1: 生成と報酬計算（勾配なし） ─────────────────
        for prompt in prompts:
            prompt_ids = tokenizer.encode(format_qa(prompt))
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

            with torch.no_grad():
                generated = model.generate(
                    prompt_tensor,
                    max_new_tokens=25,
                    temperature=1.0,
                    top_k=15,
                )

            # 報酬スコアを計算
            seq = generated[:, : model.config.context_len]
            if seq.size(1) < 2:
                continue
            # PAD で不足分を補う
            if seq.size(1) < model.config.context_len:
                pad = torch.zeros(1, model.config.context_len - seq.size(1), dtype=torch.long)
                seq = torch.cat([seq, pad], dim=1)

            with torch.no_grad():
                reward = reward_model(seq).item()
            rewards.append(reward)

            # ── Phase 2: log π(生成系列) を計算（勾配あり） ────
            full_seq = generated[:, : model.config.context_len + 1]
            x = full_seq[:, :-1]
            y = full_seq[:, 1:].clone()
            y[:, : len(prompt_ids) - 1] = -100   # プロンプト部分を除外

            logits = model(x)
            log_p = -F.cross_entropy(
                logits.view(-1, model.config.vocab_size),
                y.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            log_probs_list.append(log_p)

        if not rewards:
            continue

        # ── Phase 3: REINFORCE 更新 ──────────────────────────────
        baseline = sum(rewards) / len(rewards)   # 平均報酬をベースラインに

        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, requires_grad=True)

        for reward, log_p in zip(rewards, log_probs_list):
            advantage = reward - baseline          # ベースライン引き算
            total_loss = total_loss + (-advantage * log_p)

        total_loss = total_loss / len(rewards)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        avg_reward = sum(rewards) / len(rewards)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  Avg Reward: {avg_reward:.4f}  "
                  f"Baseline: {baseline:.4f}")

        if avg_reward > best_reward:
            best_reward = avg_reward
            torch.save(
                {"model_state": model.state_dict(), "config": model.config,
                 "epoch": epoch, "reward": avg_reward},
                save_path,
            )

    print(f"\n  完了 → 最良平均報酬: {best_reward:.4f}  保存先: {save_path}\n")


if __name__ == "__main__":
    tokenizer = CharTokenizer()
    tokenizer.load("checkpoints/tokenizer.json")

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128, num_heads=4, num_layers=4,
        context_len=128, ff_dim=512,
    )

    # ファインチューニング済みモデルをロード
    model = MiniLLM(config)
    ckpt = torch.load("checkpoints/finetuned.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    # 報酬モデルを構築・学習
    reward_model = RewardModel(model)
    train_reward_model(reward_model, tokenizer)

    # RLHF で最適化
    rlhf_train(model, reward_model, tokenizer)
