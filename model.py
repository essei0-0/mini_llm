"""
ミニ LLM モデル本体
-------------------
GPT スタイルのデコーダーオンリー Transformer。

全体の流れ:
  Token IDs (整数列)
    ↓  [Step 1] TokenEmbedding  ── 整数 → 密なベクトル
    ↓  [Step 2] PositionalEncoding  ── 位置情報を加算
    ↓  [Step 3/4] TransformerBlock × num_layers
         ├─ MultiHeadAttention  ── どのトークンに注目するか
         └─ FeedForward         ── 情報を非線形変換
    ↓  LayerNorm
    ↓  LM Head (Linear)
  Logits (各トークンの生成スコア)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ─────────────────────────────────────────────────────────────────────
# Step 1: Token Embedding
# ─────────────────────────────────────────────────────────────────────

class TokenEmbedding(nn.Module):
    """
    各トークン ID（整数）を embed_dim 次元の密なベクトルに変換する。

    例: vocab_size=200, embed_dim=128 の場合、
        200×128 の行列（埋め込みテーブル）を学習する。
        ID=5 → テーブルの 5 行目のベクトル [0.2, -0.5, 0.8, ...]

    意味的に似たトークンは、学習後に近いベクトルを持つようになる。
    """
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T)  整数トークン ID
        # 戻り値: (B, T, embed_dim)  浮動小数点ベクトル
        return self.embedding(x)


# ─────────────────────────────────────────────────────────────────────
# Step 2: Positional Encoding
# ─────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Transformer はトークンの「順序」を本質的に持たないため、
    位置情報を明示的に埋め込みに加算する。

    ここでは学習可能な位置埋め込みを使用（GPT-2 スタイル）。
    元の Transformer 論文では固定の sin/cos を使っていた。

    例: 位置 0 のベクトル + 位置埋め込み[0] → 「0 番目にある」ことを表現
    """
    def __init__(self, context_len: int, embed_dim: int):
        super().__init__()
        self.pos_embedding = nn.Embedding(context_len, embed_dim)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, embed_dim)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)  # [0, 1, 2, ..., T-1]
        return x + self.pos_embedding(positions)  # トークン埋め込み + 位置埋め込み


# ─────────────────────────────────────────────────────────────────────
# Step 3: Multi-Head Self-Attention
# ─────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    各トークンが他のトークンにどれだけ「注目」するかを計算する。

    ── 仕組み ──────────────────────────────────────────────────────
    Q (Query) : 「自分はどんな情報を探しているか？」
    K (Key)   : 「自分はどんな情報を持っているか？」
    V (Value) : 「実際に渡す情報の内容」

    Attention(Q, K, V) = softmax(Q K^T / √d_k) × V

    1. Q と K の内積でスコアを計算（どれだけ関連性があるか）
    2. √d_k で割ってスケーリング（内積が大きすぎると softmax が飽和する）
    3. softmax で 0〜1 の確率分布に変換
    4. V に確率をかけて加重平均

    ── Multi-Head ──────────────────────────────────────────────────
    複数のヘッドで並列計算することで、異なる種類の関係性
    （構文的依存、意味的類似性など）を同時に捉えられる。

    ── Causal Mask ─────────────────────────────────────────────────
    GPT 等のデコーダーモデルでは、位置 i から見て
    未来の位置 i+1, i+2, ... を参照できないように -∞ でマスクする。
    （学習時に "答え" を見てしまうのを防ぐ）
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim は num_heads で割り切れる必要があります"

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5  # 1 / √d_k

        # Q, K, V を一つの行列でまとめて計算（効率化）
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.shape  # (バッチ, 系列長, 埋め込み次元)

        # ── Q, K, V を計算 ────────────────────────────────────────
        qkv = self.qkv_proj(x)                    # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)            # それぞれ (B, T, C)

        # マルチヘッド用に reshape: (B, num_heads, T, head_dim)
        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        # ── Attention スコア: Q K^T / √d_k ───────────────────────
        # (B, num_heads, T, T)  ← 全トークン対のスコア行列
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Causal Mask: 未来のトークンを -∞ でマスク
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        # Softmax で確率分布に変換
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # ── V の加重和 ────────────────────────────────────────────
        out = attn @ v                             # (B, num_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # ヘッドを結合

        return self.out_proj(out)


# ─────────────────────────────────────────────────────────────────────
# Step 4: Feed-Forward Network
# ─────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    各位置のトークンに独立して適用される 2 層の全結合ネットワーク。

    Attention が「どの情報を集めるか」を決めるのに対して、
    FFN は「集めた情報をどう変換・抽象化するか」を担当する。

    Linear(d → 4d) → GELU → Linear(4d → d)

    GELU: ReLU の滑らかなバージョン。GPT-2 で採用された活性化関数。
    """
    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02 / math.sqrt(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# ─────────────────────────────────────────────────────────────────────
# Transformer ブロック (Attention + FF + 残差接続)
# ─────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    1 層分の Transformer ブロック。

    x ─→ LayerNorm ─→ MultiHeadAttention ─→ (+) ─→ LayerNorm ─→ FeedForward ─→ (+)
    └─────────────────────────────────────────┘   └─────────────────────────────────┘
              残差接続 (Residual Connection)                  残差接続

    残差接続: x = x + F(x)
      → 勾配が層を素通りできるため、深いネットワークの学習が安定する
      → 「微調整」として機能し、各ブロックが差分のみを学習する

    Pre-Layer Norm: Attention/FF の「前」に LayerNorm を適用する方式。
      元の論文は Post-LN だったが、GPT-2 以降は Pre-LN が主流。
      学習がより安定する。
    """
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(embed_dim, ff_dim, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)   # Attention + 残差
        x = x + self.ff(self.ln2(x))            # FeedForward + 残差
        return x


# ─────────────────────────────────────────────────────────────────────
# ミニ LLM 本体
# ─────────────────────────────────────────────────────────────────────

class MiniLLM(nn.Module):
    """
    GPT スタイルのデコーダーオンリー言語モデル。

    学習タスク: 次トークン予測
      入力:  [「東」,「京」,「は」]
      出力:  [「京」,「は」,「日」]  (各位置で次のトークンを予測)

    Weight Tying:
      入力の TokenEmbedding と出力の LM Head で重みを共有する。
      同じ「語彙空間」を入力と出力で使うため理論的に自然で、
      パラメータ数を削減できる。（GPT-2 でも採用）
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── 埋め込み層 ──────────────────────────────────────────
        self.token_emb = TokenEmbedding(config.vocab_size, config.embed_dim)
        self.pos_emb = PositionalEncoding(config.context_len, config.embed_dim)
        self.emb_drop = nn.Dropout(config.dropout)

        # ── Transformer ブロック ────────────────────────────────
        self.blocks = nn.ModuleList([
            TransformerBlock(config.embed_dim, config.num_heads, config.ff_dim, config.dropout)
            for _ in range(config.num_layers)
        ])

        # ── 出力層 ──────────────────────────────────────────────
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Weight Tying: 入力埋め込みテーブルと出力行列を共有
        self.lm_head.weight = self.token_emb.embedding.weight

        n_params = sum(p.numel() for p in self.parameters())
        print(f"パラメータ数: {n_params:,} ({n_params/1e6:.2f}M)")

    def _causal_mask(self, T: int, device) -> torch.Tensor:
        """位置 i は 0..i のみ参照可能な下三角マスク"""
        return torch.tril(torch.ones(T, T, device=device)).view(1, 1, T, T)

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Args:
            x:       (B, T) トークン ID 列
            targets: (B, T) 正解ラベル (損失計算時のみ)
        Returns:
            targets あり → (logits, loss)
            targets なし → logits
        """
        B, T = x.shape
        mask = self._causal_mask(T, x.device)

        # Step 1: Token → Embedding
        h = self.token_emb(x)          # (B, T, embed_dim)
        # Step 2: + Positional Encoding
        h = self.pos_emb(h)            # (B, T, embed_dim)
        h = self.emb_drop(h)

        # Step 3 & 4: Transformer ブロック (Attention + FF) × num_layers
        for block in self.blocks:
            h = block(h, mask)

        h = self.ln_f(h)

        # 次トークンの生成スコア (logits)
        logits = self.lm_head(h)       # (B, T, vocab_size)

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=0,        # PAD トークンは損失計算から除外
            )
            return logits, loss

        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = None,
    ) -> torch.Tensor:
        """
        テキスト生成（自己回帰デコーディング）

        1 トークンずつ生成し、生成したトークンを入力に追加しながら繰り返す。

        temperature: 低い → 確定的（最頻トークンを選ぶ）/ 高い → ランダム
        top_k:       確率上位 k 個のトークンのみからサンプリング
        top_p:       累積確率が p を超えるまでのトークンのみ (nucleus sampling)
        """
        self.eval()
        idx = prompt_ids.clone()

        for _ in range(max_new_tokens):
            # コンテキスト長に収まるよう末尾を切り出す
            idx_cond = idx[:, -self.config.context_len:]

            logits = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            # Top-K フィルタリング
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k).values[:, -1:]
                logits[logits < thresh] = float("-inf")

            # Top-P フィルタリング (Nucleus Sampling)
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")
                logits.scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)

        return idx
