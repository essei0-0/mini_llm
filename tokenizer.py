"""
文字レベルトークナイザー
------------------------
テキストの各文字を一意の整数 ID に変換する最もシンプルなトークナイザー。

実際の LLM（GPT 等）では BPE (Byte Pair Encoding) や
SentencePiece を使うが、仕組みを理解するには文字レベルが最も分かりやすい。

  "東京" → [45, 12]   (エンコード)
  [45, 12] → "東京"   (デコード)
"""
import json


class CharTokenizer:
    PAD = "<PAD>"   # パディングトークン (ID=0)
    UNK = "<UNK>"   # 未知文字トークン (ID=1)

    def __init__(self):
        self.char2idx: dict[str, int] = {}
        self.idx2char: dict[int, str] = {}
        self.vocab_size: int = 0

    def build_vocab(self, text: str) -> None:
        """テキストに出現する全文字から語彙を構築する"""
        special = [self.PAD, self.UNK]
        chars = sorted(set(text))
        all_tokens = special + chars

        self.char2idx = {c: i for i, c in enumerate(all_tokens)}
        self.idx2char = {i: c for i, c in enumerate(all_tokens)}
        self.vocab_size = len(all_tokens)
        print(f"語彙サイズ: {self.vocab_size} 文字")

    def encode(self, text: str) -> list[int]:
        """テキスト → トークン ID 列"""
        unk_id = self.char2idx[self.UNK]
        return [self.char2idx.get(c, unk_id) for c in text]

    def decode(self, ids: list[int]) -> str:
        """トークン ID 列 → テキスト（特殊トークンは除去）"""
        skip = {self.char2idx.get(self.PAD, -1), self.char2idx.get(self.UNK, -1)}
        return "".join(self.idx2char[i] for i in ids if i in self.idx2char and i not in skip)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"char2idx": self.char2idx}, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.char2idx = data["char2idx"]
        self.idx2char = {v: k for k, v in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)
