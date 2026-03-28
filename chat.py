"""
対話インターフェース
--------------------
学習済みモデルに質問して回答を得る。
"""
import os
import torch

from config import ModelConfig
from tokenizer import CharTokenizer
from model import MiniLLM
from data import format_qa


def load_model(
    checkpoint_path: str,
    tokenizer_path: str = "checkpoints/tokenizer.json",
) -> tuple[MiniLLM, CharTokenizer]:
    """チェックポイントからモデルと tokenizer をロードする"""
    tokenizer = CharTokenizer()
    tokenizer.load(tokenizer_path)

    ckpt = torch.load(checkpoint_path, weights_only=False)
    config: ModelConfig = ckpt["config"]
    config.dropout = 0.0   # 推論時は Dropout をオフ

    model = MiniLLM(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stage = ckpt.get("reward", ckpt.get("loss", "?"))
    label = "reward" if "reward" in ckpt else "loss"
    print(f"  ロード: {checkpoint_path}  ({label}={stage:.4f})")
    return model, tokenizer


def ask(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    question: str,
    max_new_tokens: int = 60,
    temperature: float = 0.7,
    top_k: int = 20,
) -> str:
    """質問テキストを与えて回答文字列を返す"""
    prompt = format_qa(question)
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.no_grad():
        generated = model.generate(
            prompt_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    # プロンプト部分を除いて回答を取得
    answer_ids = generated[0, len(prompt_ids) :].tolist()
    answer = tokenizer.decode(answer_ids)

    # 文末（。！？\n）か次の「質問：」が来たら打ち切る
    import re
    m = re.search(r"[。！？\n]|質問：", answer)
    if m:
        answer = answer[: m.end()].rstrip("質問：").strip()
    return answer


def interactive_chat(
    checkpoint_path: str = None,
    temperature: float = 0.7,
    top_k: int = 20,
) -> None:
    """インタラクティブな対話ループ"""

    # 使用するチェックポイントを自動選択
    # finetuned を優先: 小さなデータの RLHF は逆効果になりやすいため
    candidates = [
        "checkpoints/finetuned.pt",
        "checkpoints/rlhf.pt",
        "checkpoints/pretrained.pt",
    ]
    if checkpoint_path is None:
        for c in candidates:
            if os.path.exists(c):
                checkpoint_path = c
                break

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("チェックポイントが見つかりません。先に run_all.py を実行してください。")
        return

    print(f"\n{'='*50}")
    print(f"  ミニ LLM チャット")
    print(f"  'quit' または Ctrl+C で終了")
    print(f"{'='*50}\n")

    model, tokenizer = load_model(checkpoint_path)
    print()

    while True:
        try:
            question = input("あなた: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q", "終了"):
            print("終了します。")
            break

        answer = ask(model, tokenizer, question, temperature=temperature, top_k=top_k)
        print(f"AI   : {answer}\n")


if __name__ == "__main__":
    interactive_chat()
