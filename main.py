import json
import time
from pathlib import Path

from tokenizer import Tokenizer


def iter_corpus_texts(corpus_dirs):
    """Stream text documents from all valid `.jsonl` files in constant RAM."""
    docs = 0
    for root in corpus_dirs:
        if not root.exists():
            continue
        for file_path in sorted(root.rglob("*.jsonl")):
            if "rejected" in file_path.name.lower():
                continue
            with file_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    text = row.get("text")
                    if not text and isinstance(row.get("messages"), list):
                        text = "\n".join(m["content"] for m in row["messages"] if m.get("content"))

                    if text:
                        docs += 1
                        yield text
                        if docs % 250_000 == 0:
                            print(f"  Streamed {docs:,} documents...")
    print(f"Finished streaming {docs:,} total documents.")


def is_v2_model(model_path: Path) -> bool:
    if not model_path.exists():
        return False
    with model_path.open("r", encoding="utf-8") as f:
        return f.readline().strip() == "bpe_model v2"


def main():
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "data" / "ethiopic_bpe.model"
    vocab_size = 16381  # + 3 special tokens = 16,384 (2^14)

    tokenizer = Tokenizer()

    if is_v2_model(model_path):
        print(f"Loading existing v2 model from {model_path}...")
        tokenizer.load(model_path)
    else:
        t0 = time.perf_counter()
        corpora = [base_dir / "tigrinya-corpus", base_dir / "amharic-corpus"]
        print(f"Training Ge'ez BPE (vocab_size={vocab_size:,} + 3 specials = 16,384)...")

        tokenizer.train(iter_corpus_texts(corpora), vocab_size=vocab_size, min_freq=3)
        tokenizer.register_special_tokens({
            "<|endoftext|>": vocab_size,
            "<|im_start|>": vocab_size + 1,
            "<|im_end|>": vocab_size + 2,
        })
        tokenizer.save("ethiopic_bpe")
        print(f"Saved v2 model to {model_path} in {time.perf_counter() - t0:.1f}s.")

    # Verify lossless round-trips on Tigrigna, Amharic, numerals, emoji, and specials
    samples = [
        ("Tigrigna", "ሰላም ከመይ ኣለኻ? ደሓን ዲኻ? ኣብ ዝተፈላለያ ሃገራት ሰላማዊ ሰልፊ ኣካይዶም።"),
        ("Amharic", "ሰላም እንዴት ነህ? በኢትዮጵያና በኤርትራ የቴክኖሎጂ እድገት በፍጥነት እየጨመረ ነው።"),
        ("Numerals+Emoji", "ዓመተ ፳፻፲፱፡ ፩፪፫፬፭። ከመይ ኣለኻ? 🚀"),
        ("Mixed+Special", "Hello world! <|im_start|>ሰላም ዓለም።<|im_end|> <|endoftext|>"),
    ]
    for label, text in samples:
        ids = tokenizer.encode(text, allowed_special="all")
        assert tokenizer.decode(ids) == text, f"Round-trip failed for {label}"
        ratio = len(text.encode("utf-8")) / len(ids)
        print(f"[{label:<15}] {len(ids):>3} tokens | {ratio:.2f}x bytes/tok | PASS")


if __name__ == "__main__":
    main()
