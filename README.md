# ⚡ Ge'ez-Optimized BPE Tokenizer (`v2.0`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Core Dependencies](https://img.shields.io/badge/core%20dependencies-0%20external-brightgreen.svg)](requirements.txt)
[![Vocab: 16,384 (2^14)](https://img.shields.io/badge/vocab-16%2C384%20tokens-orange.svg)](data/ethiopic_bpe.model)
[![Benchmark: 84.6% Savings vs GPT-4](https://img.shields.io/badge/token%20savings-84.6%25%20vs%20GPT--4-success.svg)](benchmark.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A zero-dependency, pure-Python **Byte-Pair Encoding (BPE) engine** engineered from first principles for **Amharic and Tigrigna (Ge'ez script)**—built to eliminate the frontier-LLM **"Token Tax"** and serve as the tokenizer backbone for a custom Transformer.

Trained on **4.9 GiB** of balanced Ge'ez text (**2.3 GiB Tigrigna + 2.6 GiB Amharic**) on a 4-core laptop (`i5-8350U`, 14 GiB RAM), achieving **6.47x fewer tokens (84.6% savings)** than OpenAI's `cl100k_base` (100k vocab) using only **16,384 tokens ($2^{14}$)**.

---

## 1. First-Principles Engineering: Why `v2.0` Was Built This Way

### Problem A — Why Raw Byte-Level BPE (`v1`) Breaks on Ge'ez
Every Ge'ez fidäl (`U+1200..U+137F`) encodes to **3 UTF-8 bytes** (`0xe1`, `0x88–0x8d`, `0x80–0xbf`). Starting BPE from raw bytes `0..255` fails for two reasons:
1. **Prefix Collision:** Because `0xe1 0x88` is shared across dozens of unrelated letters (`ሀ`, `ለ`, `ሐ`...), raw byte counting merges broken 2-byte UTF-8 fragments (`b'\xe1\x88'`) and even fuses a full character with the partial byte prefix of the next letter.
2. **Budget Waste:** Assembling ~358 Ge'ez characters from 3 bytes burns **~716 merges** before learning a single morpheme.

**The `v2` Solution — Hybrid Atomic Fidäls + Byte Fallback:**
- Keep `0..255` in `self.vocabs` for **100% lossless UTF-8 fallback** (emojis, rare Unicode).
- Pre-seed **`256..613`** (`358` tokens) with atomic Ge'ez code points `0x1200..0x137C` (skipping unassigned `Cn` holes) + an $O(1)$ `ch_to_id` table (`ASCII 0..127` + Ge'ez).
- **Result:** `base_vocab_size = 614`. Merge #1 immediately learns real prefixes (`' እ'`, `' የ'`, `' ኣ'`, `' በ'`), and Merge #13 already learns full words (`' ኣብ'`).

### Problem B — Why Scaling to 4.9 GiB Crashes Standard Python BPE
1. **Memory & Scan Wall ($O(M \cdot N)$):** Storing 5 GB of token lists in Python (`36 bytes/int`) blows past 14 GiB RAM.
   - **Fix — Streaming Zipf Collapse:** Stream `.jsonl` documents in constant RAM via regex (`SPLIT_PATTERN`), count unique word chunks in `raw_counts`, drop rare noise (`min_freq=3`), convert once to integer word lists, and `del raw_counts`.
2. **Merge Loop Wall ($O(M \cdot |D|)$):** Recomputing `get_stats` and scanning all $|D|$ unique words on every merge costs tens of billions of ops for `15,767` merges.
   - **Fix — Inverted Pair Index + Lazy Max-Heap:** Maintain `pair_words[pair] -> set[w_id]` and a `heapq` max-heap (`(-count, pair)`). Each merge touches **only the few words containing the winning pair** and validates popped heap roots against live `pair_counts` in $O(1)$.

```mermaid
flowchart LR
    RAW["4.9 GiB JSONL Stream (Tigrigna + Amharic)"] --> REG["Script-Aware Regex (patterns.py)"]
    REG --> ZIPF["raw_counts -> filter min_freq=3 -> words and freqs"]
    ZIPF --> IDX["Build pair_counts + pair_words (set of w_id) + Max-Heap"]
    IDX --> POP["Pop Top Valid Pair (O log P)"]
    POP --> UPD["Mutate Only Affected Words via pair_words"]
    UPD --> DIRTY["Update Changed Neighbor Counts & Push to Heap"]
    DIRTY --> POP
    DIRTY --> SAVE["Save bpe_model v2 (16,384 tokens)"]
```

### How `v2` Encoding & Injection Safety Work

```mermaid
flowchart TD
    IN["Input String"] --> SPEC{"allowed_special"}
    SPEC -->|"None (Untrusted)"| REGEX["SPLIT_PATTERN Chunks"]
    SPEC -->|"All (Trusted)"| SPLIT["Isolate Special Tokens (endoftext, im_start, im_end)"]
    SPLIT --> REGEX
    REGEX --> BASE["_text_to_base_ids: O(1) ch_to_id (ASCII + Ge'ez) or UTF-8 Byte Fallback"]
    BASE --> MERGE["Apply Learned Merges in Rank Order -> Token IDs [0..16383]"]
```

---

## 2. Live Benchmark: Ge'ez BPE `v2` vs. OpenAI GPT-4 (`cl100k_base`)

Measured live via [`benchmark.py`](benchmark.py) across balanced Amharic, Tigrigna, and English reference text:

| Domain | Bytes | Words | Ours (`16k`) | GPT-4 (`100k`) | Ours `B/Tok` | Token Tax |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amharic News & Economy | 198 | 13 | **17** | 185 | **11.65x** | **10.88x** |
| Tigrigna Everyday | 90 | 10 | **15** | 80 | **6.00x** | **5.33x** |
| Amharic Everyday / Tech | 151 | 13 | **21** | 139 | **7.19x** | **6.62x** |
| Tigrigna News | 128 | 9 | **11** | 120 | **11.64x** | **10.91x** |
| Amharic Legal / Formal | 152 | 12 | **17** | 138 | **8.94x** | **8.12x** |
| Tigrigna Literature | 177 | 16 | **25** | 162 | **7.08x** | **6.48x** |
| Tigrigna Science & Tech | 203 | 17 | **27** | 186 | **7.52x** | **6.89x** |
| Tigrigna Legal / Formal | 135 | 13 | **16** | 122 | **8.44x** | **7.62x** |
| Tigrigna Discourse | 249 | 25 | **32** | 224 | **7.78x** | **7.00x** |
| English Reference | 77 | 9 | 30 | 10 | 2.57x | 0.33x |
| **Total / Aggregate** | **1,560** | **137** | **211** | **1,366** | **7.39x** | **6.47x (84.6% savings)** |

- **Fertility Rate:** **`1.54 tokens/word`** vs. GPT-4's **`9.97 tokens/word`**.
- **Transformer Efficiency:** `16,384` (`2^14`) vocab aligns cleanly with tensor tiles and cuts `lm_head` softmax memory in half vs `32k`, while eliminating `84.6%` of sequence-length waste.

---

## 3. Quick Start & Usage

```bash
git clone https://github.com/johnseife2602-source/BPE-Tokenizer.git
cd BPE-Tokenizer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt  # Optional: only needed for benchmark.py & download_data.py
```

```python
from pathlib import Path
from tokenizer import Tokenizer

tok = Tokenizer()
tok.load(Path("data/ethiopic_bpe.model"))

text = "ሰላም ከመይ ኣለኻ? ሰላም እንዴት ነህ? 🚀"
ids = tok.encode(text)               # 100% lossless (fidäls + UTF-8 fallback)
assert tok.decode(ids) == text

# Special tokens stay neutral unless explicitly enabled
safe = tok.encode("<|endoftext|>", allowed_special=None)     # Literal text
ctrl = tok.encode("<|endoftext|>", allowed_special="all")    # Special ID 16381
```

**Verify / Benchmark / Retrain:**
```bash
python main.py       # Loads v2 model & runs round-trip checks (trains if missing)
python benchmark.py  # Live comparison vs GPT-4 cl100k_base
```

---

## 4. Datasets & Self-Contained `v2` Serialization

- **Training Corpora (4.9 GiB, excluded via `.gitignore`):**
  - **Tigrigna (`2.3 GiB`):** [`Ha-Te-21/tigrinya-corpus`](https://huggingface.co/datasets/Ha-Te-21/tigrinya-corpus) (deduplicated, `text` + `messages` schemas).
  - **Amharic (`2.6 GiB`):** [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`amh_Ethi` split, 428k docs).
  - Run [`download_data.py`](download_data.py) only if retraining from scratch; the compiled `v2` model is ready to use in [`data/ethiopic_bpe.model`](data/ethiopic_bpe.model).
- **`bpe_model v2` Format:** Stores header (`bpe_model v2`), special tokens (`16381..16383`), the `358` hex-encoded base Ge'ez tokens (`256..613`), and chronological `p0 p1` merges—making `load()` 100% deterministic without hardcoding character tables.

---

## 5. Project Structure

```text
BPE-Tokenizer/
├── data/
│   ├── ethiopic_bpe.model   # Serialized v2 model (16,384 tokens)
│   └── ethiopic_bpe.vocab   # Human-readable token dictionary
├── patterns.py              # Script-aware Ethiopic + GPT-4 regex
├── tokenizer.py             # Core engine (atomic fidäls, inverted index + lazy heap)
├── main.py                  # Constant-RAM streaming trainer & round-trip suite
├── benchmark.py             # Live Ge'ez Token Tax benchmark vs GPT-4
├── download_data.py         # Tigrigna snapshot + FineWeb-2 Amharic streamer
└── requirements.txt         # Optional dependencies (core engine = stdlib only)
```

---

## License & Author

Licensed under the [MIT License](LICENSE).  
Built by **Yohans Seife** ([@johnseife2602-source](https://github.com/johnseife2602-source)) as **Project 6** (after [`tensor-engine-autograd`](https://github.com/johnseife2602-source/tensor-engine-autograd) and [`vector-retrieval-engine`](https://github.com/johnseife2602-source/vector-retrieval-engine))—building the custom tokenizer foundation for **Project 7: Generative Transformer from Scratch**.
