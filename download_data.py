import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

if not Path("./tigrinya-corpus").exists():
    print("Starting download... This may take a few minutes for 2.6 GB.")
    snapshot_download(
        repo_id="Ha-Te-21/tigrinya-corpus",
        repo_type="dataset",
        local_dir="./tigrinya-corpus",
    )
    print("Download complete! Look inside the './tigrinya-corpus' folder.")

print("Streaming FineWeb-2 Amharic (~2.5 GB) into './amharic-corpus'...")
Path("./amharic-corpus").mkdir(exist_ok=True)
ds = load_dataset("HuggingFaceFW/fineweb-2", name="amh_Ethi", split="train", streaming=True)

with open("./amharic-corpus/fineweb2_amharic.jsonl", "w", encoding="utf-8") as f:
    for i, row in enumerate(ds, 1):
        text = row.get("text", "")
        if text:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        if i % 25_000 == 0:
            print(f"Downloaded {i:,} Amharic docs...")

print("Amharic download complete!")
