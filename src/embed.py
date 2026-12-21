"""Turn every chunk into an embedding vector and save them to data/processed/embeddings.npy."""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
EMB_FILE = Path("data/processed/embeddings.npy")
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    print(f"Loaded {len(texts)} chunks. Loading model {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,  # unit length, so a dot product = cosine similarity
        show_progress_bar=True,
    )
    np.save(EMB_FILE, embeddings.astype(np.float32))
    print(f"Saved embeddings with shape {embeddings.shape} to {EMB_FILE}")


if __name__ == "__main__":
    main()