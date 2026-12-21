"""Find the chunks most similar to a question."""
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
EMB_FILE = Path("data/processed/embeddings.npy")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE models work best when questions (not documents) start with this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self) -> None:
        with CHUNKS_FILE.open(encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.embeddings = np.load(EMB_FILE)
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("chunks.jsonl and embeddings.npy don't match: run ingest.py, then embed.py")
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, question: str, k: int = 5) -> list[dict]:
        q = self.model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
        scores = self.embeddings @ q  # cosine similarity with every chunk
        top = np.argsort(-scores)[:k]  # indices of the k highest scores
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How does the SiPM dark count rate change with temperature?"
    retriever = Retriever()
    print(f"Question: {question}\n")
    for rank, hit in enumerate(retriever.search(question), start=1):
        print(f"{rank}. score={hit['score']:.3f}  {hit['source_file']}  page {hit['page']}")
        print("   " + hit["text"][:200] + "...\n")