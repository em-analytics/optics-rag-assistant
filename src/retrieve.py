"""Find the chunks most similar to a question (embedding search, optionally combined with keyword search)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
EMB_FILE = Path("data/processed/embeddings.npy")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE models work best when questions (not documents) start with this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
HYBRID = True  # Experiment 3: combine embedding search with BM25 keyword search
CANDIDATES = 50  # how many results from each method go into the fusion
RRF_K = 60  # standard constant for reciprocal rank fusion


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, keeping decimals like 3.26 together."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


class Retriever:
    def __init__(self) -> None:
        with CHUNKS_FILE.open(encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.embeddings = np.load(EMB_FILE)
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("chunks.jsonl and embeddings.npy don't match: run ingest.py, then embed.py")
        self.model = SentenceTransformer(MODEL_NAME)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, question: str, k: int = 5) -> list[dict]:
        q = self.model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
        dense_scores = self.embeddings @ q  # cosine similarity with every chunk
        dense_order = np.argsort(-dense_scores)
        if not HYBRID:
            return [{**self.chunks[i], "score": float(dense_scores[i])} for i in dense_order[:k]]

        # Reciprocal rank fusion: a chunk scores 1/(60 + rank) in each list it appears in
        keyword_order = np.argsort(-self.bm25.get_scores(tokenize(question)))
        fused: dict[int, float] = {}
        for order in (dense_order[:CANDIDATES], keyword_order[:CANDIDATES]):
            for rank, i in enumerate(order, start=1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**self.chunks[i], "score": round(fused[i], 4), "dense_score": float(dense_scores[i])} for i in top]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How does the SiPM dark count rate change with temperature?"
    retriever = Retriever()
    print(f"Question: {question}\n")
    for rank, hit in enumerate(retriever.search(question), start=1):
        print(f"{rank}. score={hit['score']:.3f}  {hit['source_file']}  page {hit['page']}")
        print("   " + hit["text"][:200] + "...\n")
    