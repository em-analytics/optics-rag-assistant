"""Answer a question with retrieved chunks and Claude, citing sources."""
import sys

import anthropic
from dotenv import load_dotenv

from src.retrieve import Retriever

MODEL = "claude-sonnet-5-5"
SYSTEM_PROMPT = """You answer questions about optics, photonics and light-emitting devices.
Use ONLY the numbered excerpts provided. Do not use outside knowledge.
Cite every excerpt you use with its number in square brackets, like [1] or [2][3].
If the excerpts do not contain the answer, reply exactly: Not in the documents.
Keep answers to a few sentences."""


def response_text(message) -> str:
    """Join the text parts of a Claude response (skipping any 'thinking' parts)."""
    return "".join(block.text for block in message.content if block.type == "text").strip()


class RAGAssistant:
    def __init__(self, k: int = 10) -> None:
        load_dotenv()  # reads ANTHROPIC_API_KEY from .env
        self.retriever = Retriever()
        self.client = anthropic.Anthropic()
        self.k = k

    def answer(self, question: str) -> dict:
        hits = self.retriever.search(question, k=self.k)
        excerpts = "\n\n".join(
            f"[{i}] ({hit['source_file']}, page {hit['page']})\n{hit['text']}"
            for i, hit in enumerate(hits, start=1)
        )
        message = self.client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"}],
        )
        sources = [f"[{i}] {hit['source_file']}, page {hit['page']}" for i, hit in enumerate(hits, start=1)]
        return {"question": question, "answer": response_text(message), "sources": sources}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How does the SiPM dark count rate change with temperature?"
    result = RAGAssistant().answer(question)
    print(f"Question: {result['question']}\n")
    print(f"Answer: {result['answer']}\n")
    print("Sources:")
    for source in result["sources"]:
        print(f"  {source}")