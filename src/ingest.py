"""Load PDFs from data/raw, split each page into chunks, save to data/processed/chunks.jsonl."""
import json
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/chunks.jsonl")
CHUNK_SIZE = 1000  # characters per chunk
OVERLAP = 200  # characters shared between neighbouring chunks


def clean(text: str) -> str:
    """Rejoin words hyphenated at line ends and collapse whitespace."""
    text = text.replace("-\n", "")
    return " ".join(text.split())


def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into pieces of about `size` characters, overlapping by `overlap`."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)  # avoid cutting a word in half
            if space > start:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def main() -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
            doc = pymupdf.open(pdf_path)
            file_chunks = 0
            for page_number, page in enumerate(doc, start=1):
                text = clean(page.get_text())
                for i, chunk in enumerate(split_into_chunks(text)):
                    record = {
                        "chunk_id": f"{pdf_path.stem}_p{page_number}_c{i}",
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "text": chunk,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file_chunks += 1
            print(f"{pdf_path.name}: {len(doc)} pages, {file_chunks} chunks")
            total += file_chunks
    print(f"Total: {total} chunks saved to {OUT_FILE}")


if __name__ == "__main__":
    main()