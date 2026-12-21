"""Load PDFs from data/raw, split each page into chunks, save to data/processed/chunks.jsonl."""
import json
import re
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/chunks.jsonl")
CHUNK_SIZE = 1000  # characters per chunk
OVERLAP = 200  # characters shared between neighbouring chunks
SKIP_REFERENCES = True  # Experiment 1: drop chunks that are bibliography entries
REFERENCE_DENSITY = 5  # citation patterns per 1000 characters above which a chunk counts as references

# Patterns typical of reference lists, rare in normal prose
REFERENCE_PATTERNS = [
    r"\b[A-Z]\.(?:\s?-?[A-Z]\.)*\s[A-Z][a-zA-Z\-]+",  # initials then surname: "B.I. Afinogenov"
    r"\b[A-Z][a-z]+,\s[A-Z]\.(?:\s?[A-Z]\.)*",  # surname, initials: "Scuri, G."
    r"\b[A-Z][a-z]+ [A-Z]{1,2},",  # surname INITIALS: "Chen H,"
    r"doi|https?://",  # DOIs and links
    r"\bet al\.",  # "et al."
]


def clean(text: str) -> str:
    """Rejoin words hyphenated at line ends and collapse whitespace."""
    text = text.replace("-\n", "")
    return " ".join(text.split())


def is_reference_chunk(text: str) -> bool:
    """True if the chunk looks like part of a bibliography."""
    hits = sum(len(re.findall(p, text)) for p in REFERENCE_PATTERNS)
    return 1000 * hits / max(len(text), 1) >= REFERENCE_DENSITY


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
    skipped = 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
            doc = pymupdf.open(pdf_path)
            file_chunks = 0
            for page_number, page in enumerate(doc, start=1):
                text = clean(page.get_text())
                for i, chunk in enumerate(split_into_chunks(text)):
                    if SKIP_REFERENCES and is_reference_chunk(chunk):
                        skipped += 1
                        continue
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
    print(f"Total: {total} chunks saved to {OUT_FILE} ({skipped} reference-list chunks skipped)")


if __name__ == "__main__":
    main()