"""Run every test question through the RAG system and score it.

Retrieval: did the correct (file, page) appear in the top-k chunks?  -> hit@1, hit@k, MRR
Answers:   unanswerable questions must be refused; answerable ones are graded
           against your reference answer by Claude (CORRECT / PARTIAL / INCORRECT).
"""
import csv
import re
from datetime import datetime
from pathlib import Path

from src.generate import MODEL, RAGAssistant, response_text

QUESTIONS_FILE = Path("eval/test_questions.csv")
RESULTS_DIR = Path("eval/results")
K = 10
REFUSAL = "not in the documents"

JUDGE_PROMPT = """You grade answers from a question-answering system against a reference answer written by an expert.
Reply with exactly one word: CORRECT, PARTIAL or INCORRECT.
CORRECT: contains the key facts of the reference and does not contradict it (extra correct detail is fine).
PARTIAL: contains some key facts but misses or blurs others.
INCORRECT: wrong, contradicts the reference, or says the information is not available."""


def parse_pages(text: str) -> set[int]:
    """'3' -> {3};  '3-4' -> {3, 4};  '1, 2' -> {1, 2}."""
    pages = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if "-" in part:
            a, b = part.split("-", 1)
            if a.isdigit() and b.isdigit():
                pages.update(range(int(a), int(b) + 1))
        elif part.isdigit():
            pages.add(int(part))
    return pages


def gold_locations(row: dict) -> set[tuple[str, int]]:
    """(file, page) pairs that contain the answer. Files and page groups are separated by ';'."""
    files = [f.strip() for f in row["source_file"].split(";") if f.strip()]
    page_groups = [g for g in row["source_page"].split(";") if g.strip()]
    if not files:
        return set()
    if len(files) == len(page_groups):  # pair them in order
        return {(f, p) for f, g in zip(files, page_groups) for p in parse_pages(g)}
    pages = set().union(*(parse_pages(g) for g in page_groups)) if page_groups else set()
    return {(f, p) for f in files for p in pages}


def first_hit_rank(hits: list[dict], gold: set[tuple[str, int]]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if (hit["source_file"], hit["page"]) in gold:
            return rank
    return None


def judge(assistant: RAGAssistant, question: str, reference: str, answer: str) -> str:
    message = assistant.client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=JUDGE_PROMPT,
        messages=[{"role": "user", "content": f"Question: {question}\n\nReference answer: {reference}\n\nSystem answer: {answer}"}],
    )
    verdict = response_text(message).upper()
    for label in ("INCORRECT", "PARTIAL", "CORRECT"):  # INCORRECT first: it contains 'CORRECT'
        if label in verdict:
            return label
    return "UNKNOWN"


def main() -> None:
    with QUESTIONS_FILE.open(encoding="utf-8-sig", newline="") as f:  # utf-8-sig handles Excel's CSV files
        questions = list(csv.DictReader(f))
    assistant = RAGAssistant(k=K)
    rows = []
    for q in questions:
        is_unanswerable = q["question_type"].strip().lower().startswith("unanswerable")
        hits = assistant.retriever.search(q["question"], k=K)
        result = assistant.answer(q["question"])
        refused = result["answer"].strip().lower().startswith(REFUSAL)
        gold = gold_locations(q)
        rank = first_hit_rank(hits, gold) if gold and not is_unanswerable else None
        if is_unanswerable:
            verdict = "CORRECT" if refused else "INCORRECT"
        elif refused:
            verdict = "INCORRECT"  # refused a question the documents can answer
        else:
            verdict = judge(assistant, q["question"], q["reference_answer"], result["answer"])
        rows.append({
            "id": q["id"],
            "question_type": q["question_type"],
            "top_score": round(hits[0]["score"], 3),
            "hit_rank": rank if rank else "",
            "refused": refused,
            "verdict": verdict,
            "question": q["question"],
            "answer": result["answer"],
            "retrieved": " | ".join(f"{h['source_file']} p{h['page']}" for h in hits),
        })
        print(f"{q['id']:>5}  {q['question_type']:<13} hit@{rank if rank else '-':<2}  {verdict}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"results_{datetime.now():%Y%m%d_%H%M}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    answerable = [r for r in rows if not r["question_type"].lower().startswith("unanswerable")]
    with_gold = [r for r in answerable if gold_locations(next(q for q in questions if q["id"] == r["id"]))]
    unanswerable = [r for r in rows if r not in answerable]
    ranks = [r["hit_rank"] for r in with_gold]
    n = len(with_gold) or 1

    print(f"\nRetrieval ({len(with_gold)} answerable questions with a source page)")
    print(f"  hit@1: {sum(1 for x in ranks if x == 1) / n:.0%}")
    print(f"  hit@5: {sum(1 for x in ranks if x and x <= 5) / n:.0%}")
    print(f"  hit@{K}: {sum(1 for x in ranks if x) / n:.0%}")
    print(f"  MRR:   {sum(1 / x for x in ranks if x) / n:.2f}")
    print(f"\nAnswers ({len(answerable)} answerable)")
    for label in ("CORRECT", "PARTIAL", "INCORRECT"):
        count = sum(1 for r in answerable if r["verdict"] == label)
        print(f"  {label:<9} {count}/{len(answerable)}")
    print(f"  wrongly refused: {sum(1 for r in answerable if r['refused'])}")
    print(f"\nUnanswerable ({len(unanswerable)}): correctly refused {sum(1 for r in unanswerable if r['refused'])}/{len(unanswerable)}")
    print(f"\nDetails saved to {out}")


if __name__ == "__main__":
    main()