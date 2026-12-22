# Optics RAG Assistant

A retrieval-augmented generation (RAG) system that answers questions about optics, photonics and light-emitting devices from a corpus of 14 openly licensed research papers, with citations to the exact file and page. It comes with an expert-written evaluation set and a series of measured experiments.

![Optics RAG Assistant web interface](docs/screenshot.png)

## Highlights

- **End-to-end RAG pipeline:** PDF ingestion → chunking → embeddings → hybrid retrieval (embeddings + BM25) → answer generation with Claude → FastAPI endpoint.
- **Grounded answers:** every claim cites a numbered excerpt traced to a file and page. When the documents don't contain the answer, the system replies "Not in the documents" instead of guessing.
- **Expert-validated evaluation set:** 25 questions (factual, conceptual, equation, multi-hop, unanswerable), each checked against the source PDF by a physicist.
- **Measured improvements:** three experiments took correct answers from **15/22 to 20/22**, with zero wrong refusals and all unanswerable questions correctly refused.
- **Licensed data only:** every document is CC BY 4.0, with license verification recorded in [`data/sources.md`](data/sources.md).

## Architecture

```mermaid
flowchart LR
    A[14 CC BY papers<br/>PDF] --> B[ingest.py<br/>extract text, chunk,<br/>drop reference lists]
    B --> C[(2,335 chunks<br/>with file + page)]
    C --> D[embed.py<br/>BGE-small embeddings]
    D --> E[(embeddings.npy)]
    Q[Question] --> F[retrieve.py<br/>hybrid search:<br/>embeddings + BM25, RRF]
    C --> F
    E --> F
    F --> G[generate.py<br/>Claude answers from<br/>top 10 excerpts, with citations]
    G --> H[FastAPI /ask<br/>answer + sources]
```

| Stage | Implementation |
|---|---|
| Ingestion | PyMuPDF text extraction; 1,000-character chunks with 200-character overlap, kept within page boundaries so citations stay page-accurate |
| Cleaning | Heuristic filter that removes bibliography chunks (validated: 96% of reference chunks caught, 0.6% of content chunks wrongly removed) |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions), run locally |
| Retrieval | Hybrid: cosine similarity + BM25 keyword search, merged with reciprocal rank fusion; top 10 chunks |
| Generation | Claude (`claude-sonnet-5-5`) with a system prompt that restricts answers to the excerpts and requires numbered citations |
| API | FastAPI: `GET /` (web page), `GET /health`, `POST /ask` returning `{question, answer, sources}` |

## Results

Evaluated on 25 questions: 22 answerable (8 factual, 7 conceptual, 4 equation, 3 multi-hop) and 3 unanswerable.

- **Retrieval** is scored at page level: did the page containing the answer appear at rank 1 (hit@1), in the top 5, or in the top 10?
- **Answers** are graded against the expert reference answer as CORRECT, PARTIAL or INCORRECT by Claude used as a judge, with verdicts spot-checked by hand.

| Run | Change | hit@1 | hit@5 | hit@10 | Correct | Partial | Incorrect | Wrongly refused | Unanswerable refused |
|---|---|---|---|---|---|---|---|---|---|
| Baseline* | Embedding search, top 5 | 82% | 86% | – | 16 | 2 | 4 | 3 | 3/3 |
| Exp 1* | Remove reference-list chunks | 82% | 86% | – | 16 | 3 | 3 | 2 | 3/3 |
| Exp 1, re-run | Same as Exp 1, corrected test labels | 82% | 86% | – | 15 | 4 | 3 | 2 | 3/3 |
| **Exp 2** | Retrieve top 10 instead of 5 | 82% | 86% | 91% | **20** | 0 | 2 | **0** | 3/3 |
| **Exp 3** | Hybrid search (embeddings + BM25) | 64% | 91% | **100%** | **20** | 1 | 1 | **0** | 3/3 |

\* Run before two test-set labels were corrected (see Findings).

Identical runs differ by about ±1 question, because LLM outputs vary from run to run. Smaller differences than that are not treated as meaningful.

## Findings

**1. Reference lists were 22% of the corpus and polluted retrieval.** 641 of 2,976 chunks were bibliography entries. Their titles match question keywords, but they contain no answers. For one multi-hop question, all five retrieved chunks were reference entries. Removing them fixed that question with no regressions. The filter was validated against six papers with clear "References" headings, which served as labeled data.

**2. Multi-hop questions need more context.** With 5 chunks, a single paper often filled every slot, so the second fact never reached the model. Retrieving 10 chunks made all three multi-hop questions correct, raised correct answers from 15 to 20, and eliminated wrong refusals. More context did not cause any made-up answers on unanswerable questions.

**3. Hybrid search trades ranking precision for recall.** Adding BM25 keyword search found the answer page for every question (hit@10 100%) and fixed a numbers-heavy question that embedding search missed. It also lowered hit@1 from 82% to 64%, because keyword matches push in chunks that share words without being the best answer. Since the model reads all 10 chunks, answer accuracy was unaffected, so the higher recall was kept.

**4. Page-level retrieval scores overstate chunk-level success.** In one case the correct page was ranked first, but the retrieved chunk on that page did not contain the answer. Page-level metrics are a useful proxy, not ground truth.

**5. The evaluation set needed debugging too.** Spreadsheet software corrupted Greek letters and subscripts (η, θ, WSe₂) in two reference answers, and one question had its file/page labels paired the wrong way round. Both issues were found by inspecting individual failures, not the summary scores.

**6. The model fails safely.** In every failed case, Claude either refused or said which part of the question the excerpts did not cover. No answer contained an unsupported claim.

## Limitations and future work

- **Chunk boundaries:** one remaining failure (material costs in $/g) comes from the answer sitting in a chunk that is never retrieved, even though its page is. Next to try: smaller chunks, or a cross-encoder re-ranker.
- **Equations in PDFs:** plain-text extraction scrambles some equations. One question failed because the model, correctly, refused to interpret a garbled formula. Next to try: a layout-aware PDF-to-Markdown parser.
- **Ranking precision:** a re-ranking step could restore hit@1 while keeping hybrid search's recall.
- **Evaluation size:** 25 questions show clear trends but are too few for fine-grained comparisons. Plan: extend to 50–100 questions covering all 14 papers.
- **LLM-as-judge:** the same model family generates and grades answers, which can be lenient. Verdicts were spot-checked by hand; a larger human-graded sample would strengthen the results.

## Project structure

```
optics-rag-assistant/
├── src/
│   ├── ingest.py      # PDF → chunks (with reference-list filter)
│   ├── embed.py       # chunks → embeddings
│   ├── retrieve.py    # hybrid retrieval (embeddings + BM25, RRF)
│   ├── generate.py    # answers with citations via Claude
│   ├── evaluate.py    # runs the test set and reports metrics
│   ├── main.py        # FastAPI app
│   └── check_api.py   # verifies the API key works
├── eval/
│   ├── test_questions.csv   # 25 expert-validated questions
│   └── results/             # one CSV per evaluation run
├── data/
│   ├── sources.md     # every document with authors, link and license
│   ├── raw/           # PDFs (not committed)
│   └── processed/     # chunks and embeddings (not committed)
├── Dockerfile
└── requirements.txt
```

## How to run

Requirements: Python 3.11 and an Anthropic API key.

```bash
# 1. Set up the environment
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Add your API key (this file is git-ignored)
echo "ANTHROPIC_API_KEY=your-key-here" > .env

# 3. Download the papers listed in data/sources.md into data/raw/

# 4. Build the index
python src/ingest.py
python src/embed.py

# 5. Ask a question
python -m src.generate "How does the SiPM dark count rate change with temperature?"

# 6. Run the evaluation
python -m src.evaluate
```

### Run the web app

Start the server from the project folder:

```bash
uvicorn src.main:app --reload
```

When the terminal shows `Application startup complete`, open:

- http://127.0.0.1:8000 for the web page
- http://127.0.0.1:8000/docs for the interactive API docs

The page is only available while the server is running. If the browser says "This site can't be reached", start the server again. Press `Ctrl+C` in the terminal to stop it.

### Run with Docker

Build the index first (steps 1–4 above), then:

```bash
docker build -t optics-rag-assistant .
docker run -p 8000:8000 --env-file .env \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  optics-rag-assistant
```

Open http://127.0.0.1:8000/docs. The API key is passed in at runtime and never built into the image; the processed data is mounted read-only.

## Data and licensing

The corpus is 14 arXiv papers, each verified as **CC BY 4.0** on its arXiv page. Full attribution (authors, titles, links) is in [`data/sources.md`](data/sources.md). The PDFs and processed text are not redistributed in this repository; they can be downloaded from the links listed there.

## Tech stack

Python · PyMuPDF · sentence-transformers (BGE) · rank-bm25 · NumPy · Anthropic API (Claude) · FastAPI · Docker · Git/GitHub
