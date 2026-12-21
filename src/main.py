from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Optics RAG Assistant")


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    question: str
    answer: str
    sources: list[str]


@app.get("/")
def home():
    return {"message": "Optics RAG Assistant is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(q: Question):
    # Placeholder: the RAG pipeline will go here in Week 2
    return Answer(
        question=q.question,
        answer="RAG pipeline not built yet.",
        sources=[],
    )