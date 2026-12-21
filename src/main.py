from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from src.generate import RAGAssistant


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model, embeddings and API client once, at startup
    app.state.assistant = RAGAssistant()
    yield


app = FastAPI(title="Optics RAG Assistant", lifespan=lifespan)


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
    return Answer(**app.state.assistant.answer(q.question))