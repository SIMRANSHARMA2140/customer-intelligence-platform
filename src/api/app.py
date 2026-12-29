from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.rag.rag_pipeline import (
    load_retrieval_system,
    ask,
)


BASE_DIR = Path(__file__).resolve().parent

STATIC_DIR = BASE_DIR / "static"


retrieval_system = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    print(
        "Loading Customer Intelligence system..."
    )

    index, metadata, embedding_model = (
        load_retrieval_system()
    )

    retrieval_system["index"] = index
    retrieval_system["metadata"] = metadata
    retrieval_system["embedding_model"] = (
        embedding_model
    )

    print("Customer Intelligence system ready.")

    yield

    retrieval_system.clear()


app = FastAPI(
    title="AI Customer Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


class ChatRequest(BaseModel):
    message: str


class Source(BaseModel):
    review_id: str
    similarity_score: float
    rating: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "reviews_indexed":
            retrieval_system[
                "index"
            ].ntotal,
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(request: ChatRequest):

    answer, evidence = ask(
        request.message,
        retrieval_system["index"],
        retrieval_system["metadata"],
        retrieval_system[
            "embedding_model"
        ],
        top_k=5,
    )

    sources = []

    for _, row in evidence.iterrows():

        sources.append(
            Source(
                review_id=str(
                    row["review_id"]
                ),
                similarity_score=float(
                    row["similarity_score"]
                ),
                rating=float(
                    row["rating"]
                ),
            )
        )

    return ChatResponse(
        answer=answer,
        sources=sources,
    )


@app.get("/")
def home():

    return FileResponse(
        STATIC_DIR / "index.html"
    )