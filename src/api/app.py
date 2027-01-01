from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.cors import CORSMiddleware
from src.rag.rag_pipeline import (
    load_retrieval_system,
)

from src.recommendations.generator import (
    get_priority_issues,
    retrieve_complaint_evidence,
    generate_recommendation,
)

from src.orchestration.chat_graph import (
    RETRIEVAL_SYSTEM,
    SESSION_MEMORY,
    build_chat_graph,
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
)

STATIC_DIR = (
    BASE_DIR
    / "static"
)


# --------------------------------------------------
# Shared retrieval system
# --------------------------------------------------

retrieval_system = {}

chat_graph = (
    build_chat_graph()
)


# --------------------------------------------------
# Application startup / shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(
    app: FastAPI,
):

    print(
        "Loading Customer Intelligence system..."
    )


    (
        index,
        metadata,
        embedding_model,
    ) = load_retrieval_system()


    # FastAPI endpoints
    retrieval_system[
        "index"
    ] = index

    retrieval_system[
        "metadata"
    ] = metadata

    retrieval_system[
        "embedding_model"
    ] = embedding_model


    # LangGraph nodes use the exact
    # same loaded objects.
    RETRIEVAL_SYSTEM[
        "index"
    ] = index

    RETRIEVAL_SYSTEM[
        "metadata"
    ] = metadata

    RETRIEVAL_SYSTEM[
        "embedding_model"
    ] = embedding_model


    print(
        "Customer Intelligence system ready."
    )


    yield


    retrieval_system.clear()

    RETRIEVAL_SYSTEM.clear()

    SESSION_MEMORY.clear()


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title=(
        "AI Customer Intelligence Platform"
    ),

    version="1.0.0",

    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "https://simransharma2140.github.io",
    ],

    allow_credentials=False,

    allow_methods=[
        "GET",
        "POST",
        "OPTIONS",
    ],

    allow_headers=[
        "Content-Type",
    ],
)
app.mount(
    "/static",

    StaticFiles(
        directory=STATIC_DIR
    ),

    name="static",
)


# --------------------------------------------------
# API models
# --------------------------------------------------

class ChatRequest(
    BaseModel
):
    message: str
    session_id: str


class Source(
    BaseModel
):
    review_id: str
    similarity_score: float
    rating: float


class ChatResponse(
    BaseModel
):
    answer: str
    sources: list[Source]


class RecommendationResponse(
    BaseModel
):
    topic: str
    trend: str
    complaint_count: int
    complaint_rate: float
    growth_rate: float
    rate_change: float
    recommendation: str
    evidence_ids: list[str]


# --------------------------------------------------
# Health
# --------------------------------------------------

@app.get(
    "/health"
)
def health():

    return {
        "status":
            "healthy",

        "reviews_indexed":
            retrieval_system[
                "index"
            ].ntotal,

        "orchestration":
            "LangGraph",

        "active_sessions":
            len(
                SESSION_MEMORY
            ),
    }


# --------------------------------------------------
# LangGraph chatbot
# --------------------------------------------------

@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(
    request: ChatRequest,
):

    result = (
        chat_graph.invoke(
            {
                "user_query":
                    request.message,

                "session_id":
                    request.session_id,
            }
        )
    )


    sources = []


    for source in (
        result.get(
            "sources",
            [],
        )
    ):

        sources.append(
            Source(

                review_id=
                    source[
                        "review_id"
                    ],

                similarity_score=
                    float(
                        source[
                            "similarity_score"
                        ]
                    ),

                rating=
                    float(
                        source[
                            "rating"
                        ]
                    ),
            )
        )


    return ChatResponse(
        answer=
            result[
                "answer"
            ],

        sources=
            sources,
    )


# --------------------------------------------------
# Direct recommendation API
#
# Useful for testing and external API access.
# --------------------------------------------------

@app.get(
    "/recommendations",

    response_model=list[
        RecommendationResponse
    ],
)
def recommendations():

    priority_issues = (
        get_priority_issues(
            max_issues=2
        )
    )


    output = []


    for _, trend in (
        priority_issues.iterrows()
    ):

        evidence = (
            retrieve_complaint_evidence(

                trend[
                    "topic"
                ],

                retrieval_system[
                    "index"
                ],

                retrieval_system[
                    "metadata"
                ],

                retrieval_system[
                    "embedding_model"
                ],
            )
        )


        recommendation = (
            generate_recommendation(
                trend,
                evidence,
            )
        )


        output.append(
            RecommendationResponse(

                topic=
                    str(
                        trend[
                            "topic"
                        ]
                    ),

                trend=
                    str(
                        trend[
                            "trend"
                        ]
                    ),

                complaint_count=
                    int(
                        trend[
                            "complaint_count"
                        ]
                    ),

                complaint_rate=
                    float(
                        trend[
                            "complaint_rate"
                        ]
                    ),

                growth_rate=
                    float(
                        trend[
                            "growth_rate"
                        ]
                    ),

                rate_change=
                    float(
                        trend[
                            "rate_change"
                        ]
                    ),

                recommendation=
                    recommendation,

                evidence_ids=(
                    evidence[
                        "review_id"
                    ]
                    .astype(str)
                    .tolist()
                ),
            )
        )


    return output


# --------------------------------------------------
# Browser application
# --------------------------------------------------

@app.get("/")
def home():

    return FileResponse(
        STATIC_DIR
        / "index.html"
    )