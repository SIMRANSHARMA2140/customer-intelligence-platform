from typing import Literal, TypedDict

import pandas as pd

from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from src.rag.rag_pipeline import (
    client,
    LLM_MODEL,
    ask,
)

from src.recommendations.generator import (
    get_priority_issues,
    retrieve_complaint_evidence,
    generate_recommendation,
)


TRENDS_PATH = (
    "data/processed/latest_topic_trends.parquet"
)


# --------------------------------------------------
# Shared systems
# --------------------------------------------------

RETRIEVAL_SYSTEM = {}

# Lightweight conversation memory.
# session_id -> most recently discussed topic
SESSION_MEMORY = {}


# --------------------------------------------------
# Supported customer issue topics
# --------------------------------------------------

TOPIC_KEYWORDS = {

    "Battery & Charging": [
        "battery",
        "charging",
        "charger",
        "charge",
        "power",
    ],

    "Connectivity": [
        "wifi",
        "wi-fi",
        "bluetooth",
        "connection",
        "connectivity",
        "network",
        "pairing",
        "disconnect",
    ],

    "Performance": [
        "performance",
        "slow",
        "slowness",
        "lag",
        "lagging",
        "freezing",
        "freeze",
        "crash",
        "crashing",
        "unresponsive",
    ],

    "Overheating": [
        "overheating",
        "overheat",
        "hot",
        "heat",
        "temperature",
    ],

    "Audio Quality": [
        "audio",
        "sound",
        "speaker",
        "speakers",
        "headphones",
        "microphone",
        "bass",
        "static",
        "distortion",
    ],

    "Display Quality": [
        "display",
        "screen",
        "monitor",
        "brightness",
        "resolution",
        "pixel",
        "pixels",
    ],

    "Compatibility": [
        "compatible",
        "compatibility",
        "incompatible",
        "iphone",
        "android",
        "macbook",
        "windows",
    ],

    "Setup & Installation": [
        "setup",
        "set up",
        "installation",
        "install",
        "configuration",
        "instructions",
    ],

    "Durability & Build Quality": [
        "durability",
        "durable",
        "broke",
        "broken",
        "fragile",
        "build quality",
        "material",
        "materials",
    ],

    "Delivery & Packaging": [
        "delivery",
        "shipping",
        "package",
        "packaging",
        "arrived",
        "missing parts",
    ],

    "Price & Value": [
        "price",
        "expensive",
        "cheap",
        "value",
        "worth",
        "overpriced",
        "cost",
    ],

    "Customer Service": [
        "customer service",
        "support",
        "refund",
        "replacement",
        "warranty",
        "seller",
    ],
}


# --------------------------------------------------
# LangGraph state
# --------------------------------------------------

class ChatState(
    TypedDict,
    total=False,
):

    user_query: str

    session_id: str

    intent: Literal[
        "rag",
        "trend",
        "recommendation",
        "combined",
    ]

    detected_topic: str | None

    previous_topic: str | None

    answer: str

    sources: list[dict]


# --------------------------------------------------
# Topic detection
# --------------------------------------------------

def detect_topic(
    question: str,
):

    question_lower = (
        question.lower()
    )

    best_topic = None
    best_score = 0

    for topic, keywords in (
        TOPIC_KEYWORDS.items()
    ):

        score = sum(
            keyword in question_lower
            for keyword in keywords
        )

        if score > best_score:

            best_score = score
            best_topic = topic

    return best_topic


# --------------------------------------------------
# Intent + topic router
# --------------------------------------------------

def classify_intent(
    state: ChatState,
):

    question = state[
        "user_query"
    ]

    session_id = state.get(
        "session_id"
    )


    instructions = """
You are an intent router for a customer
intelligence assistant.

Classify the user's request into exactly ONE
of these categories:

rag:
The user wants to understand what customers
are saying, experiencing, liking, disliking,
or complaining about.

trend:
The user asks whether an issue is increasing,
decreasing, trending, emerging, getting worse,
getting better, or asks which customer issues
are changing over time.

recommendation:
The user asks what should be done, what action
should be taken, what should be improved,
fixed, prioritized, investigated, or
recommended.

combined:
The user asks BOTH what customers are
experiencing AND what should be done about
those problems.

Return ONLY one word:

rag
trend
recommendation
combined
"""


    response = client.responses.create(
        model=LLM_MODEL,
        instructions=instructions,
        input=question,
    )


    intent = (
        response.output_text
        .strip()
        .lower()
    )


    valid_intents = {
        "rag",
        "trend",
        "recommendation",
        "combined",
    }


    if intent not in valid_intents:

        intent = "rag"


    # Detect topic explicitly mentioned
    # in the current question.
    topic = detect_topic(
        question
    )


    previous_topic = None


    # Check whether this browser session
    # already has a topic in memory.
    if session_id:

        previous_topic = (
            SESSION_MEMORY.get(
                session_id
            )
        )


    # If the current question explicitly
    # mentions a topic, update memory.
    if topic and session_id:

        SESSION_MEMORY[
            session_id
        ] = topic


    # If the user says something like
    # "those", "them", "that issue", etc.,
    # no topic keyword will be found.
    #
    # In that case, reuse the most recent
    # conversation topic.
    if (
        not topic
        and previous_topic
    ):

        topic = previous_topic


    print(
        f"[Router] Intent: "
        f"{intent}"
    )

    print(
        f"[Router] Topic: "
        f"{topic}"
    )

    print(
        f"[Router] Previous topic: "
        f"{previous_topic}"
    )


    return {
        "intent":
            intent,

        "detected_topic":
            topic,

        "previous_topic":
            previous_topic,
    }


# --------------------------------------------------
# RAG workflow
# --------------------------------------------------

def rag_node(
    state: ChatState,
):

    print(
        "[Graph] Running RAG..."
    )


    question = state[
        "user_query"
    ]


    # If this is a vague follow-up such as:
    #
    # "What about those?"
    #
    # enrich the query with the remembered
    # customer issue before semantic retrieval.
    detected_topic = state.get(
        "detected_topic"
    )


    vague_terms = [
        "those",
        "them",
        "that",
        "these",
        "it",
    ]


    question_lower = (
        question.lower()
    )


    is_vague_followup = (
        detected_topic
        and any(
            term in question_lower
            for term in vague_terms
        )
    )


    if is_vague_followup:

        retrieval_question = (
            f"{question} "
            f"Customer issue: "
            f"{detected_topic}"
        )

    else:

        retrieval_question = (
            question
        )


    answer, evidence = ask(

        retrieval_question,

        RETRIEVAL_SYSTEM[
            "index"
        ],

        RETRIEVAL_SYSTEM[
            "metadata"
        ],

        RETRIEVAL_SYSTEM[
            "embedding_model"
        ],

        top_k=5,
    )


    sources = []


    for _, row in (
        evidence.iterrows()
    ):

        sources.append(
            {
                "review_id":
                    str(
                        row[
                            "review_id"
                        ]
                    ),

                "similarity_score":
                    float(
                        row[
                            "similarity_score"
                        ]
                    ),

                "rating":
                    float(
                        row[
                            "rating"
                        ]
                    ),
            }
        )


    return {
        "answer":
            answer,

        "sources":
            sources,
    }


# --------------------------------------------------
# Trend workflow
# --------------------------------------------------

def trend_node(
    state: ChatState,
):

    print(
        "[Graph] Running trend analysis..."
    )


    trends = pd.read_parquet(
        TRENDS_PATH
    )


    detected_topic = (
        state.get(
            "detected_topic"
        )
    )


    # ----------------------------------------------
    # Topic-specific trend
    # ----------------------------------------------

    if detected_topic:

        matching = trends[
            trends["topic"]
            == detected_topic
        ]


        if len(matching) > 0:

            row = (
                matching.iloc[0]
            )


            answer = (
                f"{row['topic']} is currently "
                f"classified as {row['trend']}.\n\n"

                f"Complaints: "
                f"{int(row['complaint_count'])}\n"

                f"Complaint rate: "
                f"{row['complaint_rate']:.1%}\n"

                f"Month-over-month complaint growth: "
                f"{row['growth_rate']:+.1%}\n"

                f"Complaint-rate change: "
                f"{row['rate_change'] * 100:+.1f} "
                f"percentage points."
            )


            return {
                "answer":
                    answer,

                "sources":
                    [],
            }


    # ----------------------------------------------
    # General trend request
    # ----------------------------------------------

    emerging = trends[
        trends["trend"]
        == "emerging"
    ].copy()


    if len(emerging) > 0:

        selected = (
            emerging.sort_values(
                "growth_rate",
                ascending=False,
            )
        )

    else:

        selected = (
            trends.sort_values(
                "complaint_rate",
                ascending=False,
            )
            .head(3)
        )


    lines = []


    for _, row in (
        selected.iterrows()
    ):

        lines.append(
            (
                f"{row['topic']}: "
                f"{row['trend']} — "
                f"{int(row['complaint_count'])} "
                f"complaints, "
                f"{row['complaint_rate']:.1%} "
                f"complaint rate, "
                f"{row['growth_rate']:+.1%} "
                f"month-over-month growth, "
                f"{row['rate_change'] * 100:+.1f} "
                f"percentage-point rate change."
            )
        )


    answer = (
        "The strongest current customer "
        "issue trends are:\n\n"
        + "\n".join(
            lines
        )
    )


    return {
        "answer":
            answer,

        "sources":
            [],
    }


# --------------------------------------------------
# Recommendation workflow
# --------------------------------------------------

def recommendation_node(
    state: ChatState,
):

    print(
        "[Graph] Generating recommendation..."
    )


    detected_topic = (
        state.get(
            "detected_topic"
        )
    )


    trends = pd.read_parquet(
        TRENDS_PATH
    )


    trend = None


    # ----------------------------------------------
    # Use requested / remembered topic
    # ----------------------------------------------

    if detected_topic:

        matching = trends[
            trends["topic"]
            == detected_topic
        ]


        if len(matching) > 0:

            trend = (
                matching.iloc[0]
            )


    # ----------------------------------------------
    # Otherwise use highest-priority issue
    # ----------------------------------------------

    if trend is None:

        priority = (
            get_priority_issues(
                max_issues=1
            )
        )

        trend = (
            priority.iloc[0]
        )


    topic = str(
        trend["topic"]
    )


    print(
        f"[Graph] Recommendation topic: "
        f"{topic}"
    )


    evidence = (
        retrieve_complaint_evidence(

            topic,

            RETRIEVAL_SYSTEM[
                "index"
            ],

            RETRIEVAL_SYSTEM[
                "metadata"
            ],

            RETRIEVAL_SYSTEM[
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


    sources = []


    for _, row in (
        evidence.iterrows()
    ):

        sources.append(
            {
                "review_id":
                    str(
                        row[
                            "review_id"
                        ]
                    ),

                "similarity_score":
                    float(
                        row[
                            "similarity_score"
                        ]
                    ),

                "rating":
                    float(
                        row[
                            "rating"
                        ]
                    ),
            }
        )


    return {
        "answer":
            recommendation,

        "sources":
            sources,

        "detected_topic":
            topic,
    }


# --------------------------------------------------
# Combined workflow
# --------------------------------------------------

def combined_node(
    state: ChatState,
):

    print(
        "[Graph] Running combined workflow..."
    )


    # Recommendation generation already uses:
    #
    # - trend analytics
    # - customer-review evidence
    # - suggested actions
    #
    # This avoids a second unnecessary
    # generation call.

    return recommendation_node(
        state
    )


# --------------------------------------------------
# Conditional router
# --------------------------------------------------

def route_intent(
    state: ChatState,
):

    return state[
        "intent"
    ]


# --------------------------------------------------
# Build LangGraph
# --------------------------------------------------

def build_chat_graph():

    graph = StateGraph(
        ChatState
    )


    graph.add_node(
        "classify_intent",
        classify_intent,
    )

    graph.add_node(
        "rag",
        rag_node,
    )

    graph.add_node(
        "trend",
        trend_node,
    )

    graph.add_node(
        "recommendation",
        recommendation_node,
    )

    graph.add_node(
        "combined",
        combined_node,
    )


    graph.add_edge(
        START,
        "classify_intent",
    )


    graph.add_conditional_edges(

        "classify_intent",

        route_intent,

        {
            "rag":
                "rag",

            "trend":
                "trend",

            "recommendation":
                "recommendation",

            "combined":
                "combined",
        },
    )


    graph.add_edge(
        "rag",
        END,
    )

    graph.add_edge(
        "trend",
        END,
    )

    graph.add_edge(
        "recommendation",
        END,
    )

    graph.add_edge(
        "combined",
        END,
    )


    return graph.compile()