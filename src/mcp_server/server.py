import pandas as pd

from mcp.server import MCPServer

from src.rag.rag_pipeline import (
    load_retrieval_system,
    retrieve_reviews,
)

from src.recommendations.generator import (
    retrieve_complaint_evidence,
    generate_recommendation,
)


TRENDS_PATH = (
    "data/processed/latest_topic_trends.parquet"
)


mcp = MCPServer(
    "Customer Intelligence Platform"
)


print(
    "Loading Customer Intelligence "
    "resources for MCP..."
)

INDEX, METADATA, EMBEDDING_MODEL = (
    load_retrieval_system()
)

print(
    "MCP Customer Intelligence "
    "resources ready."
)

@mcp.tool()
def search_customer_feedback(
    query: str,
    top_k: int = 5,
) -> dict:
    """
    Search customer reviews using semantic
    similarity and return relevant evidence.
    """

    top_k = max(
        1,
        min(top_k, 10),
    )

    results = retrieve_reviews(
        query,
        INDEX,
        METADATA,
        EMBEDDING_MODEL,
        top_k=top_k,
    )

    reviews = []

    for _, row in results.iterrows():

        reviews.append(
            {
                "review_id":
                    str(row["review_id"]),

                "rating":
                    float(row["rating"]),

                "title":
                    str(row["title"]),

                "text":
                    str(row["text"]),

                "similarity_score":
                    float(
                        row[
                            "similarity_score"
                        ]
                    ),
            }
        )

    return {
        "query": query,
        "results": reviews,
    }

@mcp.tool()
def analyze_customer_trends(
    topic: str | None = None,
) -> dict:
    """
    Return customer complaint trend metrics.

    If a topic is provided, return that
    topic's trend. Otherwise return all
    emerging customer issues.
    """

    trends = pd.read_parquet(
        TRENDS_PATH
    )

    if topic:

        matching = trends[
            trends["topic"]
            .str.lower()
            == topic.lower()
        ]

        if len(matching) == 0:

            return {
                "error":
                    f"Unknown topic: {topic}",

                "available_topics":
                    trends["topic"]
                    .tolist(),
            }

        selected = matching

    else:

        selected = trends[
            trends["trend"]
            == "emerging"
        ].sort_values(
            "growth_rate",
            ascending=False,
        )

    output = []

    for _, row in selected.iterrows():

        output.append(
            {
                "topic":
                    str(row["topic"]),

                "trend":
                    str(row["trend"]),

                "complaint_count":
                    int(
                        row[
                            "complaint_count"
                        ]
                    ),

                "complaint_rate":
                    float(
                        row[
                            "complaint_rate"
                        ]
                    ),

                "growth_rate":
                    float(
                        row[
                            "growth_rate"
                        ]
                    ),

                "rate_change":
                    float(
                        row[
                            "rate_change"
                        ]
                    ),
            }
        )

    return {
        "trends": output
    }

@mcp.tool()
def generate_product_recommendation(
    topic: str,
) -> dict:
    """
    Generate evidence-backed recommended
    actions for a customer issue category.
    """

    trends = pd.read_parquet(
        TRENDS_PATH
    )

    matching = trends[
        trends["topic"]
        .str.lower()
        == topic.lower()
    ]

    if len(matching) == 0:

        return {
            "error":
                f"Unknown topic: {topic}",

            "available_topics":
                trends["topic"]
                .tolist(),
        }

    trend = matching.iloc[0]

    evidence = (
        retrieve_complaint_evidence(
            str(trend["topic"]),
            INDEX,
            METADATA,
            EMBEDDING_MODEL,
        )
    )

    recommendation = (
        generate_recommendation(
            trend,
            evidence,
        )
    )

    evidence_ids = (
        evidence["review_id"]
        .astype(str)
        .tolist()
    )

    return {
        "topic":
            str(trend["topic"]),

        "trend":
            str(trend["trend"]),

        "recommendation":
            recommendation,

        "evidence_ids":
            evidence_ids,
    }

if __name__ == "__main__":

    mcp.run(
        transport="stdio"
    )