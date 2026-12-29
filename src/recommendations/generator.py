import pandas as pd

from src.rag.rag_pipeline import (
    client,
    LLM_MODEL,
    load_retrieval_system,
    retrieve_reviews,
    build_context,
)


TRENDS_PATH = (
    "data/processed/latest_topic_trends.parquet"
)


ISSUE_QUERIES = {
    "Performance":
        "device is slow lagging freezing crashing "
        "unresponsive poor processor performance "
        "performance degradation",

    "Display Quality":
        "screen display problems dead pixels "
        "poor resolution brightness picture quality "
        "display failure",

    "Battery & Charging":
        "battery drains quickly battery does not last "
        "charging failure charger problems",

    "Connectivity":
        "wifi bluetooth disconnects pairing failure "
        "wireless network connection problems",

    "Overheating":
        "device overheating gets extremely hot "
        "excessive heat during use or charging",

    "Audio Quality":
        "poor sound quality static distortion "
        "low volume speaker microphone audio problems",

    "Compatibility":
        "device not compatible does not work with "
        "phone laptop computer operating system",

    "Setup & Installation":
        "difficult setup installation problems "
        "confusing instructions configuration issues",

    "Durability & Build Quality":
        "product broke stopped working fragile "
        "poor construction cheap materials",

    "Delivery & Packaging":
        "package arrived damaged missing parts "
        "shipping delivery packaging problems",

    "Price & Value":
        "overpriced expensive poor value "
        "not worth the money",

    "Customer Service":
        "poor customer service support problems "
        "refund replacement warranty issues",
}


def get_priority_issues(
    max_issues=3,
):
    trends = pd.read_parquet(
        TRENDS_PATH
    )

    emerging = trends[
        trends["trend"] == "emerging"
    ].copy()

    if len(emerging) > 0:
        priority = emerging.sort_values(
            [
                "growth_rate",
                "rate_change",
            ],
            ascending=False,
        )

    else:
        priority = trends.sort_values(
            "complaint_rate",
            ascending=False,
        )

    return priority.head(
        max_issues
    )


def retrieve_complaint_evidence(
    topic,
    index,
    metadata,
    embedding_model,
    top_k=30,
):

    query = ISSUE_QUERIES.get(
        topic,
        f"customer complaints about {topic}",
    )

    results = retrieve_reviews(
        query,
        index,
        metadata,
        embedding_model,
        top_k=top_k,
    )

    negative = results[
        results["rating"] <= 2
    ].copy()
    negative = negative[
    negative["similarity_score"] >= 0.50
    ].copy()

    if len(negative) >= 5:
        results = negative.head(8)
    else:
        results = results.head(8)

    return results

def generate_recommendation(
    trend,
    evidence,
):

    context = build_context(
        evidence
    )

    topic = trend["topic"]

    complaint_rate = (
        trend["complaint_rate"]
        * 100
    )

    growth_rate = (
        trend["growth_rate"]
        * 100
    )

    rate_change = (
        trend["rate_change"]
        * 100
    )

    instructions = """
You are a customer intelligence analyst
supporting a product team.

Generate an actionable recommendation using
ONLY the supplied trend statistics and
customer-review evidence.

Rules:

1. Clearly separate measured trends from
   qualitative review observations.

2. Do not invent root causes.

3. Call something a recurring customer pattern
   only when multiple supplied reviews support it.

4. Cite supporting Review IDs.

5. Recommendations may propose investigation,
   testing, prioritization, or product/process
   improvements, but must not present an
   unverified hypothesis as fact.

6. If the evidence is insufficient for a
   recommendation, explicitly say so.

7. Ignore supplied reviews that are not relevant
   to the selected issue.

8. Do not cite irrelevant reviews merely because
   they were retrieved.

9. Refer to observed customer issues or complaints,
   not confirmed defects, unless evidence establishes
   a verified defect.

Return the response using these sections:

PRIORITY
ISSUE
TREND SIGNAL
CUSTOMER EVIDENCE
RECOMMENDED ACTIONS
SUPPORTING REVIEWS
"""

    prompt = f"""
ISSUE:

{topic}


TREND DATA:

Trend status:
{trend["trend"]}

Complaint count:
{int(trend["complaint_count"])}

Complaint rate:
{complaint_rate:.1f}%

Month-over-month complaint growth:
{growth_rate:+.1f}%

Complaint-rate change:
{rate_change:+.1f} percentage points


CUSTOMER REVIEW EVIDENCE:

{context}
"""

    response = client.responses.create(
        model=LLM_MODEL,
        instructions=instructions,
        input=prompt,
    )

    return response.output_text
ISSUE_QUERIES = {
    "Performance":
        "device is slow lagging freezing crashing "
        "unresponsive poor processor performance "
        "performance degradation",

    "Display Quality":
        "screen display problems dead pixels "
        "poor resolution brightness picture quality "
        "display failure",

    "Battery & Charging":
        "battery drains quickly battery does not last "
        "charging failure charger problems",

    "Connectivity":
        "wifi bluetooth disconnects pairing failure "
        "wireless network connection problems",

    "Overheating":
        "device overheating gets extremely hot "
        "excessive heat during use or charging",

    "Audio Quality":
        "poor sound quality static distortion "
        "low volume speaker microphone audio problems",

    "Compatibility":
        "device not compatible does not work with "
        "phone laptop computer operating system",

    "Setup & Installation":
        "difficult setup installation problems "
        "confusing instructions configuration issues",

    "Durability & Build Quality":
        "product broke stopped working fragile "
        "poor construction cheap materials",

    "Delivery & Packaging":
        "package arrived damaged missing parts "
        "shipping delivery packaging problems",

    "Price & Value":
        "overpriced expensive poor value "
        "not worth the money",

    "Customer Service":
        "poor customer service support problems "
        "refund replacement warranty issues",
}
def main():

    print(
        "Loading Customer Intelligence system..."
    )

    (
        index,
        metadata,
        embedding_model,
    ) = load_retrieval_system()

    priority_issues = get_priority_issues(
        max_issues=1
    )

    for _, trend in priority_issues.iterrows():

        print("\n" + "=" * 80)

        print(
            f"Generating recommendation for: "
            f"{trend['topic']}"
        )

        print("=" * 80)

        evidence = (
            retrieve_complaint_evidence(
                trend["topic"],
                index,
                metadata,
                embedding_model,
            )
        )

        print(
            f"Retrieved "
            f"{len(evidence)} "
            f"evidence reviews."
        )

        print("\nEvidence:")

        for _, row in evidence.iterrows():
            print(
                f"- {row['review_id']} | "
                f"Rating: {row['rating']} | "
                f"Similarity: "
                f"{row['similarity_score']:.3f}"
            )

            print(
                f"  {row['text'][:200]}"
            )

        recommendation = (
            generate_recommendation(
                trend,
                evidence,
            )
        )

        print(
            "\n"
            + recommendation
        )


if __name__ == "__main__":
    main()