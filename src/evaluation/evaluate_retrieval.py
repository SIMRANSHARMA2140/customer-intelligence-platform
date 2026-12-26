import json
import time

import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


INDEX_PATH = "data/processed/reviews_faiss.index"

METADATA_PATH = (
    "data/processed/review_metadata_1m.parquet"
)

QUERY_PATH = (
    "evaluation/retrieval_queries.json"
)

OUTPUT_PATH = (
    "evaluation/retrieval_results.csv"
)

MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

TOP_K = 10


def load_queries():
    with open(
        QUERY_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        queries = json.load(file)

    print(
        f"Loaded {len(queries)} "
        f"evaluation queries."
    )

    return queries


def load_retrieval_system():
    print("Loading FAISS index...")

    index = faiss.read_index(
        INDEX_PATH
    )

    print(
        f"FAISS vectors: "
        f"{index.ntotal:,}"
    )

    print("Loading metadata...")

    metadata = pd.read_parquet(
        METADATA_PATH
    )

    if index.ntotal != len(metadata):
        raise ValueError(
            "Index and metadata counts "
            "do not match."
        )

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    return index, metadata, model


def run_evaluation_queries(
    queries,
    index,
    metadata,
    model,
):
    rows = []
    latencies = []

    print("\nRunning evaluation queries...")

    for item in queries:

        query_id = item["query_id"]
        query = item["query"]

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        start = time.perf_counter()

        scores, indices = index.search(
            query_embedding,
            TOP_K,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(latency_ms)

        for rank, (
            index_position,
            score,
        ) in enumerate(
            zip(
                indices[0],
                scores[0],
            ),
            start=1,
        ):

            review = metadata.iloc[
                index_position
            ]

            rows.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "rank": rank,
                    "review_id":
                        review["review_id"],
                    "similarity_score":
                        float(score),
                    "rating":
                        review["rating"],
                    "title":
                        review["title"],
                    "text":
                        review["text"],
                    "relevant": "",
                }
            )

        print(
            f"{query_id}: "
            f"{latency_ms:.2f} ms"
        )

    results = pd.DataFrame(rows)

    return results, np.array(latencies)

def display_latency_metrics(latencies):

    print("\n" + "=" * 60)
    print("RETRIEVAL LATENCY")
    print("=" * 60)

    print(
        f"Mean: "
        f"{latencies.mean():.2f} ms"
    )

    print(
        f"P50: "
        f"{np.percentile(latencies, 50):.2f} ms"
    )

    print(
        f"P95: "
        f"{np.percentile(latencies, 95):.2f} ms"
    )

def save_results(results):

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved retrieval results to:"
        f"\n{OUTPUT_PATH}"
    )

    print(
        "\nNext: manually label the "
        "'relevant' column with:"
    )

    print(
        "1 = relevant, 0 = not relevant"
    )
def calculate_quality_metrics():
    df = pd.read_csv(OUTPUT_PATH)

    # Evaluate only manually labeled results
    df = df[df["relevant"].notna()].copy()

    df["relevant"] = df["relevant"].astype(int)

    query_metrics = []

    for query_id, group in df.groupby("query_id"):
        group = group.sort_values("rank")

        top5 = group[group["rank"] <= 5]
        top10 = group[group["rank"] <= 10]

        precision_5 = top5["relevant"].mean()
        precision_10 = top10["relevant"].mean()

        relevant_results = group[
            group["relevant"] == 1
        ]

        if len(relevant_results) > 0:
            first_relevant_rank = (
                relevant_results["rank"].min()
            )

            reciprocal_rank = (
                1 / first_relevant_rank
            )
        else:
            reciprocal_rank = 0

        query_metrics.append(
            {
                "query_id": query_id,
                "precision@5": precision_5,
                "precision@10": precision_10,
                "reciprocal_rank": reciprocal_rank,
            }
        )

    metrics = pd.DataFrame(query_metrics)

    print("\n" + "=" * 60)
    print("RETRIEVAL QUALITY")
    print("=" * 60)

    print(
        f"Evaluated queries: "
        f"{len(metrics)}"
    )

    print(
        f"Relevance judgments: "
        f"{len(df)}"
    )

    print(
        f"Precision@5: "
        f"{metrics['precision@5'].mean():.3f}"
    )

    print(
        f"Precision@10: "
        f"{metrics['precision@10'].mean():.3f}"
    )

    print(
        f"MRR: "
        f"{metrics['reciprocal_rank'].mean():.3f}"
    )

    print("\nPer-query results:")

    print(
        metrics.to_string(
            index=False
        )
    )
def main():

    queries = load_queries()

    index, metadata, model = (
        load_retrieval_system()
    )

    results, latencies = (
        run_evaluation_queries(
            queries,
            index,
            metadata,
            model,
        )
    )

    display_latency_metrics(
        latencies
    )

    save_results(
        results
    )


if __name__ == "__main__":
    main()
