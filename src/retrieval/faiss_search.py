import time

import faiss
import pandas as pd

from sentence_transformers import SentenceTransformer


INDEX_PATH = "data/processed/reviews_faiss.index"

METADATA_PATH = (
    "data/processed/review_metadata_1m.parquet"
)

MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

TOP_K = 5

def load_retrieval_data():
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
            "FAISS index and metadata "
            "counts do not match."
        )

    print(
        f"Metadata rows: "
        f"{len(metadata):,}"
    )

    return index, metadata

def load_model():
    print("Loading embedding model...")

    return SentenceTransformer(
        MODEL_NAME
    )

def embed_query(
    model,
    query,
):

    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embedding.astype(
        "float32"
    )

def search(
    index,
    metadata,
    query_embedding,
    top_k=5,
):

    start = time.perf_counter()

    scores, indices = index.search(
        query_embedding,
        top_k,
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    indices = indices[0]
    scores = scores[0]

    results = (
        metadata
        .iloc[indices]
        .copy()
    )

    results["similarity_score"] = scores

    return results, elapsed_ms

def display_results(
    query,
    results,
    elapsed_ms,
):

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    print(
        f"FAISS search latency: "
        f"{elapsed_ms:.2f} ms"
    )

    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1,
    ):

        print("\n" + "-" * 80)

        print(
            f"Result #{rank} | "
            f"Similarity: "
            f"{row['similarity_score']:.3f}"
        )

        print(
            f"Review ID: "
            f"{row['review_id']}"
        )

        print(
            f"Rating: "
            f"{row['rating']}"
        )

        print(
            f"Sentiment: "
            f"{row['rating_sentiment']}"
        )

        print(
            f"Title: "
            f"{row['title']}"
        )

        print(
            f"Review: "
            f"{row['text'][:500]}"
        )

def main():

    query = (
        "device gets too hot while charging"
    )

    index, metadata = (
        load_retrieval_data()
    )

    model = load_model()

    query_embedding = embed_query(
        model,
        query,
    )

    results, elapsed_ms = search(
        index,
        metadata,
        query_embedding,
        TOP_K,
    )

    display_results(
        query,
        results,
        elapsed_ms,
    )


if __name__ == "__main__":
    main()