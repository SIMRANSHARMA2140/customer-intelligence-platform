import sys

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


EMBEDDINGS_PATH = "data/processed/review_embeddings.npy"
METADATA_PATH = "data/processed/review_metadata.parquet"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


def load_data():
    print("Loading review embeddings and metadata...")

    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)

    if len(embeddings) != len(metadata):
        raise ValueError(
            "Embedding and metadata counts do not match."
        )

    print(f"Loaded {len(metadata):,} reviews.")

    return embeddings, metadata


def load_model():
    print(f"Loading embedding model: {MODEL_NAME}")

    return SentenceTransformer(MODEL_NAME)


def embed_query(model, query):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return query_embedding


def search(query_embedding, embeddings, metadata, top_k=5):

    scores = np.dot(
        embeddings,
        query_embedding,
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = metadata.iloc[top_indices].copy()

    results["similarity_score"] = scores[top_indices]

    return results

def display_results(query, results):

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1,
    ):

        print(f"\nResult #{rank}")
        print("-" * 80)

        print(
            f"Similarity: "
            f"{row['similarity_score']:.3f}"
        )

        print(f"Review ID: {row['review_id']}")
        print(f"Rating: {row['rating']}")

        print(
            f"Sentiment: "
            f"{row['model_sentiment']}"
        )

        print(f"Title: {row['title']}")

        print(
            f"Review: "
            f"{row['text'][:500]}"
        )


def main():

    if len(sys.argv) < 2:
        print(
            'Usage: python src/retrieval/semantic_search.py '
            '"your search query"'
        )
        return

    query = sys.argv[1]

    embeddings, metadata = load_data()

    model = load_model()

    query_embedding = embed_query(
        model,
        query,
    )

    results = search(
        query_embedding,
        embeddings,
        metadata,
        TOP_K,
    )

    display_results(
        query,
        results,
    )


if __name__ == "__main__":
    main()

