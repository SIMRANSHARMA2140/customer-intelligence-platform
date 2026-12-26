import time

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer


INPUT_PATH = "data/processed/electronics_reviews_clean.parquet"

EMBEDDINGS_PATH = "data/processed/review_embeddings_1m.npy"

METADATA_PATH = "data/processed/review_metadata_1m.parquet"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 128


def load_data():
    print("Loading cleaned reviews...")

    df = pd.read_parquet(INPUT_PATH)

    print(f"Loaded {len(df):,} reviews.")

    return df


def add_rating_sentiment(df):
    print("Adding rating-derived sentiment...")

    conditions = [
        df["rating"] <= 2,
        df["rating"] == 3,
        df["rating"] >= 4,
    ]

    labels = [
        "negative",
        "neutral",
        "positive",
    ]

    df = df.copy()

    df["rating_sentiment"] = np.select(
        conditions,
        labels,
        default="unknown",
    )

    return df


def prepare_text(df):
    print("Preparing text...")

    titles = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    reviews = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    combined = (
        titles
        + ". "
        + reviews
    ).str.strip()

    return combined.tolist()


def load_model():
    if torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Loading {MODEL_NAME}")
    print(f"Using device: {device}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    return model


def generate_embeddings(model, texts):
    print(
        f"\nGenerating embeddings for "
        f"{len(texts):,} reviews..."
    )

    start = time.time()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    elapsed = time.time() - start

    print(
        f"\nEmbedding generation completed "
        f"in {elapsed / 60:.1f} minutes."
    )

    print(
        f"Throughput: "
        f"{len(texts) / elapsed:.1f} reviews/sec"
    )

    return embeddings


def validate_embeddings(embeddings, df):
    if len(embeddings) != len(df):
        raise ValueError(
            "Embedding count does not match review count."
        )

    if embeddings.shape[1] != 384:
        raise ValueError(
            f"Expected 384 dimensions, "
            f"received {embeddings.shape[1]}."
        )

    if np.isnan(embeddings).any():
        raise ValueError(
            "Embeddings contain NaN values."
        )

    print(
        f"Embedding matrix shape: "
        f"{embeddings.shape}"
    )

    print(
        f"Embedding memory: "
        f"{embeddings.nbytes / (1024 ** 3):.2f} GB"
    )

    print("Embedding validation passed.")


def save_results(embeddings, df):
    print("\nSaving embeddings...")

    np.save(
        EMBEDDINGS_PATH,
        embeddings,
    )

    print("Saving metadata...")

    df.to_parquet(
        METADATA_PATH,
        index=False,
    )

    print(
        f"\nEmbeddings saved to:\n"
        f"{EMBEDDINGS_PATH}"
    )

    print(
        f"\nMetadata saved to:\n"
        f"{METADATA_PATH}"
    )


def main():
    df = load_data()

    df = add_rating_sentiment(df)

    texts = prepare_text(df)

    model = load_model()

    embeddings = generate_embeddings(
        model,
        texts,
    )

    validate_embeddings(
        embeddings,
        df,
    )

    save_results(
        embeddings,
        df,
    )


if __name__ == "__main__":
    main()