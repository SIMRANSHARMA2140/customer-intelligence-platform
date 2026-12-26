import time

import faiss
import numpy as np


EMBEDDINGS_PATH = (
    "data/processed/review_embeddings_1m.npy"
)

INDEX_PATH = (
    "data/processed/reviews_faiss.index"
)


def load_embeddings():
    print("Loading embeddings...")

    embeddings = np.load(
        EMBEDDINGS_PATH
    )

    embeddings = embeddings.astype(
        "float32"
    )

    print(
        f"Embedding shape: "
        f"{embeddings.shape}"
    )

    return embeddings


def build_index(embeddings):
    dimensions = embeddings.shape[1]

    print(
        f"Building FAISS index "
        f"with {dimensions} dimensions..."
    )

    start = time.time()

    index = faiss.IndexFlatIP(
        dimensions
    )

    index.add(
        embeddings
    )

    elapsed = time.time() - start

    print(
        f"Indexed {index.ntotal:,} vectors "
        f"in {elapsed:.2f} seconds."
    )

    return index


def validate_index(
    index,
    embeddings,
):
    if index.ntotal != len(embeddings):
        raise ValueError(
            "FAISS vector count does not "
            "match embedding count."
        )

    print("FAISS index validation passed.")


def save_index(index):
    print("Saving FAISS index...")

    faiss.write_index(
        index,
        INDEX_PATH,
    )

    print(
        f"FAISS index saved to:\n"
        f"{INDEX_PATH}"
    )


def main():
    embeddings = load_embeddings()

    index = build_index(
        embeddings
    )

    validate_index(
        index,
        embeddings,
    )

    save_index(
        index
    )


if __name__ == "__main__":
    main()