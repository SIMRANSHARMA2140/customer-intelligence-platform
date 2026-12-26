import numpy as np
import pandas as pd

import umap
import hdbscan


EMBEDDINGS_PATH = "data/processed/review_embeddings.npy"
METADATA_PATH = "data/processed/review_metadata.parquet"

OUTPUT_PATH = "data/processed/reviews_with_clusters.parquet"


def load_data():
    print("Loading embeddings and metadata...")

    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = pd.read_parquet(METADATA_PATH)

    if len(embeddings) != len(metadata):
        raise ValueError(
            "Embedding and metadata counts do not match."
        )

    print(f"Reviews: {len(metadata):,}")
    print(f"Embedding shape: {embeddings.shape}")

    return embeddings, metadata
def reduce_dimensions(embeddings):
    print("\nReducing embedding dimensions with UMAP...")

    reducer = umap.UMAP(
        n_neighbors=15,
        n_components=10,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    reduced_embeddings = reducer.fit_transform(
        embeddings
    )

    print(
        f"Reduced embedding shape: "
        f"{reduced_embeddings.shape}"
    )

    return reduced_embeddings
def cluster_reviews(reduced_embeddings):
    print("\nClustering reviews with HDBSCAN...")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=20,
        min_samples=10,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    labels = clusterer.fit_predict(
        reduced_embeddings
    )

    return labels
def add_clusters(metadata, labels):
    metadata = metadata.copy()

    metadata["cluster"] = labels

    return metadata
def inspect_clusters(df):
    counts = (
        df["cluster"]
        .value_counts()
        .sort_index()
    )

    print("\nCluster sizes:")
    print(counts)

    valid_clusters = [
        cluster
        for cluster in counts.index
        if cluster != -1
    ]

    print(
        f"\nDiscovered clusters: "
        f"{len(valid_clusters)}"
    )

    noise_count = (df["cluster"] == -1).sum()

    print(
        f"Unassigned/noise reviews: "
        f"{noise_count:,} "
        f"({noise_count / len(df):.1%})"
    )
def show_cluster_examples(df, examples=5):

    clusters = sorted(
        cluster
        for cluster in df["cluster"].unique()
        if cluster != -1
    )

    for cluster in clusters:

        cluster_df = df[
            df["cluster"] == cluster
        ]

        print("\n" + "=" * 80)
        print(
            f"CLUSTER {cluster} "
            f"({len(cluster_df):,} reviews)"
        )
        print("=" * 80)

        sample = cluster_df.head(examples)

        for _, row in sample.iterrows():

            print(
                f"\nRating: {row['rating']} | "
                f"Sentiment: {row['model_sentiment']}"
            )

            print(f"Title: {row['title']}")

            print(
                f"Review: {row['text'][:300]}"
            )
    
def save_results(df):
    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved clustered reviews to:\n"
        f"{OUTPUT_PATH}"
    )

def main():

    embeddings, metadata = load_data()

    reduced_embeddings = reduce_dimensions(
        embeddings
    )

    labels = cluster_reviews(
        reduced_embeddings
    )

    clustered_df = add_clusters(
        metadata,
        labels,
    )

    inspect_clusters(clustered_df)

    show_cluster_examples(
        clustered_df,
        examples=5,
    )

    save_results(clustered_df)


if __name__ == "__main__":
    main()
    