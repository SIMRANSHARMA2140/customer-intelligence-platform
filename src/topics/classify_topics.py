import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


EMBEDDINGS_PATH = "data/processed/review_embeddings.npy"

METADATA_PATH = "data/processed/review_metadata.parquet"

OUTPUT_PATH = "data/processed/reviews_with_topics.parquet"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


TOPICS = {
    "Battery & Charging":
        "battery life battery drain charging charger power "
        "battery dies battery does not last",

    "Connectivity":
        "wifi bluetooth wireless connection pairing network "
        "disconnects connection problems",

    "Performance":
        "slow performance lag freezing crashing speed "
        "unresponsive processor performance problems",

    "Overheating":
        "overheating gets hot excessive heat temperature "
        "device becomes hot while charging or using",

    "Audio Quality":
        "sound quality audio volume speakers headphones "
        "microphone bass static distorted sound",

    "Display Quality":
        "screen display monitor brightness resolution "
        "dead pixels picture quality",

    "Compatibility":
        "not compatible device compatibility adapter "
        "does not work with phone laptop computer",

    "Setup & Installation":
        "installation setup configuration instructions "
        "difficult to install difficult to set up",

    "Durability & Build Quality":
        "broke broken fragile durability build quality "
        "cheap material stopped working physical damage",

    "Delivery & Packaging":
        "shipping delivery package packaging arrived damaged "
        "late delivery missing parts",

    "Price & Value":
        "price expensive cheap value worth the money "
        "overpriced cost",

    "Customer Service":
        "customer service support refund return warranty "
        "seller support replacement",
}
def load_data():

    print("Loading review embeddings and metadata...")

    embeddings = np.load(
        EMBEDDINGS_PATH
    )

    metadata = pd.read_parquet(
        METADATA_PATH
    )

    if len(embeddings) != len(metadata):
        raise ValueError(
            "Embedding and metadata counts do not match."
        )

    print(f"Loaded {len(metadata):,} reviews.")

    return embeddings, metadata
def load_model():

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    return model
def create_topic_embeddings(model):

    topic_names = list(TOPICS.keys())

    topic_descriptions = [
        TOPICS[name]
        for name in topic_names
    ]

    topic_embeddings = model.encode(
        topic_descriptions,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print(
        f"Created embeddings for "
        f"{len(topic_names)} topics."
    )

    return topic_names, topic_embeddings
def classify_topics(
    review_embeddings,
    topic_embeddings,
    topic_names,
):

    print("Classifying review topics...")

    similarity_matrix = np.dot(
        review_embeddings,
        topic_embeddings.T,
    )

    best_topic_indices = np.argmax(
        similarity_matrix,
        axis=1,
    )

    best_scores = np.max(
        similarity_matrix,
        axis=1,
    )

    predicted_topics = [
        topic_names[index]
        for index in best_topic_indices
    ]

    return predicted_topics, best_scores
def add_topics(
    metadata,
    predicted_topics,
    scores,
):

    df = metadata.copy()

    df["topic"] = predicted_topics

    df["topic_confidence"] = scores

    return df

def inspect_topics(df):

    print("\nTopic Distribution")
    print("=" * 60)

    counts = (
        df["topic"]
        .value_counts()
    )

    for topic, count in counts.items():

        percentage = (
            count / len(df)
        ) * 100

        print(
            f"{topic:<30} "
            f"{count:>5} "
            f"({percentage:>5.1f}%)"
        )

def show_examples(
    df,
    examples_per_topic=3,
):

    for topic in TOPICS:

        topic_df = df[
            df["topic"] == topic
        ]

        if len(topic_df) == 0:
            continue

        print("\n" + "=" * 80)
        print(topic)
        print("=" * 80)

        sample = (
            topic_df
            .sort_values(
                "topic_confidence",
                ascending=False,
            )
            .head(examples_per_topic)
        )

        for _, row in sample.iterrows():

            print(
                f"\nScore: "
                f"{row['topic_confidence']:.3f}"
            )

            print(
                f"Review: "
                f"{row['text'][:300]}"
            )

def save_results(df):

    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved topic-enriched reviews to:"
        f"\n{OUTPUT_PATH}"
    )
def main():

    review_embeddings, metadata = load_data()

    model = load_model()

    topic_names, topic_embeddings = (
        create_topic_embeddings(model)
    )

    predicted_topics, scores = (
        classify_topics(
            review_embeddings,
            topic_embeddings,
            topic_names,
        )
    )

    df = add_topics(
        metadata,
        predicted_topics,
        scores,
    )

    inspect_topics(df)

    show_examples(
        df,
        examples_per_topic=3,
    )

    save_results(df)


if __name__ == "__main__":
    main()
    