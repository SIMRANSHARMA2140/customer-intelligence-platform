import pandas as pd
import torch

from sklearn.metrics import classification_report
from transformers import pipeline


INPUT_PATH = "data/processed/electronics_reviews_clean.parquet"

OUTPUT_PATH = (
    "data/processed/"
    "electronics_reviews_with_sentiment.parquet"
)

MODEL_NAME = (
    "cardiffnlp/"
    "twitter-roberta-base-sentiment-latest"
)

BATCH_SIZE = 32


def load_data():
    print("Loading cleaned reviews...")

    df = pd.read_parquet(INPUT_PATH)

    print(f"Loaded {len(df):,} reviews.")

    return df

def rating_to_sentiment(rating):
    if rating <= 2:
        return "negative"

    if rating == 3:
        return "neutral"

    return "positive"

def add_rating_sentiment(df):
    df["rating_sentiment"] = (
        df["rating"]
        .apply(rating_to_sentiment)
    )

    return df

def create_sentiment_pipeline():
    print(f"Loading sentiment model: {MODEL_NAME}")

    if torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon GPU (MPS).")
    else:
        device = -1
        print("Using CPU.")

    classifier = pipeline(
        task="sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
    )

    return classifier

def predict_sentiment(classifier, texts):
    predictions = classifier(
        texts,
        batch_size=BATCH_SIZE,
        truncation=True,
        max_length=512,
    )

    return predictions

def test_model(classifier, df):
    print("\nTesting model on 20 reviews...\n")

    sample = df.head(20).copy()

    predictions = predict_sentiment(
        classifier,
        sample["text"].tolist(),
    )

    for text, rating, prediction in zip(
        sample["text"],
        sample["rating"],
        predictions,
    ):
        print("-" * 80)

        print(f"Review: {text[:200]}")
        print(f"Rating: {rating}")
        print(
            f"Prediction: "
            f"{prediction['label']} "
            f"({prediction['score']:.3f})"
        )

def classify_all_reviews(classifier, df):
    print(f"\nClassifying {len(df):,} reviews...")

    predictions = predict_sentiment(
        classifier,
        df["text"].tolist(),
    )

    df["model_sentiment"] = [
        prediction["label"].lower()
        for prediction in predictions
    ]

    df["sentiment_confidence"] = [
        prediction["score"]
        for prediction in predictions
    ]

    return df


def evaluate_sentiment(df):
    print("\nSentiment Evaluation")
    print("=" * 60)

    report = classification_report(
        df["rating_sentiment"],
        df["model_sentiment"],
        labels=["negative", "neutral", "positive"],
        digits=3,
    )

    print(report)


def analyze_disagreements(df):
    disagreements = df[
        df["rating_sentiment"] != df["model_sentiment"]
    ]

    disagreement_rate = len(disagreements) / len(df)

    print(
        f"\nDisagreements: "
        f"{len(disagreements):,} / {len(df):,} "
        f"({disagreement_rate:.1%})"
    )

    return disagreements

def save_results(df):
    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved sentiment-enriched reviews to:"
        f"\n{OUTPUT_PATH}"
    )

def main():
    df = load_data()

    df = add_rating_sentiment(df)

    classifier = create_sentiment_pipeline()

    df = classify_all_reviews(
        classifier,
        df,
    )

    evaluate_sentiment(df)

    analyze_disagreements(df)

    save_results(df)


if __name__ == "__main__":
    main()

