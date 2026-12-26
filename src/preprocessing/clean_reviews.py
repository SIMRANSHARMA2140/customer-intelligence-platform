import html
import re

import pandas as pd


INPUT_PATH = "data/raw/electronics_reviews_raw.parquet"
OUTPUT_PATH = "data/processed/electronics_reviews_clean.parquet"

REQUIRED_COLUMNS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "timestamp",
    "verified_purchase",
    "helpful_vote",
]


def load_data():
    print("Loading raw reviews...")

    df = pd.read_parquet(INPUT_PATH)

    print(f"Raw reviews: {len(df):,}")

    return df


def validate_schema(df):
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def clean_text(text):
    if pd.isna(text):
        return None

    text = str(text)

    # Decode things such as &amp; and &#34;
    text = html.unescape(text)

    # Replace HTML line breaks
    text = re.sub(
        r"<br\s*/?>",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Remove remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess(df):
    print("Preprocessing reviews...")

    # Keep only fields relevant to our project
    df = df[REQUIRED_COLUMNS].copy()

    # Clean title and review text
    df["title"] = df["title"].apply(clean_text)
    df["text"] = df["text"].apply(clean_text)

    # Remove reviews without meaningful text
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.len() >= 20]

    # Remove exact duplicate review text
    df = df.drop_duplicates(
        subset=["text"],
        keep="first",
    )

    # Convert timestamp into readable datetime
    df["review_date"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        errors="coerce",
    )

    # Generate stable IDs for our application
    df = df.reset_index(drop=True)

    df["review_id"] = [
        f"REV_{index:06d}"
        for index in range(1, len(df) + 1)
    ]

    # Put ID first
    columns = [
        "review_id",
        "asin",
        "parent_asin",
        "rating",
        "title",
        "text",
        "review_date",
        "verified_purchase",
        "helpful_vote",
    ]

    return df[columns]


def validate_output(df):
    assert df["review_id"].is_unique
    assert df["text"].notna().all()
    assert (df["text"].str.len() >= 20).all()

    print("Output validation passed.")


def save_data(df):
    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"Saved {len(df):,} cleaned reviews to "
        f"{OUTPUT_PATH}"
    )


def main():
    df = load_data()

    validate_schema(df)

    clean_df = preprocess(df)

    validate_output(clean_df)

    print(
        f"Removed {len(df) - len(clean_df):,} "
        "invalid/duplicate reviews."
    )

    save_data(clean_df)


if __name__ == "__main__":
    main()