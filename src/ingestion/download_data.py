from datasets import load_dataset
import pandas as pd
import argparse

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_CONFIG = "raw_review_Electronics"
OUTPUT_PATH = "data/raw/electronics_reviews_raw.parquet"

def load_reviews():
    print("Connecting to Amazon Reviews 2023...")

    data_file = (
        "https://huggingface.co/datasets/"
        "McAuley-Lab/Amazon-Reviews-2023/resolve/"
        "4597eba0215945cc9d06a3e8f16d31592e25db38/"
        "raw_review_Electronics/full-00000-of-00034.parquet"
    )

    dataset = load_dataset(
        "parquet",
        data_files=data_file,
        split="train",
        streaming=True,
    )

    return dataset

def sample_reviews(dataset, sample_size):
    print(f"Collecting {sample_size:,} reviews...")

    records = []

    for index, review in enumerate(dataset):
        if index >= sample_size:
            break

        records.append(review)

    return pd.DataFrame(records)

def inspect_data(df):
    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst review:")
    print(df.iloc[0])

def validate_data(df):
    required_columns = {
        "rating",
        "title",
        "text",
        "asin",
        "parent_asin",
        "timestamp",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    print("\nBasic validation passed.")

def save_data(df):
    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nSaved raw dataset to: {OUTPUT_PATH}")



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        help="Number of reviews to ingest",
    )

    return parser.parse_args()

def main():
    args = parse_args()

    dataset = load_reviews()

    df = sample_reviews(
        dataset,
        args.sample_size,
    )

    inspect_data(df)
    validate_data(df)
    save_data(df)


if __name__ == "__main__":
    main()