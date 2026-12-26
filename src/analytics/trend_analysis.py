import pandas as pd


INPUT_PATH = "data/processed/reviews_with_topics.parquet"


def load_data():
    print("Loading topic-enriched reviews...")

    df = pd.read_parquet(INPUT_PATH)

    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="coerce",
    )

    df = df.dropna(subset=["review_date"])

    print(f"Loaded {len(df):,} dated reviews.")

    print(
        f"Date range: "
        f"{df['review_date'].min().date()} "
        f"to {df['review_date'].max().date()}"
    )

    return df
def add_time_period(df):

    df = df.copy()

    df["month"] = (
        df["review_date"]
        .dt.to_period("M")
    )

    return df
def calculate_topic_trends(df):

    trends = (
        df.groupby(
            ["month", "topic"]
        )
        .size()
        .reset_index(name="review_count")
    )

    return trends
def add_topic_share(trends):

    monthly_totals = (
        trends.groupby("month")["review_count"]
        .transform("sum")
    )

    trends["topic_share"] = (
        trends["review_count"]
        / monthly_totals
    )

    return trends
def calculate_negative_trends(df):

    negative_df = df[
        df["model_sentiment"] == "negative"
    ].copy()

    trends = (
        negative_df.groupby(
            ["month", "topic"]
        )
        .size()
        .reset_index(
            name="negative_review_count"
        )
    )

    return trends
def calculate_growth(trends):

    trends = trends.sort_values(
        ["topic", "month"]
    )

    trends["previous_count"] = (
        trends.groupby("topic")[
            "negative_review_count"
        ]
        .shift(1)
    )

    trends["growth_rate"] = (
        (
            trends["negative_review_count"]
            - trends["previous_count"]
        )
        / trends["previous_count"]
    )

    return trends
def show_recent_trends(trends):

    latest_month = trends["month"].max()

    latest = trends[
        trends["month"] == latest_month
    ].copy()

    latest = latest.dropna(
        subset=["growth_rate"]
    )

    latest = latest.sort_values(
        "growth_rate",
        ascending=False,
    )

    print("\n" + "=" * 70)
    print(
        f"NEGATIVE FEEDBACK TRENDS — {latest_month}"
    )
    print("=" * 70)

    for _, row in latest.iterrows():

        growth = row["growth_rate"] * 100

        direction = (
            "↑"
            if growth > 0
            else "↓"
            if growth < 0
            else "→"
        )

        print(
            f"{row['topic']:<30} "
            f"{int(row['negative_review_count']):>4} "
            f"{direction} {growth:+.1f}%"
        )

def save_results(
    topic_trends,
    negative_trends,
):

    topic_trends.to_parquet(
        "data/processed/topic_trends.parquet",
        index=False,
    )

    negative_trends.to_parquet(
        "data/processed/negative_topic_trends.parquet",
        index=False,
    )

    print("\nTrend data saved.")

def main():

    df = load_data()

    df = add_time_period(df)

    topic_trends = calculate_topic_trends(df)

    topic_trends = add_topic_share(
        topic_trends
    )

    negative_trends = (
        calculate_negative_trends(df)
    )

    negative_trends = calculate_growth(
        negative_trends
    )

    show_recent_trends(
        negative_trends
    )

    save_results(
        topic_trends,
        negative_trends,
    )


if __name__ == "__main__":
    main()

