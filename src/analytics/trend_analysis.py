import pandas as pd


INPUT_PATH = "data/processed/reviews_with_topics_1m.parquet"

MONTHLY_OUTPUT = "data/processed/monthly_topic_trends.parquet"

LATEST_OUTPUT = "data/processed/latest_topic_trends.parquet"

START_DATE = "2018-01-01"
END_DATE = "2022-12-31"

MIN_PREVIOUS_COMPLAINTS = 20

def load_data():
    print("Loading topic-enriched reviews...")

    df = pd.read_parquet(INPUT_PATH)

    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["review_date", "topic"]
    )

    df = df[
        (df["review_date"] >= START_DATE)
        & (df["review_date"] <= END_DATE)
    ].copy()

    print(f"Trend-analysis reviews: {len(df):,}")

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
def add_complaint_flag(df):
    df["is_complaint"] = (
        df["rating"] <= 2
    )

    df["month"] = (
        df["review_date"]
        .dt.to_period("M")
    )

    return df
def calculate_monthly_trends(df):

    monthly = (
        df.groupby(
            ["month", "topic"]
        )
        .agg(
            review_count=(
                "review_id",
                "count",
            ),
            complaint_count=(
                "is_complaint",
                "sum",
            ),
        )
        .reset_index()
    )

    monthly["complaint_rate"] = (
        monthly["complaint_count"]
        / monthly["review_count"]
    )

    return monthly
def calculate_changes(monthly):

    monthly = monthly.sort_values(
        ["topic", "month"]
    ).copy()

    grouped = monthly.groupby("topic")

    monthly["previous_complaints"] = (
        grouped["complaint_count"]
        .shift(1)
    )

    monthly["previous_rate"] = (
        grouped["complaint_rate"]
        .shift(1)
    )

    monthly["complaint_change"] = (
        monthly["complaint_count"]
        - monthly["previous_complaints"]
    )

    monthly["growth_rate"] = (
        monthly["complaint_change"]
        / monthly["previous_complaints"]
    )

    monthly["rate_change"] = (
        monthly["complaint_rate"]
        - monthly["previous_rate"]
    )

    return monthly

def classify_trend(row):

    if pd.isna(row["growth_rate"]):
        return "insufficient_history"

    if (
        row["previous_complaints"]
        < MIN_PREVIOUS_COMPLAINTS
    ):
        return "low_volume"

    growth = row["growth_rate"]
    rate_change = row["rate_change"]

    if (
        growth >= 0.20
        and rate_change >= 0.02
    ):
        return "emerging"

    if (
        growth <= -0.20
        and rate_change <= -0.02
    ):
        return "declining"

    return "stable"
def add_trend_labels(monthly):

    monthly["trend"] = monthly.apply(
        classify_trend,
        axis=1,
    )

    return monthly
def get_latest_trends(monthly):

    latest_month = monthly["month"].max()

    latest = monthly[
        monthly["month"] == latest_month
    ].copy()

    latest = latest.sort_values(
        [
            "trend",
            "growth_rate",
        ],
        ascending=[
            True,
            False,
        ],
    )

    return latest_month, latest

def display_latest_trends(
    latest_month,
    latest,
):

    print("\n" + "=" * 85)

    print(
        f"CUSTOMER ISSUE TREND REPORT — "
        f"{latest_month}"
    )

    print("=" * 85)

    for _, row in latest.iterrows():

        growth = row["growth_rate"]

        if pd.isna(growth):
            growth_text = "N/A"
        else:
            growth_text = (
                f"{growth * 100:+.1f}%"
            )

        rate_change = row["rate_change"]

        if pd.isna(rate_change):
            rate_text = "N/A"
        else:
            rate_text = (
                f"{rate_change * 100:+.1f} pp"
            )

        print(
            f"\n{row['topic']}"
        )

        print(
            f"  Reviews: "
            f"{int(row['review_count']):,}"
        )

        print(
            f"  Complaints: "
            f"{int(row['complaint_count']):,}"
        )

        print(
            f"  Complaint rate: "
            f"{row['complaint_rate']:.1%}"
        )

        print(
            f"  Complaint growth: "
            f"{growth_text}"
        )

        print(
            f"  Rate change: "
            f"{rate_text}"
        )

        print(
            f"  Trend: "
            f"{row['trend'].upper()}"
        )
def save_results(
    monthly,
    latest,
):

    monthly.to_parquet(
        MONTHLY_OUTPUT,
        index=False,
    )

    latest.to_parquet(
        LATEST_OUTPUT,
        index=False,
    )

    print(
        f"\nSaved monthly trends to:"
        f"\n{MONTHLY_OUTPUT}"
    )

    print(
        f"\nSaved latest trends to:"
        f"\n{LATEST_OUTPUT}"
    )


def main():

    df = load_data()

    df = add_complaint_flag(df)

    monthly = calculate_monthly_trends(
        df
    )

    monthly = calculate_changes(
        monthly
    )

    monthly = add_trend_labels(
        monthly
    )

    latest_month, latest = (
        get_latest_trends(monthly)
    )

    display_latest_trends(
        latest_month,
        latest,
    )

    save_results(
        monthly,
        latest,
    )


if __name__ == "__main__":
    main()