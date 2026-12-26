import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==================================================
# 1. DATASET OVERVIEW
# ==================================================

def dataset_overview(df):

    overview = {
        "total_records": len(df),
        "total_states": df["state"].nunique(),
        "total_districts": (
            df[["state", "district"]]
            .drop_duplicates()
            .shape[0]
        ),
        "total_markets": (
            df[["state", "district", "market"]]
            .drop_duplicates()
            .shape[0]
        ),
        "total_commodities": df["commodity"].nunique(),
        "total_varieties": df["variety"].nunique(),
        "total_grades": df["grade"].nunique(),
        "total_dates": df["arrival_date"].nunique()
    }

    return overview


# ==================================================
# 2. COMMODITY-WISE ANALYSIS
# ==================================================

def commodity_analysis(df):

    result = df.groupby("commodity").agg(

        total_records=("modal_price", "count"),

        average_price=("modal_price", "mean"),

        median_price=("modal_price", "median"),

        minimum_price=("min_price", "min"),

        maximum_price=("max_price", "max"),

        std_price=("modal_price", "std"),

        average_spread=("price_spread", "mean"),

        average_spread_pct=("price_spread_pct", "mean"),

        total_states=("state", "nunique")

    ).reset_index()

    # Coefficient of variation
    result["coefficient_of_variation"] = (
        result["std_price"] /
        result["average_price"]
    ) * 100

    result = result.round(2)

    return result.sort_values(
        "total_records",
        ascending=False
    )


# ==================================================
# 3. STATE-WISE ANALYSIS
# ==================================================

def state_analysis(df, commodity, variety=None, grade=None):

    filtered_df = filter_commodity(
        df, commodity, variety, grade
    )

    result = filtered_df.groupby("state").agg(

        total_records=("modal_price", "count"),

        average_price=("modal_price", "mean"),

        median_price=("modal_price", "median"),

        minimum_price=("min_price", "min"),

        maximum_price=("max_price", "max"),

        std_price=("modal_price", "std"),

        average_spread=("price_spread", "mean")

    ).reset_index()

    return result.round(2).sort_values(
        "average_price",
        ascending=False
    )


# ==================================================
# 4. MARKET-WISE ANALYSIS
# ==================================================

def market_analysis(df, commodity, variety=None, grade=None):

    filtered_df = filter_commodity(
        df, commodity, variety, grade
    )

    result = filtered_df.groupby(
        ["state", "district", "market"]
    ).agg(

        total_records=("modal_price", "count"),

        average_price=("modal_price", "mean"),

        median_price=("modal_price", "median"),

        minimum_price=("min_price", "min"),

        maximum_price=("max_price", "max"),

        average_spread=("price_spread", "mean")

    ).reset_index()

    return result.round(2).sort_values(
        "average_price",
        ascending=False
    )


# ==================================================
# 5. COMMODITY FILTER
# ==================================================

def filter_commodity(
    df, commodity, variety=None, grade=None
):

    filtered_df = df[
        df["commodity"] == commodity
    ].copy()

    if variety is not None:

        filtered_df = filtered_df[
            filtered_df["variety"] == variety
        ]

    if grade is not None:

        filtered_df = filtered_df[
            filtered_df["grade"] == grade
        ]

    return filtered_df


# ==================================================
# 6. PRICE SPREAD ANALYSIS
# ==================================================

def price_spread_analysis(df):

    result = df.groupby(
        ["commodity", "variety", "grade"]
    ).agg(

        total_records=("modal_price", "count"),

        average_price=("modal_price", "mean"),

        average_spread=("price_spread", "mean"),

        maximum_spread=("price_spread", "max"),

        average_spread_pct=("price_spread_pct", "mean")

    ).reset_index()

    # Avoid drawing conclusions from very small groups
    result = result[result["total_records"] >= 5]

    return result.round(2).sort_values(
        "average_spread_pct",
        ascending=False
    )


# ==================================================
# 7. CORRELATION ANALYSIS
# ==================================================

def correlation_analysis(df):

    numeric_columns = [
        "min_price",
        "max_price",
        "modal_price",
        "price_spread",
        "price_spread_pct"
    ]

    correlation_matrix = df[
        numeric_columns
    ].corr()

    return correlation_matrix.round(3)


# ==================================================
# 8. OUTLIER DETECTION USING IQR
# ==================================================

def detect_outliers(df):

    result = df.copy()

    # Detect outliers within comparable groups
    group_columns = [
        "commodity",
        "variety",
        "grade"
    ]

    grouped = result.groupby(
        group_columns
    )["modal_price"]

    result["group_size"] = grouped.transform("count")

    result["q1"] = grouped.transform(
        lambda x: x.quantile(0.25)
    )

    result["q3"] = grouped.transform(
        lambda x: x.quantile(0.75)
    )

    result["iqr"] = (
        result["q3"] - result["q1"]
    )

    result["lower_bound"] = (
        result["q1"] - 1.5 * result["iqr"]
    )

    result["upper_bound"] = (
        result["q3"] + 1.5 * result["iqr"]
    )

    # Only evaluate sufficiently large groups
    result["outlier_evaluated"] = (
        (result["group_size"] >= 10) &
        (result["iqr"] > 0)
    )

    result["is_outlier"] = (

        result["outlier_evaluated"] &

        (
            (result["modal_price"] <
             result["lower_bound"]) |

            (result["modal_price"] >
             result["upper_bound"])
        )
    )

    outliers = result[
        result["is_outlier"]
    ].copy()

    return result, outliers


# ==================================================
# 9. STATE-COMMODITY PIVOT TABLE
# ==================================================

def create_pivot_table(df):

    pivot = pd.pivot_table(

        df,

        values="modal_price",

        index="state",

        columns="commodity",

        aggfunc="mean"

    )

    return pivot.round(2)


# ==================================================
# 10. AUTOMATED INSIGHTS
# ==================================================

def generate_insights(
    df, commodity, variety=None, grade=None
):

    insights = []

    overview = dataset_overview(df)

    insights.append(
        f"The dataset contains "
        f"{overview['total_records']:,} records "
        f"across {overview['total_states']} states "
        f"and {overview['total_markets']:,} markets."
    )

    commodity_stats = commodity_analysis(df)

    if not commodity_stats.empty:

        most_reported = commodity_stats.iloc[0]

        insights.append(
            f"{most_reported['commodity']} is the "
            f"most frequently reported commodity "
            f"with {most_reported['total_records']} "
            f"records."
        )

    filtered = filter_commodity(
        df, commodity, variety, grade
    )

    if not filtered.empty:

        insights.append(
            f"The selected commodity, {commodity}, "
            f"has an average reported modal price "
            f"of {filtered['modal_price'].mean():,.2f}."
        )

    state_stats = state_analysis(
        df, commodity, variety, grade
    )

    # Require at least five observations per state
    state_stats = state_stats[
        state_stats["total_records"] >= 5
    ]

    if len(state_stats) >= 2:

        highest = state_stats.iloc[0]
        lowest = state_stats.iloc[-1]

        difference = (
            highest["average_price"] -
            lowest["average_price"]
        )

        insights.append(
            f"For the selected commodity group, "
            f"{highest['state']} has the highest "
            f"average reported modal price "
            f"({highest['average_price']:,.2f}), "
            f"while {lowest['state']} has the lowest "
            f"({lowest['average_price']:,.2f})."
        )

        insights.append(
            f"The difference between these state "
            f"averages is {difference:,.2f}."
        )

    _, outliers = detect_outliers(df)

    insights.append(
        f"{len(outliers)} records were flagged "
        f"as potential price outliers using "
        f"commodity-variety-grade IQR analysis."
    )

    if overview["total_dates"] == 1:

        insights.append(
            "The dataset represents a single-day "
            "snapshot. Historical price trends "
            "cannot be established."
        )

    return insights


# ==================================================
# 11. VISUALISATIONS
# ==================================================

def generate_visualizations(
    df,
    commodity,
    variety,
    grade,
    output_dir
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    selected_df = filter_commodity(
        df, commodity, variety, grade
    )

    if selected_df.empty:

        print("No data for selected commodity.")
        return

    # ----------------------------------------------
    # Chart 1: Top 10 most reported commodities
    # ----------------------------------------------

    top_commodities = (
        df["commodity"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_commodities.columns = [
        "commodity",
        "records"
    ]

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=top_commodities,
        x="records",
        y="commodity",
        color="steelblue"
    )

    plt.title("Top 10 Most Reported Commodities")
    plt.xlabel("Number of Records")
    plt.ylabel("Commodity")
    plt.tight_layout()

    plt.savefig(
        output_dir / "top_commodities.png",
        dpi=150
    )

    plt.close()


    # ----------------------------------------------
    # Chart 2: State-wise price comparison
    # ----------------------------------------------

    state_stats = state_analysis(
        df, commodity, variety, grade
    )

    state_stats = state_stats[
        state_stats["total_records"] >= 5
    ].head(15)

    if not state_stats.empty:

        plt.figure(figsize=(12, 7))

        sns.barplot(
            data=state_stats,
            x="average_price",
            y="state",
            color="teal"
        )

        plt.title(
            f"Average Modal Price by State: "
            f"{commodity} - {variety} - {grade}"
        )

        plt.xlabel("Average Modal Price")
        plt.ylabel("State")
        plt.tight_layout()

        plt.savefig(
            output_dir / "state_price_comparison.png",
            dpi=150
        )

        plt.close()


    # ----------------------------------------------
    # Chart 3: Price distribution
    # ----------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=selected_df,
        x="modal_price",
        bins=30,
        kde=selected_df["modal_price"].nunique() > 1,
        color="steelblue"
    )

    plt.title(
        f"Modal Price Distribution: {commodity}"
    )

    plt.xlabel("Modal Price")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        output_dir / "price_distribution.png",
        dpi=150
    )

    plt.close()


    # ----------------------------------------------
    # Chart 4: State-wise boxplot
    # ----------------------------------------------

    state_counts = selected_df[
        "state"
    ].value_counts()

    selected_states = state_counts[
        state_counts >= 5
    ].head(10).index

    boxplot_df = selected_df[
        selected_df["state"].isin(selected_states)
    ]

    if not boxplot_df.empty:

        plt.figure(figsize=(12, 7))

        sns.boxplot(
            data=boxplot_df,
            x="modal_price",
            y="state",
            color="skyblue"
        )

        plt.title(
            f"Price Distribution Across States: "
            f"{commodity}"
        )

        plt.xlabel("Modal Price")
        plt.ylabel("State")
        plt.tight_layout()

        plt.savefig(
            output_dir / "state_price_boxplot.png",
            dpi=150
        )

        plt.close()


    # ----------------------------------------------
    # Chart 5: Correlation heatmap
    # ----------------------------------------------

    correlation = correlation_analysis(
        selected_df
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        linewidths=0.5
    )

    plt.title(
        f"Price Correlation Matrix: {commodity}"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "correlation_heatmap.png",
        dpi=150
    )

    plt.close()


    # ----------------------------------------------
    # Chart 6: Minimum vs Maximum Price
    # ----------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=selected_df,
        x="min_price",
        y="max_price",
        alpha=0.6
    )

    plt.title(
        f"Minimum vs Maximum Price: {commodity}"
    )

    plt.xlabel("Minimum Price")
    plt.ylabel("Maximum Price")
    plt.tight_layout()

    plt.savefig(
        output_dir / "min_max_scatter.png",
        dpi=150
    )

    plt.close()


    # ----------------------------------------------
    # Chart 7: Price spread analysis
    # ----------------------------------------------

    spread_stats = price_spread_analysis(df)

    spread_stats = spread_stats.head(10).copy()

    if not spread_stats.empty:

        spread_stats["commodity_group"] = (
            spread_stats["commodity"] + " | " +
            spread_stats["variety"] + " | " +
            spread_stats["grade"]
        )

        plt.figure(figsize=(13, 7))

        sns.barplot(
            data=spread_stats,
            x="average_spread_pct",
            y="commodity_group",
            color="coral"
        )

        plt.title(
            "Top Commodity Groups by "
            "Relative Price Spread"
        )

        plt.xlabel("Average Relative Price Spread (%)")
        plt.ylabel("Commodity Group")
        plt.tight_layout()

        plt.savefig(
            output_dir / "price_spread_analysis.png",
            dpi=150
        )

        plt.close()


    print(
        f"\nVisualisations saved in: {output_dir}"
    )


# ==================================================
# 12. MAIN FUNCTION
# ==================================================

def main():

    project_root = (
        Path(__file__).resolve().parent.parent
    )

    input_path = (
        project_root /
        "data/processed/cleaned_mandi_prices.csv"
    )

    output_dir = (
        project_root / "reports/eda"
    )

    charts_dir = output_dir / "charts"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    charts_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load cleaned dataset
    df = pd.read_csv(
        input_path,
        parse_dates=["arrival_date"]
    )

    if df.empty:

        print("Cleaned dataset is empty.")
        return

    print("=" * 60)
    print("MANDIIQ - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)


    # ----------------------------------------------
    # Select the most reported comparable group
    # ----------------------------------------------

    selected_group = (
        df.groupby(
            ["commodity", "variety", "grade"]
        )
        .size()
        .sort_values(ascending=False)
        .index[0]
    )

    commodity, variety, grade = selected_group

    print("\nSelected Commodity:", commodity)
    print("Selected Variety:", variety)
    print("Selected Grade:", grade)


    # ----------------------------------------------
    # Dataset overview
    # ----------------------------------------------

    overview = dataset_overview(df)

    print("\nDATASET OVERVIEW")

    for key, value in overview.items():

        print(f"{key}: {value}")

    pd.DataFrame([overview]).to_csv(
        output_dir / "dataset_overview.csv",
        index=False
    )


    # ----------------------------------------------
    # Commodity analysis
    # ----------------------------------------------

    commodity_stats = commodity_analysis(df)

    print("\nCOMMODITY ANALYSIS")
    print(commodity_stats.head(10).to_string(index=False))

    commodity_stats.to_csv(
        output_dir / "commodity_analysis.csv",
        index=False
    )


    # ----------------------------------------------
    # State analysis
    # ----------------------------------------------

    state_stats = state_analysis(
        df, commodity, variety, grade
    )

    print("\nSTATE-WISE ANALYSIS")
    print(state_stats.head(10).to_string(index=False))

    state_stats.to_csv(
        output_dir / "state_analysis.csv",
        index=False
    )


    # ----------------------------------------------
    # Market analysis
    # ----------------------------------------------

    market_stats = market_analysis(
        df, commodity, variety, grade
    )

    print("\nMARKET-WISE ANALYSIS")
    print(market_stats.head(10).to_string(index=False))

    market_stats.to_csv(
        output_dir / "market_analysis.csv",
        index=False
    )


    # ----------------------------------------------
    # Price spread analysis
    # ----------------------------------------------

    spread_stats = price_spread_analysis(df)

    spread_stats.to_csv(
        output_dir / "price_spread_analysis.csv",
        index=False
    )


    # ----------------------------------------------
    # Correlation analysis
    # ----------------------------------------------

    selected_df = filter_commodity(
        df, commodity, variety, grade
    )

    correlation = correlation_analysis(
        selected_df
    )

    print("\nCORRELATION MATRIX")
    print(correlation)

    correlation.to_csv(
        output_dir / "correlation_matrix.csv"
    )


    # ----------------------------------------------
    # Outlier detection
    # ----------------------------------------------

    flagged_df, outliers = detect_outliers(df)

    print("\nOUTLIER ANALYSIS")

    print(
        "Records evaluated:",
        flagged_df["outlier_evaluated"].sum()
    )

    print("Potential outliers:", len(outliers))

    outliers.to_csv(
        output_dir / "outlier_records.csv",
        index=False
    )


    # ----------------------------------------------
    # Pivot table
    # ----------------------------------------------

    pivot = create_pivot_table(df)

    pivot.to_csv(
        output_dir / "state_commodity_pivot.csv"
    )


    # ----------------------------------------------
    # Automated insights
    # ----------------------------------------------

    insights = generate_insights(
        df, commodity, variety, grade
    )

    print("\nKEY ANALYTICAL INSIGHTS")

    for index, insight in enumerate(insights, 1):

        print(f"{index}. {insight}")

    with open(
        output_dir / "insights.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(
                f"{i}. {insight}"
                for i, insight in enumerate(insights, 1)
            )
        )


    # ----------------------------------------------
    # Generate charts
    # ----------------------------------------------

    generate_visualizations(
        df,
        commodity,
        variety,
        grade,
        charts_dir
    )

    print("\nEDA completed successfully!")
    print(f"Reports saved in: {output_dir}")


if __name__ == "__main__":

    main()