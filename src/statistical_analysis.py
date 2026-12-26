import pandas as pd
import numpy as np

from scipy import stats
from pathlib import Path


ALPHA = 0.05
MIN_GROUP_SIZE = 10


# ==================================================
# 1. DESCRIPTIVE STATISTICS
# ==================================================

def descriptive_statistics(df):

    price_columns = [
        "min_price",
        "max_price",
        "modal_price",
        "price_spread",
        "price_spread_pct"
    ]

    result = df[price_columns].describe().T

    result["variance"] = (
        df[price_columns].var()
    )

    result["skewness"] = (
        df[price_columns].skew()
    )

    result["kurtosis"] = (
        df[price_columns].kurt()
    )

    result["iqr"] = (
        result["75%"] - result["25%"]
    )

    result["coefficient_of_variation"] = (
        result["std"] /
        result["mean"].replace(0, np.nan)
    ) * 100

    return result.round(4)


# ==================================================
# 2. SELECT COMPARABLE COMMODITY GROUP
# ==================================================

def select_comparable_group(df):

    group_columns = [
        "commodity",
        "variety",
        "grade"
    ]

    counts = (
        df.groupby(group_columns + ["state"])
        .size()
        .reset_index(name="records")
    )

    eligible = counts[
        counts["records"] >= MIN_GROUP_SIZE
    ]

    # Find commodity groups represented
    # in at least two eligible states

    candidates = (
        eligible.groupby(group_columns)
        .agg(
            total_states=("state", "nunique"),
            total_records=("records", "sum")
        )
        .reset_index()
    )

    candidates = candidates[
        candidates["total_states"] >= 2
    ]

    if candidates.empty:
        return None, pd.DataFrame()

    selected = candidates.sort_values(
        ["total_states", "total_records"],
        ascending=False
    ).iloc[0]

    commodity = selected["commodity"]
    variety = selected["variety"]
    grade = selected["grade"]

    filtered = df[
        (df["commodity"] == commodity) &
        (df["variety"] == variety) &
        (df["grade"] == grade)
    ].copy()

    return {
        "commodity": commodity,
        "variety": variety,
        "grade": grade
    }, filtered


# ==================================================
# 3. CONFIDENCE INTERVAL
# ==================================================

def confidence_interval(
    values,
    confidence=0.95
):

    values = np.asarray(
        values.dropna(),
        dtype=float
    )

    n = len(values)

    if n < 2:
        return None

    mean = np.mean(values)

    std = np.std(
        values,
        ddof=1
    )

    standard_error = std / np.sqrt(n)

    critical_value = stats.t.ppf(
        (1 + confidence) / 2,
        df=n - 1
    )

    margin_of_error = (
        critical_value * standard_error
    )

    return {
        "sample_size": n,
        "mean": round(float(mean), 4),
        "standard_deviation": round(float(std), 4),
        "standard_error": round(
            float(standard_error), 4
        ),
        "confidence_level": confidence,
        "lower_bound": round(
            float(mean - margin_of_error), 4
        ),
        "upper_bound": round(
            float(mean + margin_of_error), 4
        )
    }


# ==================================================
# 4. STATE-WISE CONFIDENCE INTERVALS
# ==================================================

def state_confidence_intervals(df):

    results = []

    for state, group in df.groupby("state"):

        if len(group) < MIN_GROUP_SIZE:
            continue

        interval = confidence_interval(
            group["modal_price"]
        )

        if interval is not None:

            interval["state"] = state

            results.append(interval)

    result = pd.DataFrame(results)

    if not result.empty:

        result = result.sort_values(
            "mean",
            ascending=False
        )

    return result


# ==================================================
# 5. CORRELATION ANALYSIS
# ==================================================

def correlation_tests(df):

    column_pairs = [
        ("min_price", "max_price"),
        ("min_price", "modal_price"),
        ("max_price", "modal_price"),
        ("modal_price", "price_spread")
    ]

    results = []

    for col1, col2 in column_pairs:

        pair = df[[col1, col2]].dropna()

        if len(pair) < 3:
            continue

        if (
            pair[col1].nunique() < 2 or
            pair[col2].nunique() < 2
        ):
            continue

        pearson_r, pearson_p = stats.pearsonr(
            pair[col1],
            pair[col2]
        )

        spearman_r, spearman_p = stats.spearmanr(
            pair[col1],
            pair[col2]
        )

        results.append({
            "variable_1": col1,
            "variable_2": col2,
            "sample_size": len(pair),
            "pearson_correlation": pearson_r,
            "pearson_p_value": pearson_p,
            "spearman_correlation": spearman_r,
            "spearman_p_value": spearman_p
        })

    return pd.DataFrame(results)


# ==================================================
# 6. PREPARE STATE GROUPS
# ==================================================

def get_state_groups(df):

    groups = {}

    for state, group in df.groupby("state"):

        values = (
            group["modal_price"]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) >= MIN_GROUP_SIZE:

            groups[state] = values

    return groups


# ==================================================
# 7. NORMALITY TEST
# ==================================================

def normality_tests(groups):

    results = []

    for state, values in groups.items():

        if np.std(values) == 0:

            results.append({
                "state": state,
                "sample_size": len(values),
                "test_statistic": np.nan,
                "p_value": np.nan,
                "conclusion": "Constant values"
            })

            continue

        # Shapiro-Wilk is limited to 5000 observations
        # here for reliable p-value interpretation

        sample = values

        if len(values) > 5000:

            rng = np.random.default_rng(42)

            sample = rng.choice(
                values,
                size=5000,
                replace=False
            )

        statistic, p_value = stats.shapiro(sample)

        results.append({
            "state": state,
            "sample_size": len(sample),
            "test_statistic": statistic,
            "p_value": p_value,
            "conclusion": (
                "Reject normality"
                if p_value < ALPHA
                else "Normality not rejected"
            )
        })

    return pd.DataFrame(results)


# ==================================================
# 8. LEVENE'S TEST
# ==================================================

def variance_test(groups):

    if len(groups) < 2:
        return None

    statistic, p_value = stats.levene(
        *groups.values(),
        center="median"
    )

    if not np.isfinite(p_value):

        conclusion = "Test inconclusive"

    else:

        conclusion = (
            "Reject equal variances"
            if p_value < ALPHA
            else "Equal variances not rejected"
        )

    return {
        "test": "Levene's Test",
        "number_of_groups": len(groups),
        "test_statistic": statistic,
        "p_value": p_value,
        "conclusion": conclusion
    }


# ==================================================
# 9. EFFECT SIZE - COHEN'S D
# ==================================================

def cohens_d(group1, group2):

    n1 = len(group1)
    n2 = len(group2)

    variance1 = np.var(group1, ddof=1)
    variance2 = np.var(group2, ddof=1)

    pooled_variance = (

        (n1 - 1) * variance1 +

        (n2 - 1) * variance2

    ) / (n1 + n2 - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std == 0:
        return np.nan

    effect_size = (

        np.mean(group1) -
        np.mean(group2)

    ) / pooled_std

    return float(effect_size)


# ==================================================
# 10. WELCH'S T-TEST
# ==================================================

def welch_t_test(groups):

    if len(groups) < 2:
        return None

    # Select two states with the largest sample sizes
    # rather than selecting based on price differences

    selected_states = sorted(
        groups,
        key=lambda state: len(groups[state]),
        reverse=True
    )[:2]

    state1, state2 = selected_states

    group1 = groups[state1]
    group2 = groups[state2]

    statistic, p_value = stats.ttest_ind(
        group1,
        group2,
        equal_var=False
    )

    if not np.isfinite(p_value):

        conclusion = "Test inconclusive"

    else:

        conclusion = (
            "Reject equal mean prices"
            if p_value < ALPHA
            else "Equal mean prices not rejected"
        )

    return {
        "test": "Welch's Independent T-Test",
        "state_1": state1,
        "state_2": state2,
        "sample_size_1": len(group1),
        "sample_size_2": len(group2),
        "mean_price_1": np.mean(group1),
        "mean_price_2": np.mean(group2),
        "mean_difference": (
            np.mean(group1) - np.mean(group2)
        ),
        "test_statistic": statistic,
        "p_value": p_value,
        "cohens_d": cohens_d(group1, group2),
        "conclusion": conclusion
    }


# ==================================================
# 11. ANOVA
# ==================================================

def anova_test(groups):

    if len(groups) < 3:
        return None

    samples = list(groups.values())

    statistic, p_value = stats.f_oneway(
        *samples
    )

    if not np.isfinite(p_value):

        conclusion = "Test inconclusive"

    else:

        conclusion = (
            "Reject equality of all group means"
            if p_value < ALPHA
            else "Equal group means not rejected"
        )

    # Eta squared effect size

    all_values = np.concatenate(samples)

    grand_mean = np.mean(all_values)

    ss_between = sum(

        len(group) *
        (np.mean(group) - grand_mean) ** 2

        for group in samples
    )

    ss_total = np.sum(
        (all_values - grand_mean) ** 2
    )

    eta_squared = (
        ss_between / ss_total
        if ss_total > 0
        else np.nan
    )

    return {
        "test": "One-Way ANOVA",
        "number_of_groups": len(groups),
        "states": ", ".join(groups.keys()),
        "test_statistic": statistic,
        "p_value": p_value,
        "eta_squared": eta_squared,
        "conclusion": conclusion
    }


# ==================================================
# 12. KRUSKAL-WALLIS TEST
# ==================================================

def kruskal_wallis_test(groups):

    if len(groups) < 3:
        return None

    samples = list(groups.values())

    all_values = np.concatenate(samples)

    if np.unique(all_values).size < 2:
        return None

    statistic, p_value = stats.kruskal(
        *samples
    )

    n = len(all_values)
    k = len(samples)

    epsilon_squared = max(
        0,
        (statistic - k + 1) / (n - k)
    )

    return {
        "test": "Kruskal-Wallis Test",
        "number_of_groups": k,
        "sample_size": n,
        "test_statistic": statistic,
        "p_value": p_value,
        "epsilon_squared": epsilon_squared,
        "conclusion": (
            "Evidence of differences between groups"
            if p_value < ALPHA
            else "Group differences not established"
        )
    }


# ==================================================
# 13. COMPLETE STATISTICAL ANALYSIS
# ==================================================

def run_statistical_analysis(df):

    selection, selected_df = (
        select_comparable_group(df)
    )

    if selection is None:

        return {
            "selection": None,
            "message": (
                "Insufficient comparable observations "
                "for state-level hypothesis testing."
            )
        }

    groups = get_state_groups(selected_df)

    # Aggregate repeated market observations
    # to reduce within-market dependence
    market_df = (
        selected_df.groupby(
            ["state", "district", "market"],
            as_index=False
        )["modal_price"]
        .mean()
    )

    market_groups = get_state_groups(market_df)

    descriptive = descriptive_statistics(
        selected_df
    )

    correlations = correlation_tests(
        selected_df
    )

    confidence_intervals = (
        state_confidence_intervals(market_df)
    )

    normality = normality_tests(
        market_groups
    )

    variance = variance_test(
        market_groups
    )

    t_test = welch_t_test(
        market_groups
    )

    anova = anova_test(
        market_groups
    )

    kruskal = kruskal_wallis_test(
        market_groups
    )

    return {
        "selection": selection,
        "selected_records": len(selected_df),
        "eligible_states": list(market_groups.keys()),
        "descriptive_statistics": descriptive,
        "correlation_tests": correlations,
        "confidence_intervals": confidence_intervals,
        "normality_tests": normality,
        "variance_test": variance,
        "welch_t_test": t_test,
        "anova_test": anova,
        "kruskal_wallis_test": kruskal
    }


# ==================================================
# 14. GENERATE STATISTICAL INSIGHTS
# ==================================================

def generate_statistical_insights(results):

    insights = []

    selection = results.get("selection")

    if selection is None:

        return [results["message"]]

    insights.append(
        f"Statistical analysis was performed for "
        f"{selection['commodity']}, "
        f"variety {selection['variety']}, "
        f"grade {selection['grade']}."
    )

    insights.append(
        f"The selected group contains "
        f"{results['selected_records']} records."
    )

    insights.append(
        f"{len(results['eligible_states'])} states "
        f"have at least {MIN_GROUP_SIZE} distinct "
        f"market observations."
    )

    t_test = results.get("welch_t_test")

    if t_test is not None:

        insights.append(
            f"Welch's t-test compared "
            f"{t_test['state_1']} and "
            f"{t_test['state_2']}. "
            f"P-value: {t_test['p_value']:.4g}. "
            f"{t_test['conclusion']}."
        )

    anova = results.get("anova_test")

    if anova is not None:

        insights.append(
            f"One-way ANOVA produced "
            f"a p-value of "
            f"{anova['p_value']:.4g}. "
            f"{anova['conclusion']}."
        )

    kruskal = results.get(
        "kruskal_wallis_test"
    )

    if kruskal is not None:

        insights.append(
            f"Kruskal-Wallis test produced "
            f"a p-value of "
            f"{kruskal['p_value']:.4g}. "
            f"{kruskal['conclusion']}."
        )

    insights.append(
        "The results are exploratory and depend "
        "on sampling and independence assumptions."
    )

    insights.append(
        "The dataset represents a single-day "
        "snapshot. Results do not establish "
        "causality or historical price trends."
    )

    return insights


# ==================================================
# 15. MAIN FUNCTION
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

        project_root /

        "reports/statistical_analysis"

    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        input_path,
        parse_dates=["arrival_date"]
    )

    if df.empty:

        print("Dataset is empty.")
        return

    print("=" * 60)
    print("MANDIIQ - STATISTICAL ANALYSIS")
    print("=" * 60)

    results = run_statistical_analysis(df)

    if results["selection"] is None:

        print(results["message"])
        return

    print("\nSELECTED COMMODITY GROUP")

    for key, value in results["selection"].items():

        print(f"{key}: {value}")

    pd.DataFrame(
        [results["selection"]]
    ).to_csv(
        output_dir / "selected_group.csv",
        index=False
    )

    # Save DataFrame-based results

    dataframe_keys = [
        "descriptive_statistics",
        "correlation_tests",
        "confidence_intervals",
        "normality_tests"
    ]

    for key in dataframe_keys:

        result = results[key]

        print(f"\n{key.upper()}")
        print(result)

        result.to_csv(
            output_dir / f"{key}.csv",
            index=(key == "descriptive_statistics")
        )

    # Save hypothesis test results

    test_keys = [
        "variance_test",
        "welch_t_test",
        "anova_test",
        "kruskal_wallis_test"
    ]

    for key in test_keys:

        result = results.get(key)

        if result is None:

            print(
                f"\n{key}: Insufficient data"
            )

            continue

        print(f"\n{key.upper()}")

        for field, value in result.items():

            print(f"{field}: {value}")

        pd.DataFrame([result]).to_csv(
            output_dir / f"{key}.csv",
            index=False
        )

    # Generate analytical insights

    insights = generate_statistical_insights(
        results
    )

    print("\nSTATISTICAL INSIGHTS")

    for i, insight in enumerate(insights, 1):

        print(f"{i}. {insight}")

    with open(
        output_dir / "statistical_insights.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(
                f"{i}. {insight}"
                for i, insight in enumerate(
                    insights, 1
                )
            )
        )

    print("\nStatistical analysis completed!")

    print(f"Reports saved in: {output_dir}")


if __name__ == "__main__":

    main()