import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

from src.data_cleaning import clean_data

from src.eda import (
    dataset_overview,
    commodity_analysis,
    state_analysis,
    market_analysis,
    detect_outliers,
    correlation_analysis,
    generate_insights
)

from src.statistical_analysis import (
    run_statistical_analysis,
    generate_statistical_insights
)

from src.predictive_model import (
    load_model,
    predict_price
)


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data/processed/cleaned_mandi_prices.csv"

REPORTS_PATH = ROOT / "reports"

MODEL_PATH = ROOT / "models/best_model.json"

COLORS = px.colors.qualitative.Safe


st.set_page_config(
    page_title="AgriPulse | Market Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid #DCE5DF;
    border-radius: 10px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    font-size: 28px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #DCE5DF;
}

.stButton > button {
    border-radius: 8px;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset(path, modified_time):
    return pd.read_csv(
        path,
        parse_dates=["arrival_date"]
    )


@st.cache_data
def process_uploaded_data(file_bytes, filename):
    from io import BytesIO

    if filename.lower().endswith(".csv"):
        raw_df = pd.read_csv(BytesIO(file_bytes))
    else:
        raw_df = pd.read_excel(BytesIO(file_bytes))

    return clean_data(raw_df)


@st.cache_data
def get_outliers(df):
    return detect_outliers(df)


@st.cache_data
def get_statistical_results(df):
    return run_statistical_analysis(df)


@st.cache_resource
def get_model(path, modified_time):
    return load_model(path)


def format_number(value):
    return f"{value:,.0f}"


def format_price(value):
    return f"₹{value:,.2f}"


def render_chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        font=dict(size=12),
        colorway=COLORS,
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_csv(df, filename, label):
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def filter_dataframe(df, column, label):
    options = sorted(
        df[column].dropna().unique().tolist()
    )

    selected = st.sidebar.multiselect(
        label,
        options,
        key=f"global_{column}"
    )

    if selected:
        return df[df[column].isin(selected)]

    return df


def select_comparable_commodity(df, key):
    commodities = sorted(
        df["commodity"].unique()
    )

    commodity = st.selectbox(
        "Commodity",
        commodities,
        key=f"{key}_commodity"
    )

    filtered = df[
        df["commodity"] == commodity
    ]

    varieties = sorted(
        filtered["variety"].unique()
    )

    variety = st.selectbox(
        "Variety",
        varieties,
        key=f"{key}_variety"
    )

    filtered = filtered[
        filtered["variety"] == variety
    ]

    grades = sorted(
        filtered["grade"].unique()
    )

    grade = st.selectbox(
        "Grade",
        grades,
        key=f"{key}_grade"
    )

    filtered = filtered[
        filtered["grade"] == grade
    ]

    return commodity, variety, grade, filtered


def render_overview(df):
    st.title("Executive Overview")

    st.caption(
        "Agricultural commodity prices and market coverage"
    )

    overview = dataset_overview(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        format_number(overview["total_records"])
    )

    c2.metric(
        "States",
        format_number(overview["total_states"])
    )

    c3.metric(
        "Markets",
        format_number(overview["total_markets"])
    )

    c4.metric(
        "Commodities",
        format_number(overview["total_commodities"])
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Districts",
        format_number(overview["total_districts"])
    )

    c2.metric(
        "Varieties",
        format_number(overview["total_varieties"])
    )

    c3.metric(
        "Grades",
        format_number(overview["total_grades"])
    )

    c4.metric(
        "Reporting Dates",
        overview["total_dates"]
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        counts = (
            df["commodity"]
            .value_counts()
            .head(10)
            .rename_axis("commodity")
            .reset_index(name="records")
        )

        fig = px.bar(
            counts.sort_values("records"),
            x="records",
            y="commodity",
            orientation="h",
            title="Top 10 Reported Commodities",
            color_discrete_sequence=["#16805D"]
        )

        render_chart(fig)

    with right:
        state_counts = (
            df["state"]
            .value_counts()
            .head(10)
            .rename_axis("state")
            .reset_index(name="records")
        )

        fig = px.bar(
            state_counts,
            x="state",
            y="records",
            title="State-wise Reporting Coverage",
            color_discrete_sequence=["#2563EB"]
        )

        render_chart(fig)

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            df,
            x="modal_price",
            nbins=50,
            title="Overall Modal Price Distribution",
            color_discrete_sequence=["#16805D"]
        )

        render_chart(fig)

    with right:
        grade_counts = (
            df["grade"]
            .value_counts()
            .rename_axis("grade")
            .reset_index(name="records")
        )

        fig = px.pie(
            grade_counts,
            names="grade",
            values="records",
            hole=0.5,
            title="Grade Distribution"
        )

        render_chart(fig)

    st.caption(
        "Record counts represent reporting coverage, "
        "not sales volume or consumer demand."
    )

    st.subheader("Market Records")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        df,
        "filtered_market_records.csv",
        "Download Filtered Records"
    )


def render_commodity_analytics(df):
    st.title("Commodity Analytics")

    st.caption(
        "Explore comparable commodity prices and price dispersion"
    )

    commodity, variety, grade, selected = (
        select_comparable_commodity(
            df,
            "commodity"
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average Modal Price",
        format_price(selected["modal_price"].mean())
    )

    c2.metric(
        "Median Modal Price",
        format_price(selected["modal_price"].median())
    )

    c3.metric(
        "Lowest Reported Price",
        format_price(selected["min_price"].min())
    )

    c4.metric(
        "Highest Reported Price",
        format_price(selected["max_price"].max())
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Price Spread",
        format_price(selected["price_spread"].mean())
    )

    c2.metric(
        "Average Spread %",
        f"{selected['price_spread_pct'].mean():.2f}%"
    )

    c3.metric(
        "Total Observations",
        len(selected)
    )

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            selected,
            x="modal_price",
            nbins=25,
            title=f"{commodity} Price Distribution",
            color_discrete_sequence=["#16805D"]
        )

        render_chart(fig)

    with right:
        fig = px.box(
            selected,
            x="state",
            y="modal_price",
            color="state",
            title="Price Distribution Across States"
        )

        fig.update_layout(showlegend=False)

        render_chart(fig)

    fig = px.scatter(
        selected,
        x="min_price",
        y="max_price",
        color="state",
        size="modal_price",
        hover_data=["market", "district"],
        title="Minimum vs Maximum Price"
    )

    render_chart(fig)

    st.subheader("Commodity Summary")

    summary = commodity_analysis(df)

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        summary,
        "commodity_analysis.csv",
        "Download Commodity Analysis"
    )

    st.subheader("Potential Price Anomalies")

    evaluated, outliers = get_outliers(selected)

    c1, c2 = st.columns(2)

    c1.metric(
        "Evaluated Records",
        int(evaluated["outlier_evaluated"].sum())
    )

    c2.metric(
        "Potential Outliers",
        len(outliers)
    )

    if outliers.empty:
        st.info(
            "No potential outliers were flagged "
            "among eligible observations."
        )
    else:
        columns = [
            "state",
            "district",
            "market",
            "commodity",
            "modal_price",
            "lower_bound",
            "upper_bound"
        ]

        st.dataframe(
            outliers[columns],
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "IQR-based anomalies are flagged for investigation, "
        "not automatically classified as incorrect prices."
    )


def render_regional_analysis(df):
    st.title("Regional Market Analysis")

    st.caption(
        "Compare prices across states, districts and markets"
    )

    commodity, variety, grade, selected = (
        select_comparable_commodity(
            df,
            "regional"
        )
    )

    states = state_analysis(
        df,
        commodity,
        variety,
        grade
    )

    markets = market_analysis(
        df,
        commodity,
        variety,
        grade
    )

    min_records = st.slider(
        "Minimum observations per state",
        min_value=1,
        max_value=20,
        value=5
    )

    eligible_states = states[
        states["total_records"] >= min_records
    ]

    if not eligible_states.empty:
        fig = px.bar(
            eligible_states.sort_values("average_price"),
            x="average_price",
            y="state",
            orientation="h",
            color="average_price",
            color_continuous_scale="Greens",
            hover_data=[
                "total_records",
                "median_price"
            ],
            title=f"State-wise Average Price — {commodity}"
        )

        render_chart(fig)

        highest = eligible_states.iloc[0]
        lowest = eligible_states.iloc[-1]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Highest Average Price",
            format_price(highest["average_price"]),
            highest["state"],
            delta_color="off"
        )

        c2.metric(
            "Lowest Average Price",
            format_price(lowest["average_price"]),
            lowest["state"],
            delta_color="off"
        )

        c3.metric(
            "Regional Price Difference",
            format_price(
                highest["average_price"] -
                lowest["average_price"]
            )
        )

    else:
        st.info(
            "No states meet the selected observation threshold."
        )

    st.subheader("State-wise Price Summary")

    st.dataframe(
        states,
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:
        top_markets = markets.head(10).copy()

        top_markets["market_label"] = (
            top_markets["market"] + ", " +
            top_markets["district"] + ", " +
            top_markets["state"]
        )

        fig = px.bar(
            top_markets.sort_values("average_price"),
            x="average_price",
            y="market_label",
            orientation="h",
            title="Top 10 Highest-priced Markets",
            color_discrete_sequence=["#16805D"]
        )

        render_chart(fig)

    with right:
        bottom_markets = (
            markets.sort_values("average_price")
            .head(10)
            .copy()
        )

        bottom_markets["market_label"] = (
            bottom_markets["market"] + ", " +
            bottom_markets["district"] + ", " +
            bottom_markets["state"]
        )

        fig = px.bar(
            bottom_markets,
            x="average_price",
            y="market_label",
            orientation="h",
            title="Top 10 Lowest-priced Markets",
            color_discrete_sequence=["#2563EB"]
        )

        render_chart(fig)

    st.subheader("Market Comparison")

    st.dataframe(
        markets,
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        markets,
        "regional_market_analysis.csv",
        "Download Market Analysis"
    )

    st.subheader("Analytical Insights")

    insights = generate_insights(
        df,
        commodity,
        variety,
        grade
    )

    for insight in insights:
        st.write(f"• {insight}")

    st.caption(
        "Prices are unweighted averages of reported observations, "
        "not transaction-volume-weighted prices."
    )


def render_statistical_analysis(df):
    st.title("Statistical Analysis")

    st.caption(
        "Descriptive statistics, confidence intervals "
        "and hypothesis testing"
    )

    with st.spinner("Computing statistical results..."):
        results = get_statistical_results(df)

    if results.get("selection") is None:
        st.warning(results["message"])
        return

    selection = results["selection"]

    st.info(
        f"Selected comparable group: "
        f"{selection['commodity']} | "
        f"{selection['variety']} | "
        f"{selection['grade']}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Records",
        results["selected_records"]
    )

    c2.metric(
        "Eligible States",
        len(results["eligible_states"])
    )

    c3.metric(
        "Significance Level",
        "0.05"
    )

    tabs = st.tabs([
        "Descriptive Statistics",
        "Correlation",
        "Confidence Intervals",
        "Hypothesis Tests"
    ])

    with tabs[0]:
        descriptive = results[
            "descriptive_statistics"
        ]

        st.dataframe(
            descriptive,
            use_container_width=True
        )

    with tabs[1]:
        st.subheader("Correlation Matrix")

        selected_df = df[
            (df["commodity"] == selection["commodity"]) &
            (df["variety"] == selection["variety"]) &
            (df["grade"] == selection["grade"])
        ]

        correlation = correlation_analysis(
            selected_df
        )

        fig = px.imshow(
            correlation,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Price Feature Correlations"
        )

        render_chart(fig)

        st.dataframe(
            results["correlation_tests"],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Minimum, maximum and modal prices "
            "are structurally related."
        )

    with tabs[2]:
        intervals = results[
            "confidence_intervals"
        ]

        if intervals.empty:
            st.warning(
                "Insufficient eligible market observations."
            )
        else:
            intervals = intervals.copy()

            intervals["upper_error"] = (
                intervals["upper_bound"] -
                intervals["mean"]
            ).clip(lower=0)

            intervals["lower_error"] = (
                intervals["mean"] -
                intervals["lower_bound"]
            ).clip(lower=0)

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=intervals["state"],
                    y=intervals["mean"],
                    mode="markers",
                    marker=dict(
                        size=10,
                        color="#16805D"
                    ),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=intervals["upper_error"],
                        arrayminus=intervals["lower_error"]
                    )
                )
            )

            fig.update_layout(
                title="95% Confidence Intervals",
                xaxis_title="State",
                yaxis_title="Mean Modal Price"
            )

            render_chart(fig)

            st.dataframe(
                intervals,
                use_container_width=True,
                hide_index=True
            )

    with tabs[3]:
        st.subheader("Normality Tests")

        st.dataframe(
            results["normality_tests"],
            use_container_width=True,
            hide_index=True
        )

        tests = [
            ("variance_test", "Levene's Test"),
            ("welch_t_test", "Welch's T-Test"),
            ("anova_test", "One-Way ANOVA"),
            ("kruskal_wallis_test", "Kruskal-Wallis")
        ]

        for key, title in tests:
            result = results.get(key)

            with st.expander(
                title,
                expanded=True
            ):
                if result is None:
                    st.info(
                        "Insufficient comparable observations."
                    )
                    continue

                p_value = result.get(
                    "p_value",
                    np.nan
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Test Statistic",
                    f"{result.get('test_statistic', np.nan):.4g}"
                )

                c2.metric(
                    "P-value",
                    f"{p_value:.4g}"
                )

                if not np.isfinite(p_value):
                    st.warning("Test inconclusive.")

                elif p_value < 0.05:
                    st.info(
                        "Statistically significant "
                        "at the 5% level."
                    )

                else:
                    st.info(
                        "Insufficient evidence to reject "
                        "the null hypothesis."
                    )

                st.write(
                    result.get("conclusion", "")
                )

                st.dataframe(
                    pd.DataFrame([result]),
                    use_container_width=True,
                    hide_index=True
                )

    st.subheader("Statistical Insights")

    for insight in generate_statistical_insights(results):
        st.write(f"• {insight}")

    st.warning(
        "These statistical tests are exploratory. "
        "The dataset may not represent a random sample "
        "of all Indian markets. Multiple-testing correction "
        "has not been applied."
    )


def render_predictive_modelling(df):
    st.title("Predictive Modelling")

    st.caption(
        "NumPy-based cross-sectional commodity price estimation"
    )

    if not MODEL_PATH.exists():
        st.warning(
            "No trained model found. Run "
            "python src/predictive_model.py first."
        )
        return

    artifact = get_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime
    )

    model_name = artifact["model"]["model_type"]

    st.info(f"Selected Model: {model_name}")

    comparison_path = (
        REPORTS_PATH /
        "predictive_model/model_comparison.csv"
    )

    prediction_path = (
        REPORTS_PATH /
        "predictive_model/prediction_results.csv"
    )

    importance_path = (
        REPORTS_PATH /
        "predictive_model/feature_importance.csv"
    )

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)

        selected_model = comparison[
            comparison["model"] == model_name
        ]

        if not selected_model.empty:
            best = selected_model.iloc[0]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "MAE",
                f"{best['MAE']:,.2f}"
            )

            c2.metric(
                "RMSE",
                f"{best['RMSE']:,.2f}"
            )

            c3.metric(
                "R² Score",
                f"{best['R2']:.4f}"
            )

            c4.metric(
                "MAPE",
                f"{best['MAPE']:.2f}%"
            )

        left, right = st.columns(2)

        with left:
            fig = px.bar(
                comparison,
                x="model",
                y="MAE",
                color="model",
                title="Model Comparison — MAE"
            )

            fig.update_layout(showlegend=False)

            render_chart(fig)

        with right:
            fig = px.bar(
                comparison,
                x="model",
                y="R2",
                color="model",
                title="Model Comparison — R²"
            )

            fig.update_layout(showlegend=False)

            render_chart(fig)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Interactive Price Estimator")

    st.caption(
        "Select geographical and commodity attributes "
        "to estimate the modal price."
    )

    categories = artifact["categories"]

    available = df.copy()

    for column, values in categories.items():
        available = available[
            available[column].isin(values)
        ]

    if available.empty:
        st.warning(
            "No records match the trained model categories."
        )
    else:
        c1, c2 = st.columns(2)

        with c1:
            state = st.selectbox(
                "State",
                sorted(available["state"].unique()),
                key="predict_state"
            )

            state_df = available[
                available["state"] == state
            ]

            district = st.selectbox(
                "District",
                sorted(state_df["district"].unique()),
                key="predict_district"
            )

            district_df = state_df[
                state_df["district"] == district
            ]

            commodity = st.selectbox(
                "Commodity",
                sorted(district_df["commodity"].unique()),
                key="predict_commodity"
            )

        commodity_df = district_df[
            district_df["commodity"] == commodity
        ]

        with c2:
            variety = st.selectbox(
                "Variety",
                sorted(commodity_df["variety"].unique()),
                key="predict_variety"
            )

            variety_df = commodity_df[
                commodity_df["variety"] == variety
            ]

            grade = st.selectbox(
                "Grade",
                sorted(variety_df["grade"].unique()),
                key="predict_grade"
            )

        if st.button(
            "Estimate Commodity Price",
            type="primary",
            use_container_width=True
        ):
            try:
                prediction = predict_price(
                    artifact,
                    state,
                    district,
                    commodity,
                    variety,
                    grade
                )

                st.metric(
                    "Estimated Modal Price",
                    format_price(prediction)
                )

                st.write(
                    f"{commodity} — {variety}, {grade}"
                )

                st.write(
                    f"{district}, {state}"
                )

            except ValueError as error:
                st.error(str(error))

    st.divider()

    if prediction_path.exists():
        predictions = pd.read_csv(
            prediction_path
        )

        left, right = st.columns(2)

        with left:
            fig = px.scatter(
                predictions,
                x="actual_price",
                y="predicted_price",
                hover_data=["commodity", "state"],
                title="Actual vs Predicted Prices",
                opacity=0.6
            )

            minimum = min(
                predictions["actual_price"].min(),
                predictions["predicted_price"].min()
            )

            maximum = max(
                predictions["actual_price"].max(),
                predictions["predicted_price"].max()
            )

            fig.add_trace(
                go.Scatter(
                    x=[minimum, maximum],
                    y=[minimum, maximum],
                    mode="lines",
                    name="Perfect Prediction",
                    line=dict(
                        color="red",
                        dash="dash"
                    )
                )
            )

            render_chart(fig)

        with right:
            fig = px.histogram(
                predictions,
                x="residual",
                nbins=40,
                title="Residual Distribution",
                color_discrete_sequence=["#16805D"]
            )

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="red"
            )

            render_chart(fig)

        st.subheader("Prediction Results")

        st.dataframe(
            predictions,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            predictions,
            "prediction_results.csv",
            "Download Prediction Results"
        )

    if importance_path.exists():
        importance = pd.read_csv(
            importance_path
        )

        if not importance.empty:
            st.subheader("Model Interpretability")

            fig = px.bar(
                importance.head(15).sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 Absolute Model Coefficients",
                color_discrete_sequence=["#16805D"]
            )

            render_chart(fig)

            st.caption(
                "Coefficient magnitudes are interpretability "
                "indicators, not causal feature importance."
            )

    st.warning(
        "The model estimates prices from a single-day dataset. "
        "It does not forecast future prices. "
        "Displayed evaluation metrics are preliminary because "
        "the holdout set was also used for model selection."
    )


def render_data_quality(df, quality_report, invalid_records):
    st.title("Data Quality")

    st.caption(
        "Data completeness, validation and preprocessing"
    )

    if quality_report is not None:
        if isinstance(quality_report, dict):
            quality = quality_report
        else:
            quality = {}

            if (
                quality_report.shape[0] == 1
            ):
                quality = (
                    quality_report.iloc[0].to_dict()
                )

            elif quality_report.shape[1] >= 2:
                quality = dict(
                    zip(
                        quality_report.iloc[:, 0],
                        quality_report.iloc[:, 1]
                    )
                )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Original Records",
            quality.get("initial_records", "N/A")
        )

        c2.metric(
            "Duplicates Removed",
            quality.get("duplicates_removed", "N/A")
        )

        c3.metric(
            "Invalid Prices Removed",
            quality.get("invalid_prices_removed", "N/A")
        )

        c4.metric(
            "Final Records",
            quality.get("final_records", "N/A")
        )

        st.subheader("Preprocessing Summary")

        quality_df = pd.DataFrame(
            list(quality.items()),
            columns=["Metric", "Value"]
        )

        st.dataframe(
            quality_df,
            use_container_width=True,
            hide_index=True
        )

    missing = (
        df.isnull().sum()
        .rename_axis("column")
        .reset_index(name="missing_values")
    )

    missing["missing_percentage"] = (
        missing["missing_values"] /
        len(df) * 100
    )

    st.subheader("Missing Value Analysis")

    fig = px.bar(
        missing,
        x="column",
        y="missing_values",
        title="Missing Values by Column",
        color_discrete_sequence=["#DC2626"]
    )

    render_chart(fig)

    st.dataframe(
        missing,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset Validation")

    validations = {
        "Remaining duplicate records":
            int(df.duplicated().sum()),

        "Non-positive minimum prices":
            int((df["min_price"] <= 0).sum()),

        "Modal price below minimum":
            int(
                (df["modal_price"] < df["min_price"]).sum()
            ),

        "Modal price above maximum":
            int(
                (df["modal_price"] > df["max_price"]).sum()
            )
    }

    validation_df = pd.DataFrame(
        list(validations.items()),
        columns=["Validation", "Failed Records"]
    )

    st.dataframe(
        validation_df,
        use_container_width=True,
        hide_index=True
    )

    if sum(validations.values()) == 0:
        st.success(
            "All implemented data validation checks passed."
        )
    else:
        st.warning(
            "Some data validation checks failed."
        )

    if (
        invalid_records is not None and
        not invalid_records.empty
    ):
        st.subheader("Rejected Price Records")

        st.dataframe(
            invalid_records,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            invalid_records,
            "invalid_price_records.csv",
            "Download Rejected Records"
        )

    st.subheader("Data Dictionary")

    dictionary = pd.DataFrame([
        ["state", "Geographical state"],
        ["district", "District name"],
        ["market", "Agricultural market"],
        ["commodity", "Agricultural commodity"],
        ["variety", "Commodity variety"],
        ["grade", "Quality classification"],
        ["arrival_date", "Reporting date"],
        ["min_price", "Reported minimum price"],
        ["max_price", "Reported maximum price"],
        ["modal_price", "Reported modal price"],
        ["price_spread", "Maximum minus minimum price"],
        ["price_spread_pct", "Price spread / modal price × 100"],
        ["mid_price", "Average of minimum and maximum prices"],
        ["modal_mid_difference", "Modal price minus mid price"]
    ], columns=["Column", "Description"])

    st.dataframe(
        dictionary,
        use_container_width=True,
        hide_index=True
    )


def render_reports(df):
    st.title("Reports & Downloads")

    st.caption(
        "Export analytical datasets and generated reports"
    )

    st.subheader("Current Filtered Dataset")

    download_csv(
        df,
        "AgriPulse_filtered_data.csv",
        "Download Filtered CSV"
    )

    st.subheader("Generated Reports")

    sections = {
        "EDA Reports": REPORTS_PATH / "eda",
        "Statistical Reports":
            REPORTS_PATH / "statistical_analysis",
        "Predictive Model Reports":
            REPORTS_PATH / "predictive_model"
    }

    for title, directory in sections.items():
        with st.expander(
            title,
            expanded=True
        ):
            if not directory.exists():
                st.info(
                    "Reports have not been generated yet."
                )
                continue

            files = sorted(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and path.suffix in [
                    ".csv",
                    ".txt",
                    ".png",
                    ".xlsx"
                ]
            )

            if not files:
                st.info("No reports available.")
                continue

            for path in files:
                left, right = st.columns([3, 1])

                with left:
                    st.write(
                        path.stem.replace("_", " ").title()
                    )

                with right:
                    st.download_button(
                        "Download",
                        data=path.read_bytes(),
                        file_name=path.name,
                        key=str(path)
                    )

    st.caption(
        "Generated reports were created by the offline analysis "
        "scripts and may not reflect current dashboard filters "
        "or uploaded datasets."
    )


st.sidebar.title("🌾 AgriPulse")

st.sidebar.caption(
    "Agricultural Market Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Commodity Analytics",
        "Regional Analysis",
        "Statistical Analysis",
        "Predictive Modelling",
        "Data Quality",
        "Reports & Downloads"
    ]
)

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload Market Dataset",
    type=["csv", "xlsx"]
)

quality_report = None
invalid_records = None

if uploaded_file is not None:
    try:
        df, quality_report, invalid_records = (
            process_uploaded_data(
                uploaded_file.getvalue(),
                uploaded_file.name
            )
        )

        st.sidebar.success(
            "Uploaded dataset processed."
        )

    except Exception as error:
        st.error(
            f"Unable to process uploaded dataset: {error}"
        )

        st.stop()

else:
    if not DATA_PATH.exists():
        st.error(
            "Cleaned dataset not found. Run "
            "python src/data_cleaning.py first."
        )

        st.stop()

    df = load_dataset(
        str(DATA_PATH),
        DATA_PATH.stat().st_mtime
    )

    quality_path = (
        ROOT /
        "data/processed/data_quality_report.csv"
    )

    invalid_path = (
        ROOT /
        "data/processed/invalid_price_records.csv"
    )

    if quality_path.exists():
        quality_report = pd.read_csv(
            quality_path
        )

    if invalid_path.exists():
        invalid_records = pd.read_csv(
            invalid_path
        )

if df.empty:
    st.warning(
        "The dataset contains no valid records."
    )

    st.stop()

df["arrival_date"] = pd.to_datetime(
    df["arrival_date"],
    errors="coerce"
)

st.sidebar.divider()

st.sidebar.subheader("Global Filters")

filtered_df = df.copy()

for column, label in [
    ("state", "State"),
    ("district", "District"),
    ("market", "Market"),
    ("commodity", "Commodity"),
    ("variety", "Variety"),
    ("grade", "Grade")
]:
    filtered_df = filter_dataframe(
        filtered_df,
        column,
        label
    )

st.sidebar.divider()

st.sidebar.metric(
    "Filtered Records",
    f"{len(filtered_df):,}"
)

st.sidebar.caption(
    f"Total dataset records: {len(df):,}"
)

dates = df["arrival_date"].dropna()

if not dates.empty:
    st.sidebar.caption(
        f"Reporting period: "
        f"{dates.min():%d %b %Y} — "
        f"{dates.max():%d %b %Y}"
    )

st.sidebar.caption(
    "Data source: data.gov.in "
    "(default dataset)"
)

if filtered_df.empty:
    st.warning(
        "No records match the selected filters."
    )

    st.stop()

if page == "Executive Overview":
    render_overview(filtered_df)

elif page == "Commodity Analytics":
    render_commodity_analytics(filtered_df)

elif page == "Regional Analysis":
    render_regional_analysis(filtered_df)

elif page == "Statistical Analysis":
    render_statistical_analysis(filtered_df)

elif page == "Predictive Modelling":
    st.caption(
        "The saved model and evaluation reports belong "
        "to the original training dataset."
    )

    render_predictive_modelling(filtered_df)

elif page == "Data Quality":
    render_data_quality(
        df,
        quality_report,
        invalid_records
    )

elif page == "Reports & Downloads":
    render_reports(filtered_df)

st.divider()

st.caption(
    "AgriPulse | Agricultural Market Analytics & "
    "Price Intelligence Platform"
)