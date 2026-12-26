import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_insights import (
    build_analytical_context,
    generate_ai_response
)
from src.data_cleaning import clean_data
from src.eda import (
    commodity_analysis,
    correlation_analysis,
    dataset_overview,
    detect_outliers,
    generate_insights,
    market_analysis,
    state_analysis
)
from src.predictive_model import (
    load_model,
    predict_price
)
from src.report_generator import generate_excel_report
from src.statistical_analysis import (
    generate_statistical_insights,
    run_statistical_analysis
)
from src.ui import (
    apply_styles,
    get_theme,
    initialize_theme,
    render_brand,
    render_chart,
    render_navigation,
    render_page_header,
    render_section_label,
    render_theme_toggle
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/processed/cleaned_mandi_prices.csv"
REPORTS_PATH = ROOT / "reports"
MODEL_PATH = ROOT / "models/best_model.json"

PRIMARY = "#10B981"
SECONDARY = "#38BDF8"
COLORS = [
    "#10B981",
    "#38BDF8",
    "#818CF8",
    "#F59E0B",
    "#F472B6",
    "#14B8A6"
]


st.set_page_config(
    page_title="AgriPulse | Market Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_theme()
apply_styles()


@st.cache_data
def load_dataset(path, modified_time):
    return pd.read_csv(
        path,
        parse_dates=["arrival_date"]
    )


@st.cache_data
def process_uploaded_data(file_bytes, filename):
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


@st.cache_data
def get_excel_report(df):
    return generate_excel_report(df)


@st.cache_resource
def get_model(path, modified_time):
    return load_model(path)


def format_number(value):
    return f"{value:,.0f}"


def format_price(value):
    return f"₹{value:,.2f}"


def download_csv(df, filename, label, key=None):
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
        use_container_width=True
    )


def render_table(df, height=350):
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=height
    )


def render_metrics(metrics, columns=4):
    for start in range(0, len(metrics), columns):
        row = st.columns(columns, gap="medium")
        for column, metric in zip(row, metrics[start:start + columns]):
            column.metric(
                label=metric[0],
                value=metric[1]
            )


def render_insights(insights):
    with st.container(border=True):
        st.subheader("Key Analytical Insights")
        for insight in insights:
            st.markdown(f"• {insight}")


def filter_dataframe(df, column, label):
    options = sorted(df[column].dropna().unique().tolist())
    key = f"global_{column}"

    if key in st.session_state:
        st.session_state[key] = [
            value
            for value in st.session_state[key]
            if value in options
        ]

    selected = st.sidebar.multiselect(
        label,
        options,
        key=key,
        placeholder=f"All {label.lower()}s"
    )

    if selected:
        return df[df[column].isin(selected)]

    return df


def reset_filters():
    for column in [
        "state",
        "district",
        "market",
        "commodity",
        "variety",
        "grade"
    ]:
        st.session_state[f"global_{column}"] = []


def safe_selectbox(label, options, key):
    options = list(options)
    if not options:
        return None

    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]

    return st.selectbox(label, options, key=key)


def select_comparable_commodity(df, key):
    left, middle, right = st.columns(3)

    with left:
        commodity = safe_selectbox(
            "Commodity",
            sorted(df["commodity"].unique()),
            f"{key}_commodity"
        )

    filtered = df[df["commodity"] == commodity]

    with middle:
        variety = safe_selectbox(
            "Variety",
            sorted(filtered["variety"].unique()),
            f"{key}_variety"
        )

    filtered = filtered[filtered["variety"] == variety]

    with right:
        grade = safe_selectbox(
            "Grade",
            sorted(filtered["grade"].unique()),
            f"{key}_grade"
        )

    filtered = filtered[filtered["grade"] == grade]

    return commodity, variety, grade, filtered


def create_horizontal_bar(
    df,
    x,
    y,
    title,
    color=PRIMARY,
    show_values=True
):
    chart_df = df.sort_values(x)

    fig = px.bar(
        chart_df,
        x=x,
        y=y,
        orientation="h",
        title=title,
        color_discrete_sequence=[color],
        text=x if show_values else None
    )

    fig.update_traces(
        marker_line_width=0,
        textposition="outside",
        cliponaxis=False
    )

    maximum = chart_df[x].max()
    if pd.notna(maximum) and maximum > 0:
        fig.update_xaxes(range=[0, maximum * 1.22])

    fig.update_xaxes(title=None, showgrid=True)
    fig.update_yaxes(title=None, showgrid=False)

    return fig


def render_overview(df):
    render_page_header(
        "Executive Overview",
        "Monitor agricultural commodity prices "
        "and market coverage across India."
    )

    overview = dataset_overview(df)

    metrics = [
        ("Total Records", format_number(overview["total_records"])),
        ("States", format_number(overview["total_states"])),
        ("Markets", format_number(overview["total_markets"])),
        ("Commodities", format_number(overview["total_commodities"])),
        ("Districts", format_number(overview["total_districts"])),
        ("Varieties", format_number(overview["total_varieties"])),
        ("Grades", format_number(overview["total_grades"])),
        ("Reporting Dates", format_number(overview["total_dates"]))
    ]

    render_metrics(metrics)

    st.subheader("Market Coverage")

    left, right = st.columns(2, gap="medium")

    with left:
        counts = (
            df["commodity"]
            .value_counts()
            .head(10)
            .rename_axis("commodity")
            .reset_index(name="records")
        )
        fig = create_horizontal_bar(
            counts,
            "records",
            "commodity",
            "Top 10 Reported Commodities"
        )
        render_chart(fig, height=350, key="overview_commodities")

    with right:
        state_counts = (
            df["state"]
            .value_counts()
            .head(10)
            .rename_axis("state")
            .reset_index(name="records")
        )
        fig = create_horizontal_bar(
            state_counts,
            "records",
            "state",
            "State-wise Reporting Coverage",
            color=SECONDARY
        )
        render_chart(fig, height=350, key="overview_states")

    st.subheader("Price & Quality Distribution")

    left, right = st.columns(2, gap="medium")

    with left:
        fig = px.histogram(
            df,
            x="modal_price",
            nbins=45,
            title="Modal Price Distribution",
            color_discrete_sequence=[PRIMARY]
        )
        fig.update_layout(bargap=0.08)
        fig.update_xaxes(title="Modal Price")
        fig.update_yaxes(title="Observations")
        render_chart(fig, height=340, key="overview_price_distribution")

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
            hole=0.72,
            title="Grade Distribution",
            color_discrete_sequence=COLORS
        )
        fig.update_traces(
            textinfo="percent",
            textposition="inside",
            marker=dict(
                line=dict(
                    color=get_theme()["surface"],
                    width=2
                )
            )
        )
        fig.add_annotation(
            text=f"<b>{len(df):,}</b><br>Records",
            x=0.5,
            y=0.5,
            font=dict(
                size=15,
                color=get_theme()["text"]
            ),
            showarrow=False
        )
        render_chart(fig, height=340, key="overview_grades")

    st.caption(
        "Record counts indicate reporting coverage, "
        "not sales volume or consumer demand."
    )

    left, right = st.columns([4, 1])
    with left:
        st.subheader("Market Records")
    with right:
        download_csv(
            df,
            "agripulse_market_records.csv",
            "↓ Export CSV",
            "overview_export"
        )

    render_table(df, height=400)


def render_commodity_analytics(df):
    render_page_header(
        "Commodity Analytics",
        "Explore commodity prices, price distributions "
        "and market-level anomalies."
    )

    commodity, variety, grade, selected = select_comparable_commodity(
        df,
        "commodity"
    )

    if selected.empty:
        st.warning("No comparable records found.")
        return

    metrics = [
        ("Average Modal Price", format_price(selected["modal_price"].mean())),
        ("Median Modal Price", format_price(selected["modal_price"].median())),
        ("Lowest Reported Price", format_price(selected["min_price"].min())),
        ("Highest Reported Price", format_price(selected["max_price"].max())),
        ("Average Price Spread", format_price(selected["price_spread"].mean())),
        ("Average Spread %", f"{selected['price_spread_pct'].mean():.2f}%"),
        ("Total Observations", format_number(len(selected))),
        ("Reporting States", selected["state"].nunique())
    ]

    render_metrics(metrics)

    st.subheader("Price Distribution")

    left, right = st.columns(2, gap="medium")

    with left:
        fig = px.histogram(
            selected,
            x="modal_price",
            nbins=25,
            title=f"{commodity} Price Distribution",
            color_discrete_sequence=[PRIMARY]
        )
        fig.update_layout(bargap=0.08)
        render_chart(fig, height=350, key="commodity_histogram")

    with right:
        fig = px.box(
            selected,
            x="state",
            y="modal_price",
            color="state",
            title="Price Distribution Across States",
            color_discrete_sequence=COLORS
        )
        fig.update_layout(showlegend=False)
        render_chart(fig, height=350, key="commodity_boxplot")

    st.subheader("Price Relationships")

    fig = px.scatter(
        selected,
        x="min_price",
        y="max_price",
        color="state",
        size="modal_price",
        hover_data=["market", "district", "variety", "grade"],
        title="Minimum vs Maximum Price",
        color_discrete_sequence=COLORS
    )
    render_chart(fig, height=400, key="commodity_scatter")

    st.subheader("Potential Price Anomalies")

    evaluated, outliers = get_outliers(selected)

    render_metrics([
        ("Evaluated Records", int(evaluated["outlier_evaluated"].sum())),
        ("Potential Outliers", len(outliers))
    ], columns=2)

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
        render_table(outliers[columns], height=300)
        download_csv(
            outliers,
            "commodity_outliers.csv",
            "Download Outlier Records",
            "commodity_outlier_export"
        )

    st.caption(
        "IQR-based anomalies are flagged for investigation "
        "and are not automatically considered incorrect prices."
    )

    st.subheader("Commodity Summary")
    summary = commodity_analysis(df)
    render_table(summary)
    download_csv(
        summary,
        "commodity_analysis.csv",
        "Download Commodity Analysis",
        "commodity_summary_export"
    )


def render_regional_analysis(df):
    render_page_header(
        "Regional Market Analysis",
        "Compare commodity prices across states, "
        "districts and agricultural markets."
    )

    commodity, variety, grade, selected = select_comparable_commodity(
        df,
        "regional"
    )

    if selected.empty:
        st.warning("No comparable records found.")
        return

    states = state_analysis(df, commodity, variety, grade)
    markets = market_analysis(df, commodity, variety, grade)

    min_records = st.slider(
        "Minimum observations per state",
        min_value=1,
        max_value=20,
        value=5
    )

    eligible_states = (
        states[states["total_records"] >= min_records]
        .sort_values("average_price", ascending=False)
    )

    if not eligible_states.empty:
        highest = eligible_states.iloc[0]
        lowest = eligible_states.iloc[-1]

        render_metrics([
            ("Highest Average Price", format_price(highest["average_price"])),
            ("Lowest Average Price", format_price(lowest["average_price"])),
            (
                "Regional Price Difference",
                format_price(highest["average_price"] - lowest["average_price"])
            ),
            ("Eligible States", len(eligible_states))
        ])

        st.caption(
            f"Highest: {highest['state']} | Lowest: {lowest['state']}"
        )

        fig = create_horizontal_bar(
            eligible_states,
            "average_price",
            "state",
            f"State-wise Average Price — {commodity}"
        )
        render_chart(
            fig,
            height=max(350, min(650, len(eligible_states) * 30 + 80)),
            key="regional_state_prices"
        )
    else:
        st.info("No states meet the selected observation threshold.")

    st.subheader("Market Price Comparison")

    left, right = st.columns(2, gap="medium")

    with left:
        top_markets = (
            markets.sort_values("average_price", ascending=False)
            .head(10)
            .copy()
        )
        top_markets["market_label"] = (
            top_markets["market"] + ", " + top_markets["state"]
        )
        fig = create_horizontal_bar(
            top_markets,
            "average_price",
            "market_label",
            "Top 10 Highest-priced Markets"
        )
        render_chart(fig, height=380, key="regional_highest_markets")

    with right:
        bottom_markets = (
            markets.sort_values("average_price")
            .head(10)
            .copy()
        )
        bottom_markets["market_label"] = (
            bottom_markets["market"] + ", " + bottom_markets["state"]
        )
        fig = create_horizontal_bar(
            bottom_markets,
            "average_price",
            "market_label",
            "Top 10 Lowest-priced Markets",
            color=SECONDARY
        )
        render_chart(fig, height=380, key="regional_lowest_markets")

    render_insights(generate_insights(df, commodity, variety, grade))

    state_tab, market_tab = st.tabs([
        "State-wise Summary",
        "Market-wise Summary"
    ])

    with state_tab:
        render_table(states)
        download_csv(
            states,
            "state_price_analysis.csv",
            "Download State Analysis",
            "regional_state_export"
        )

    with market_tab:
        render_table(markets)
        download_csv(
            markets,
            "market_price_analysis.csv",
            "Download Market Analysis",
            "regional_market_export"
        )

    st.caption(
        "Prices are unweighted averages of reported "
        "observations, not transaction-volume-weighted prices."
    )


def render_statistical_analysis(df):
    render_page_header(
        "Statistical Analysis",
        "Investigate market patterns using descriptive "
        "statistics, correlation and hypothesis testing."
    )

    with st.spinner("Computing statistical results..."):
        results = get_statistical_results(df)

    if results.get("selection") is None:
        st.warning(results["message"])
        return

    selection = results["selection"]

    st.info(
        f"Comparable group: "
        f"{selection['commodity']} | "
        f"{selection['variety']} | "
        f"{selection['grade']}"
    )

    render_metrics([
        ("Selected Records", format_number(results["selected_records"])),
        ("Eligible States", len(results["eligible_states"])),
        ("Significance Level", "0.05"),
        ("Confidence Level", "95%")
    ])

    tabs = st.tabs([
        "Descriptive Statistics",
        "Correlation",
        "Confidence Intervals",
        "Hypothesis Tests"
    ])

    with tabs[0]:
        st.subheader("Descriptive Statistics")
        descriptive = results["descriptive_statistics"]
        st.dataframe(descriptive, use_container_width=True)
        download_csv(
            descriptive.reset_index(),
            "descriptive_statistics.csv",
            "Download Descriptive Statistics",
            "statistics_descriptive_export"
        )

    with tabs[1]:
        selected_df = df[
            (df["commodity"] == selection["commodity"]) &
            (df["variety"] == selection["variety"]) &
            (df["grade"] == selection["grade"])
        ]

        correlation = correlation_analysis(selected_df)

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Price Feature Correlation Matrix",
            aspect="auto"
        )
        render_chart(fig, height=450, key="statistics_correlation")

        st.subheader("Pearson & Spearman Correlation Tests")
        render_table(results["correlation_tests"], height=250)
        st.caption(
            "Minimum, maximum and modal prices are structurally related."
        )

    with tabs[2]:
        intervals = results["confidence_intervals"]

        if intervals.empty:
            st.warning("Insufficient eligible market observations.")
        else:
            intervals = intervals.copy()
            intervals["upper_error"] = (
                intervals["upper_bound"] - intervals["mean"]
            ).clip(lower=0)
            intervals["lower_error"] = (
                intervals["mean"] - intervals["lower_bound"]
            ).clip(lower=0)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=intervals["state"],
                    y=intervals["mean"],
                    mode="markers",
                    marker=dict(size=11, color=PRIMARY),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=intervals["upper_error"],
                        arrayminus=intervals["lower_error"],
                        color=SECONDARY,
                        thickness=2,
                        width=5
                    )
                )
            )
            fig.update_layout(
                title="95% Confidence Intervals",
                xaxis_title="State",
                yaxis_title="Mean Modal Price"
            )
            render_chart(fig, height=400, key="statistics_confidence_intervals")

            render_table(intervals)
            download_csv(
                intervals,
                "confidence_intervals.csv",
                "Download Confidence Intervals",
                "statistics_ci_export"
            )

    with tabs[3]:
        st.subheader("Normality Tests")
        render_table(results["normality_tests"], height=250)

        tests = [
            ("variance_test", "Levene's Test"),
            ("welch_t_test", "Welch's Independent T-Test"),
            ("anova_test", "One-Way ANOVA"),
            ("kruskal_wallis_test", "Kruskal-Wallis Test")
        ]

        for key, title in tests:
            result = results.get(key)
            with st.expander(title, expanded=True):
                if result is None:
                    st.info("Insufficient comparable observations.")
                    continue

                p_value = result.get("p_value", np.nan)
                statistic = result.get("test_statistic", np.nan)

                render_metrics([
                    ("Test Statistic", f"{statistic:.4g}"),
                    ("P-value", f"{p_value:.4g}")
                ], columns=2)

                if not np.isfinite(p_value):
                    st.warning("Test inconclusive.")
                elif p_value < 0.05:
                    st.info("Statistically significant at the 5% level.")
                else:
                    st.info(
                        "Insufficient evidence to reject "
                        "the null hypothesis."
                    )

                st.write(result.get("conclusion", ""))
                st.dataframe(
                    pd.DataFrame([result]),
                    use_container_width=True,
                    hide_index=True
                )

    render_insights(generate_statistical_insights(results))

    st.warning(
        "Statistical results are exploratory. "
        "The dataset may not represent a random sample "
        "of all Indian markets. Multiple-testing "
        "correction has not been applied."
    )


def render_predictive_modelling(df):
    render_page_header(
        "Predictive Modelling",
        "Estimate commodity prices using NumPy-based "
        "Linear Regression and Ridge Regression."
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

    comparison_path = REPORTS_PATH / "predictive_model/model_comparison.csv"
    prediction_path = REPORTS_PATH / "predictive_model/prediction_results.csv"
    importance_path = REPORTS_PATH / "predictive_model/feature_importance.csv"

    st.info(f"Selected Model: {model_name}")

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        selected_model = comparison[comparison["model"] == model_name]

        if not selected_model.empty:
            best = selected_model.iloc[0]
            render_metrics([
                ("Mean Absolute Error", f"{best['MAE']:,.2f}"),
                ("Root Mean Squared Error", f"{best['RMSE']:,.2f}"),
                ("R² Score", f"{best['R2']:.4f}"),
                ("MAPE", f"{best['MAPE']:.2f}%")
            ])

        st.subheader("Model Performance")

        left, right = st.columns(2, gap="medium")

        with left:
            fig = px.bar(
                comparison,
                x="model",
                y="MAE",
                color="model",
                title="Model Comparison — MAE",
                color_discrete_sequence=COLORS,
                text_auto=".2f"
            )
            fig.update_layout(showlegend=False)
            render_chart(fig, height=330, key="model_mae")

        with right:
            fig = px.bar(
                comparison,
                x="model",
                y="R2",
                color="model",
                title="Model Comparison — R²",
                color_discrete_sequence=COLORS,
                text_auto=".3f"
            )
            fig.update_layout(showlegend=False)
            render_chart(fig, height=330, key="model_r2")

        render_table(comparison, height=180)

    st.subheader("Interactive Price Estimator")

    with st.container(border=True):
        st.caption(
            "Select geographical and commodity attributes "
            "to estimate the modal price."
        )

        categories = artifact["categories"]
        available = df.copy()

        for column, values in categories.items():
            if column in available.columns:
                available = available[available[column].isin(values)]

        if available.empty:
            st.warning(
                "No records match the trained model categories."
            )
        else:
            left, middle, right = st.columns(3)

            with left:
                state = safe_selectbox(
                    "State",
                    sorted(available["state"].unique()),
                    "predict_state"
                )
                state_df = available[available["state"] == state]
                district = safe_selectbox(
                    "District",
                    sorted(state_df["district"].unique()),
                    "predict_district"
                )

            district_df = state_df[state_df["district"] == district]

            with middle:
                commodity = safe_selectbox(
                    "Commodity",
                    sorted(district_df["commodity"].unique()),
                    "predict_commodity"
                )
                commodity_df = district_df[
                    district_df["commodity"] == commodity
                ]
                variety = safe_selectbox(
                    "Variety",
                    sorted(commodity_df["variety"].unique()),
                    "predict_variety"
                )

            variety_df = commodity_df[commodity_df["variety"] == variety]

            with right:
                grade = safe_selectbox(
                    "Grade",
                    sorted(variety_df["grade"].unique()),
                    "predict_grade"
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

                    result_left, result_right = st.columns([1, 2])
                    with result_left:
                        st.metric(
                            "Estimated Modal Price",
                            format_price(prediction)
                        )
                    with result_right:
                        st.markdown(f"**{commodity} — {variety}**")
                        st.caption(
                            f"{district}, {state} | Grade: {grade}"
                        )
                except ValueError as error:
                    st.error(str(error))

    if prediction_path.exists():
        predictions = pd.read_csv(prediction_path)

        if not predictions.empty:
            st.subheader("Prediction Diagnostics")

            left, right = st.columns(2, gap="medium")

            with left:
                fig = px.scatter(
                    predictions,
                    x="actual_price",
                    y="predicted_price",
                    title="Actual vs Predicted Modal Price",
                    color_discrete_sequence=[PRIMARY],
                    opacity=0.7
                )
                min_val = min(
                    predictions["actual_price"].min(),
                    predictions["predicted_price"].min()
                )
                max_val = max(
                    predictions["actual_price"].max(),
                    predictions["predicted_price"].max()
                )
                fig.add_trace(
                    go.Scatter(
                        x=[min_val, max_val],
                        y=[min_val, max_val],
                        mode="lines",
                        name="Ideal Fit",
                        line=dict(color=SECONDARY, dash="dash")
                    )
                )
                fig.update_xaxes(title="Actual Price")
                fig.update_yaxes(title="Predicted Price")
                render_chart(fig, height=350, key="model_actual_vs_pred")

            with right:
                residuals = (
                    predictions["actual_price"] - predictions["predicted_price"]
                )
                fig = px.histogram(
                    residuals,
                    nbins=30,
                    title="Residual Distribution (Actual − Predicted)",
                    color_discrete_sequence=[SECONDARY]
                )
                fig.update_layout(showlegend=False, bargap=0.08)
                fig.update_xaxes(title="Residual Error")
                fig.update_yaxes(title="Count")
                render_chart(fig, height=350, key="model_residuals")

            render_table(predictions.head(100), height=280)
            download_csv(
                predictions,
                "prediction_results.csv",
                "Download Prediction Results",
                "model_predictions_export"
            )

    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        if not importance.empty and {"feature", "importance"}.issubset(
            importance.columns
        ):
            st.subheader("Feature Importance")
            top_features = (
                importance.sort_values("importance", ascending=False)
                .head(15)
            )
            fig = create_horizontal_bar(
                top_features,
                "importance",
                "feature",
                "Top 15 Feature Importances",
                color=PRIMARY,
                show_values=False
            )
            render_chart(fig, height=400, key="model_feature_importance")


def render_ai_analyst(df):
    render_page_header(
        "AI Market Analyst",
        "Explore agricultural market data using "
        "natural language and AI-powered insights."
    )

    if df.empty:
        st.warning(
            "No records match the current filters. "
            "Adjust your filters to use the AI Analyst."
        )
        return

    dataset_signature = hashlib.sha256(
        pd.util.hash_pandas_object(
            df.fillna(""),
            index=True
        ).values.tobytes()
    ).hexdigest()

    if st.session_state.get("ai_dataset_signature") != dataset_signature:
        st.session_state.ai_messages = []
        st.session_state.ai_dataset_signature = dataset_signature

    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = []

    render_metrics([
        ("Records in Context", format_number(len(df))),
        ("States", df["state"].nunique()),
        ("Commodities", df["commodity"].nunique())
    ], columns=3)

    st.caption(
        "The analyst uses computed statistics from "
        "the currently filtered dataset."
    )

    st.info(
        "Questions and aggregated analytical context "
        "are sent to your configured AI provider."
    )

    left, right = st.columns([4, 1])

    with left:
        st.subheader("Suggested Questions")

    with right:
        if st.button(
            "Clear Chat",
            use_container_width=True,
            key="clear_ai_chat"
        ):
            st.session_state.ai_messages = []
            st.rerun()

    suggestions = [
        "Summarize the agricultural market dataset.",
        "Which commodities are most frequently reported?",
        "Identify potential price anomalies.",
        "Explain comparable regional price differences.",
        "Evaluate the quality of this dataset.",
        "What are the limitations of this analysis?"
    ]

    selected_question = None

    for start in range(0, len(suggestions), 2):
        columns = st.columns(2)
        for column, suggestion in zip(columns, suggestions[start:start + 2]):
            with column:
                btn_key = (
                    f"suggestion_"
                    f"{hashlib.md5(suggestion.encode()).hexdigest()[:8]}"
                )
                if st.button(
                    suggestion,
                    key=btn_key,
                    use_container_width=True
                ):
                    selected_question = suggestion

    st.divider()
    st.subheader("Analytical Conversation")

    for message in st.session_state.ai_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a question about your market data..."
    )
    question = question or selected_question

    if question:
        previous_history = list(st.session_state.ai_messages)

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Analyzing market data..."):
                    response = generate_ai_response(
                        df,
                        question,
                        previous_history
                    )

                st.markdown(response)

                st.session_state.ai_messages.append({
                    "role": "user",
                    "content": question
                })
                st.session_state.ai_messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as error:
                st.error(
                    "Unable to generate insights. "
                    "Check your API key, model name, "
                    "provider availability and connection."
                )
                st.caption(f"Details: {error}")

    if st.session_state.ai_messages:
        transcript = "\n\n".join(
            f"{message['role'].upper()}:\n{message['content']}"
            for message in st.session_state.ai_messages
        )

        st.download_button(
            label="Download Conversation",
            data=transcript,
            file_name="agripulse_ai_insights.txt",
            mime="text/plain",
            key="download_ai_transcript",
            use_container_width=True
        )

    last_user_question = next(
        (
            m["content"]
            for m in reversed(st.session_state.ai_messages)
            if m["role"] == "user"
        ),
        ""
    )

    with st.expander("View Analytical Context"):
        context = build_analytical_context(df, last_user_question)
        st.json(context)

    st.caption(
        "AI-generated interpretations may contain errors. "
        "Verify important findings against the "
        "statistical reports and underlying dataset."
    )


def render_reports(df):
    render_page_header(
        "Reports & Exports",
        "Download structured Excel and CSV reports "
        "for the currently filtered market dataset."
    )

    render_metrics([
        ("Filtered Records", format_number(len(df))),
        ("States", format_number(df["state"].nunique())),
        ("Commodities", format_number(df["commodity"].nunique())),
        ("Markets", format_number(df["market"].nunique()))
    ])

    st.subheader("Comprehensive Excel Report")
    with st.container(border=True):
        st.write(
            "Generates a multi-sheet Excel workbook containing overview "
            "summaries, commodity breakdowns, and regional statistics."
        )
        try:
            excel_bytes = get_excel_report(df)
            st.download_button(
                label="Download Excel Report (.xlsx)",
                data=excel_bytes,
                file_name="agripulse_market_report.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"
                ),
                key="download_excel_report",
                use_container_width=True,
                type="primary"
            )
        except Exception as error:
            st.error(f"Could not generate Excel report: {error}")

    st.subheader("Filtered Dataset Preview")
    download_csv(
        df,
        "agripulse_filtered_data.csv",
        "Download Filtered CSV",
        "reports_filtered_csv"
    )
    render_table(df.head(200), height=350)


def main():
    with st.sidebar:
        render_brand()
        render_theme_toggle()

        st.divider()
        render_section_label("Data Source")

        uploaded_file = st.file_uploader(
            "Upload Mandi CSV / Excel",
            type=["csv", "xlsx", "xls"],
            help="Optional: upload a custom dataset to override the default."
        )

    if uploaded_file is not None:
        try:
            df = process_uploaded_data(
                uploaded_file.getvalue(),
                uploaded_file.name
            )
        except Exception as error:
            st.error(f"Failed to process uploaded file: {error}")
            return
    elif DATA_PATH.exists():
        df = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    else:
        st.error(
            f"Default dataset not found at `{DATA_PATH}`. "
            "Upload a CSV/Excel file from the sidebar or run data cleaning."
        )
        return

    with st.sidebar:
        st.divider()
        render_section_label("Navigation")
        page = render_navigation()

        st.divider()
        render_section_label("Global Filters")

        filtered_df = df.copy()
        for column, label in [
            ("state", "State"),
            ("district", "District"),
            ("market", "Market"),
            ("commodity", "Commodity"),
            ("variety", "Variety"),
            ("grade", "Grade")
        ]:
            if column in filtered_df.columns:
                filtered_df = filter_dataframe(filtered_df, column, label)

        st.button(
            "Reset Filters",
            on_click=reset_filters,
            use_container_width=True
        )

    if filtered_df.empty and page != "AI Market Analyst":
        st.warning(
            "No records match your selected filters. "
            "Click 'Reset Filters' in the sidebar."
        )
        return

    page_map = {
        "Executive Overview": render_overview,
        "Commodity Analytics": render_commodity_analytics,
        "Regional Market Analysis": render_regional_analysis,
        "Statistical Analysis": render_statistical_analysis,
        "Predictive Modelling": render_predictive_modelling,
        "AI Market Analyst": render_ai_analyst,
        "Reports & Exports": render_reports
    }

    renderer = page_map.get(page, render_overview)
    renderer(filtered_df)


if __name__ == "__main__":
    main()
