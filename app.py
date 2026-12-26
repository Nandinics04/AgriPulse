import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from io import BytesIO

from src.data_cleaning import clean_data
from src.report_generator import generate_excel_report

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

from src.ui import (
    initialize_theme,
    apply_styles,
    render_brand,
    render_theme_toggle,
    render_navigation,
    render_section_label,
    render_page_header,
    render_chart,
    get_theme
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

        for column, metric in zip(
            row,
            metrics[start:start + columns]
        ):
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
    options = sorted(
        df[column].dropna().unique().tolist()
    )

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
        st.session_state[
            f"global_{column}"
        ] = []


def safe_selectbox(label, options, key):
    options = list(options)

    if not options:
        return None

    if (
        key in st.session_state
        and st.session_state[key] not in options
    ):
        del st.session_state[key]

    return st.selectbox(
        label,
        options,
        key=key
    )


def select_comparable_commodity(df, key):
    left, middle, right = st.columns(3)

    with left:
        commodity = safe_selectbox(
            "Commodity",
            sorted(df["commodity"].unique()),
            f"{key}_commodity"
        )

    filtered = df[
        df["commodity"] == commodity
    ]

    with middle:
        variety = safe_selectbox(
            "Variety",
            sorted(filtered["variety"].unique()),
            f"{key}_variety"
        )

    filtered = filtered[
        filtered["variety"] == variety
    ]

    with right:
        grade = safe_selectbox(
            "Grade",
            sorted(filtered["grade"].unique()),
            f"{key}_grade"
        )

    filtered = filtered[
        filtered["grade"] == grade
    ]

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
        fig.update_xaxes(
            range=[0, maximum * 1.22]
        )

    fig.update_xaxes(
        title=None,
        showgrid=True
    )

    fig.update_yaxes(
        title=None,
        showgrid=False
    )

    return fig


def render_overview(df):
    render_page_header(
        "Executive Overview",
        "Monitor agricultural commodity prices "
        "and market coverage across India."
    )

    overview = dataset_overview(df)

    metrics = [
        (
            "Total Records",
            format_number(overview["total_records"])
        ),
        (
            "States",
            format_number(overview["total_states"])
        ),
        (
            "Markets",
            format_number(overview["total_markets"])
        ),
        (
            "Commodities",
            format_number(overview["total_commodities"])
        ),
        (
            "Districts",
            format_number(overview["total_districts"])
        ),
        (
            "Varieties",
            format_number(overview["total_varieties"])
        ),
        (
            "Grades",
            format_number(overview["total_grades"])
        ),
        (
            "Reporting Dates",
            format_number(overview["total_dates"])
        )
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

        render_chart(
            fig,
            height=350,
            key="overview_commodities"
        )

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

        render_chart(
            fig,
            height=350,
            key="overview_states"
        )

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

        render_chart(
            fig,
            height=340,
            key="overview_price_distribution"
        )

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

        render_chart(
            fig,
            height=340,
            key="overview_grades"
        )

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

    commodity, variety, grade, selected = (
        select_comparable_commodity(
            df,
            "commodity"
        )
    )

    if selected.empty:
        st.warning("No comparable records found.")
        return

    metrics = [
        (
            "Average Modal Price",
            format_price(selected["modal_price"].mean())
        ),
        (
            "Median Modal Price",
            format_price(selected["modal_price"].median())
        ),
        (
            "Lowest Reported Price",
            format_price(selected["min_price"].min())
        ),
        (
            "Highest Reported Price",
            format_price(selected["max_price"].max())
        ),
        (
            "Average Price Spread",
            format_price(selected["price_spread"].mean())
        ),
        (
            "Average Spread %",
            f"{selected['price_spread_pct'].mean():.2f}%"
        ),
        (
            "Total Observations",
            format_number(len(selected))
        ),
        (
            "Reporting States",
            selected["state"].nunique()
        )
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

        render_chart(
            fig,
            height=350,
            key="commodity_histogram"
        )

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

        render_chart(
            fig,
            height=350,
            key="commodity_boxplot"
        )

    st.subheader("Price Relationships")

    fig = px.scatter(
        selected,
        x="min_price",
        y="max_price",
        color="state",
        size="modal_price",
        hover_data=[
            "market",
            "district",
            "variety",
            "grade"
        ],
        title="Minimum vs Maximum Price",
        color_discrete_sequence=COLORS
    )

    render_chart(
        fig,
        height=400,
        key="commodity_scatter"
    )

    st.subheader("Potential Price Anomalies")

    evaluated, outliers = get_outliers(selected)

    render_metrics([
        (
            "Evaluated Records",
            int(evaluated["outlier_evaluated"].sum())
        ),
        (
            "Potential Outliers",
            len(outliers)
        )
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

        render_table(
            outliers[columns],
            height=300
        )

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

    commodity, variety, grade, selected = (
        select_comparable_commodity(
            df,
            "regional"
        )
    )

    if selected.empty:
        st.warning("No comparable records found.")
        return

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

    eligible_states = (
        states[
            states["total_records"] >= min_records
        ]
        .sort_values(
            "average_price",
            ascending=False
        )
    )

    if not eligible_states.empty:
        highest = eligible_states.iloc[0]

        lowest = eligible_states.iloc[-1]

        render_metrics([
            (
                "Highest Average Price",
                format_price(highest["average_price"])
            ),
            (
                "Lowest Average Price",
                format_price(lowest["average_price"])
            ),
            (
                "Regional Price Difference",
                format_price(
                    highest["average_price"] -
                    lowest["average_price"]
                )
            ),
            (
                "Eligible States",
                len(eligible_states)
            )
        ])

        st.caption(
            f"Highest: {highest['state']} | "
            f"Lowest: {lowest['state']}"
        )

        fig = create_horizontal_bar(
            eligible_states,
            "average_price",
            "state",
            f"State-wise Average Price — {commodity}"
        )

        render_chart(
            fig,
            height=max(
                350,
                min(650, len(eligible_states) * 30 + 80)
            ),
            key="regional_state_prices"
        )

    else:
        st.info(
            "No states meet the selected observation threshold."
        )

    st.subheader("Market Price Comparison")

    left, right = st.columns(2, gap="medium")

    with left:
        top_markets = (
            markets.sort_values(
                "average_price",
                ascending=False
            )
            .head(10)
            .copy()
        )

        top_markets["market_label"] = (
            top_markets["market"] + ", " +
            top_markets["state"]
        )

        fig = create_horizontal_bar(
            top_markets,
            "average_price",
            "market_label",
            "Top 10 Highest-priced Markets"
        )

        render_chart(
            fig,
            height=380,
            key="regional_highest_markets"
        )

    with right:
        bottom_markets = (
            markets.sort_values("average_price")
            .head(10)
            .copy()
        )

        bottom_markets["market_label"] = (
            bottom_markets["market"] + ", " +
            bottom_markets["state"]
        )

        fig = create_horizontal_bar(
            bottom_markets,
            "average_price",
            "market_label",
            "Top 10 Lowest-priced Markets",
            color=SECONDARY
        )

        render_chart(
            fig,
            height=380,
            key="regional_lowest_markets"
        )

    render_insights(
        generate_insights(
            df,
            commodity,
            variety,
            grade
        )
    )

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
        (
            "Selected Records",
            format_number(results["selected_records"])
        ),
        (
            "Eligible States",
            len(results["eligible_states"])
        ),
        (
            "Significance Level",
            "0.05"
        ),
        (
            "Confidence Level",
            "95%"
        )
    ])

    tabs = st.tabs([
        "Descriptive Statistics",
        "Correlation",
        "Confidence Intervals",
        "Hypothesis Tests"
    ])

    with tabs[0]:
        st.subheader("Descriptive Statistics")

        descriptive = results[
            "descriptive_statistics"
        ]

        st.dataframe(
            descriptive,
            use_container_width=True
        )

        download_csv(
            descriptive.reset_index(),
            "descriptive_statistics.csv",
            "Download Descriptive Statistics",
            "statistics_descriptive_export"
        )

    with tabs[1]:
        selected_df = df[
            (
                df["commodity"] ==
                selection["commodity"]
            ) &
            (
                df["variety"] ==
                selection["variety"]
            ) &
            (
                df["grade"] ==
                selection["grade"]
            )
        ]

        correlation = correlation_analysis(
            selected_df
        )

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Price Feature Correlation Matrix",
            aspect="auto"
        )

        render_chart(
            fig,
            height=450,
            key="statistics_correlation"
        )

        st.subheader(
            "Pearson & Spearman Correlation Tests"
        )

        render_table(
            results["correlation_tests"],
            height=250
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
                        size=11,
                        color=PRIMARY
                    ),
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

            render_chart(
                fig,
                height=400,
                key="statistics_confidence_intervals"
            )

            render_table(intervals)

            download_csv(
                intervals,
                "confidence_intervals.csv",
                "Download Confidence Intervals",
                "statistics_ci_export"
            )

    with tabs[3]:
        st.subheader("Normality Tests")

        render_table(
            results["normality_tests"],
            height=250
        )

        tests = [
            (
                "variance_test",
                "Levene's Test"
            ),
            (
                "welch_t_test",
                "Welch's Independent T-Test"
            ),
            (
                "anova_test",
                "One-Way ANOVA"
            ),
            (
                "kruskal_wallis_test",
                "Kruskal-Wallis Test"
            )
        ]

        for key, title in tests:
            result = results.get(key)

            with st.expander(title, expanded=True):
                if result is None:
                    st.info(
                        "Insufficient comparable observations."
                    )

                    continue

                p_value = result.get(
                    "p_value",
                    np.nan
                )

                statistic = result.get(
                    "test_statistic",
                    np.nan
                )

                render_metrics([
                    (
                        "Test Statistic",
                        f"{statistic:.4g}"
                    ),
                    (
                        "P-value",
                        f"{p_value:.4g}"
                    )
                ], columns=2)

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

    render_insights(
        generate_statistical_insights(results)
    )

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

    st.info(f"Selected Model: {model_name}")

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)

        selected_model = comparison[
            comparison["model"] == model_name
        ]

        if not selected_model.empty:
            best = selected_model.iloc[0]

            render_metrics([
                (
                    "Mean Absolute Error",
                    f"{best['MAE']:,.2f}"
                ),
                (
                    "Root Mean Squared Error",
                    f"{best['RMSE']:,.2f}"
                ),
                (
                    "R² Score",
                    f"{best['R2']:.4f}"
                ),
                (
                    "MAPE",
                    f"{best['MAPE']:.2f}%"
                )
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

            render_chart(
                fig,
                height=330,
                key="model_mae"
            )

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

            render_chart(
                fig,
                height=330,
                key="model_r2"
            )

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
            available = available[
                available[column].isin(values)
            ]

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

                state_df = available[
                    available["state"] == state
                ]

                district = safe_selectbox(
                    "District",
                    sorted(state_df["district"].unique()),
                    "predict_district"
                )

            district_df = state_df[
                state_df["district"] == district
            ]

            with middle:
                commodity = safe_selectbox(
                    "Commodity",
                    sorted(
                        district_df["commodity"].unique()
                    ),
                    "predict_commodity"
                )

                commodity_df = district_df[
                    district_df["commodity"] == commodity
                ]

                variety = safe_selectbox(
                    "Variety",
                    sorted(
                        commodity_df["variety"].unique()
                    ),
                    "predict_variety"
                )

            variety_df = commodity_df[
                commodity_df["variety"] == variety
            ]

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

                    result_left, result_right = (
                        st.columns([1, 2])
                    )

                    with result_left:
                        st.metric(
                            "Estimated Modal Price",
                            format_price(prediction)
                        )

                    with result_right:
                        st.markdown(
                            f"**{commodity} — {variety}**"
                        )

                        st.caption(
                            f"{district}, {state} | "
                            f"Grade: {grade}"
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
                    hover_data=[
                        "commodity",
                        "state"
                    ],
                    title="Actual vs Predicted Prices",
                    opacity=0.6,
                    color_discrete_sequence=[PRIMARY]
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
                            color="#F87171",
                            dash="dash"
                        )
                    )
                )

                render_chart(
                    fig,
                    height=360,
                    key="model_actual_predicted"
                )

            with right:
                fig = px.histogram(
                    predictions,
                    x="residual",
                    nbins=40,
                    title="Residual Distribution",
                    color_discrete_sequence=[SECONDARY]
                )

                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="#F87171"
                )

                render_chart(
                    fig,
                    height=360,
                    key="model_residuals"
                )

            st.subheader("Prediction Results")

            render_table(predictions, height=350)

            download_csv(
                predictions,
                "prediction_results.csv",
                "Download Prediction Results",
                "model_predictions_export"
            )

    if importance_path.exists():
        importance = pd.read_csv(importance_path)

        if not importance.empty:
            st.subheader("Model Interpretability")

            fig = create_horizontal_bar(
                importance.head(15),
                "importance",
                "feature",
                "Top 15 Absolute Model Coefficients"
            )

            render_chart(
                fig,
                height=480,
                key="model_feature_importance"
            )

            st.caption(
                "Coefficient magnitudes are interpretability "
                "indicators, not causal feature importance."
            )

    insights_path = (
        REPORTS_PATH /
        "predictive_model/model_insights.txt"
    )

    if insights_path.exists():
        insights = insights_path.read_text(
            encoding="utf-8"
        ).splitlines()

        render_insights(insights)

    st.warning(
        "This model performs cross-sectional price estimation, "
        "not future price forecasting. Evaluation metrics "
        "are preliminary because the same holdout set "
        "was used for model selection."
    )


def normalize_quality_report(quality_report):
    if quality_report is None:
        return {}

    if isinstance(quality_report, dict):
        return quality_report

    if quality_report.empty:
        return {}

    if "initial_records" in quality_report.columns:
        return quality_report.iloc[0].to_dict()

    if quality_report.shape[1] >= 2:
        return dict(
            zip(
                quality_report.iloc[:, 0],
                quality_report.iloc[:, 1]
            )
        )

    return {}


def render_data_quality(
    df,
    quality_report,
    invalid_records
):
    render_page_header(
        "Data Quality",
        "Monitor data completeness, preprocessing, "
        "validation and rejected records."
    )

    quality = normalize_quality_report(
        quality_report
    )

    if quality:
        render_metrics([
            (
                "Original Records",
                quality.get("initial_records", "N/A")
            ),
            (
                "Duplicates Removed",
                quality.get("duplicates_removed", "N/A")
            ),
            (
                "Invalid Prices Removed",
                quality.get("invalid_prices_removed", "N/A")
            ),
            (
                "Final Records",
                quality.get("final_records", len(df))
            )
        ])

        render_metrics([
            (
                "Missing Records Removed",
                quality.get("missing_records_removed", "N/A")
            ),
            (
                "Total Records Removed",
                quality.get("total_records_removed", "N/A")
            ),
            (
                "Data Retention",
                f"{quality.get('data_retention_pct', 'N/A')}%"
            ),
            (
                "Remaining Missing Values",
                int(df.isnull().sum().sum())
            )
        ])

    missing = (
        df.isnull().sum()
        .rename_axis("column")
        .reset_index(name="missing_values")
    )

    missing["missing_percentage"] = (
        missing["missing_values"] /
        len(df) * 100
    ).round(2)

    validations = {
        "Remaining duplicate records":
            int(df.duplicated().sum()),

        "Non-positive minimum prices":
            int((df["min_price"] <= 0).sum()),

        "Modal price below minimum":
            int(
                (
                    df["modal_price"] <
                    df["min_price"]
                ).sum()
            ),

        "Modal price above maximum":
            int(
                (
                    df["modal_price"] >
                    df["max_price"]
                ).sum()
            ),

        "Invalid arrival dates":
            int(df["arrival_date"].isna().sum())
    }

    validation_df = pd.DataFrame(
        list(validations.items()),
        columns=[
            "Validation",
            "Failed Records"
        ]
    )

    st.subheader("Data Health")

    left, right = st.columns(2, gap="medium")

    with left:
        fig = px.bar(
            missing,
            x="missing_values",
            y="column",
            orientation="h",
            title="Missing Values by Column",
            color_discrete_sequence=["#F59E0B"]
        )

        fig.update_xaxes(title=None)

        fig.update_yaxes(title=None)

        render_chart(
            fig,
            height=400,
            key="quality_missing_values"
        )

    with right:
        fig = px.bar(
            validation_df,
            x="Failed Records",
            y="Validation",
            orientation="h",
            title="Dataset Validation Checks",
            color_discrete_sequence=[PRIMARY]
        )

        fig.update_xaxes(title=None)

        fig.update_yaxes(title=None)

        render_chart(
            fig,
            height=400,
            key="quality_validation"
        )

    if sum(validations.values()) == 0:
        st.success(
            "All implemented data validation checks passed."
        )

    else:
        st.warning(
            "Some data validation checks failed."
        )

    tabs = st.tabs([
        "Preprocessing Summary",
        "Missing Values",
        "Validation Results",
        "Rejected Records",
        "Data Dictionary"
    ])

    with tabs[0]:
        if quality:
            quality_df = pd.DataFrame(
                list(quality.items()),
                columns=["Metric", "Value"]
            )

            quality_df["Value"] = (
                quality_df["Value"].astype(str)
            )

            render_table(quality_df)

        else:
            st.info(
                "No preprocessing report available."
            )

    with tabs[1]:
        render_table(missing)

    with tabs[2]:
        render_table(
            validation_df,
            height=230
        )

    with tabs[3]:
        if (
            invalid_records is not None
            and not invalid_records.empty
        ):
            render_table(invalid_records)

            download_csv(
                invalid_records,
                "invalid_price_records.csv",
                "Download Rejected Records",
                "quality_rejected_export"
            )

        else:
            st.info(
                "No rejected price records available."
            )

    with tabs[4]:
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
            [
                "price_spread_pct",
                "Price spread divided by modal price × 100"
            ],
            [
                "mid_price",
                "Average of minimum and maximum prices"
            ],
            [
                "modal_mid_difference",
                "Modal price minus mid price"
            ]
        ], columns=[
            "Column",
            "Description"
        ])

        render_table(
            dictionary,
            height=500
        )


def render_reports(df):
    render_page_header(
        "Reports & Downloads",
        "Access generated analytical reports, "
        "datasets and visualizations."
    )

    sections = {
        "Exploratory Data Analysis":
            REPORTS_PATH / "eda",

        "Statistical Analysis":
            REPORTS_PATH / "statistical_analysis",

        "Predictive Modelling":
            REPORTS_PATH / "predictive_model",

        "Excel Reports":
            REPORTS_PATH / "excel"
    }

    supported_extensions = [
        ".csv",
        ".txt",
        ".png",
        ".xlsx",
        ".json"
    ]

    mime_types = {
        ".csv": "text/csv",
        ".txt": "text/plain",
        ".png": "image/png",
        ".xlsx": (
            "application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet"
        ),
        ".json": "application/json"
    }

    total_files = 0

    available_sections = 0

    section_files = {}

    for title, directory in sections.items():
        files = []

        if directory.exists():
            files = sorted(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and path.suffix.lower() in supported_extensions
            )

        section_files[title] = files

        total_files += len(files)

        if files:
            available_sections += 1

    render_metrics([
        (
            "Available Reports",
            format_number(total_files)
        ),
        (
            "Report Categories",
            available_sections
        ),
        (
            "Filtered Records",
            format_number(len(df))
        )
    ], columns=3)

    st.subheader("Export Current Dataset")

    with st.container(border=True):
        left, right = st.columns(
            [3, 1],
            vertical_alignment="center"
        )

        with left:
            st.subheader("Advanced Excel Report")

            st.caption(
                "Download a formatted Excel workbook "
                "containing KPIs, charts, statistical summaries, "
                "price comparisons and data quality checks."
            )

            st.caption(
                f"Included records: {len(df):,} | "
                "10 worksheets | XLSX"
            )

        with right:
            try:
                excel_report = get_excel_report(df)

                st.download_button(
                    label="↓ Download Excel",
                    data=excel_report,
                    file_name="AgriPulse_Market_Report.xlsx",
                    mime=mime_types[".xlsx"],
                    type="primary",
                    use_container_width=True,
                    key="advanced_excel_download"
                )

            except Exception as error:
                st.error(
                    f"Unable to generate Excel report: {error}"
                )

    with st.container(border=True):
        left, right = st.columns(
            [3, 1],
            vertical_alignment="center"
        )

        with left:
            st.subheader("Filtered Market Dataset")

            st.caption(
                "Export the cleaned market dataset matching "
                "your current dashboard filters."
            )

            st.caption(
                f"Included records: {len(df):,} | "
                f"{len(df.columns)} columns | CSV"
            )

        with right:
            download_csv(
                df,
                "agripulse_filtered_data.csv",
                "↓ Download CSV",
                "reports_filtered_export"
            )

    st.divider()

    st.subheader("Generated Reports")

    st.caption(
        "Browse analytical reports generated by "
        "the offline analysis modules."
    )

    left, right = st.columns([3, 1])

    with left:
        search_query = st.text_input(
            "Search Reports",
            placeholder="Search by report name...",
            key="report_search"
        )

    with right:
        selected_format = st.selectbox(
            "File Format",
            [
                "All Formats",
                "CSV",
                "XLSX",
                "PNG",
                "TXT",
                "JSON"
            ],
            key="report_format_filter"
        )

    visible_reports = 0

    for title, files in section_files.items():

        filtered_files = [
            path
            for path in files
            if (
                not search_query
                or search_query.lower()
                in path.stem.replace("_", " ").lower()
            )
            and (
                selected_format == "All Formats"
                or path.suffix.lower()
                == f".{selected_format.lower()}"
            )
        ]

        visible_reports += len(filtered_files)

        with st.expander(
            f"{title} ({len(filtered_files)} reports)",
            expanded=bool(filtered_files)
        ):

            if not filtered_files:
                st.info(
                    "No matching reports available."
                )

                continue

            name_col, format_col, size_col, action_col = (
                st.columns([4, 1, 1, 1.5])
            )

            with name_col:
                st.markdown("**Report Name**")

            with format_col:
                st.markdown("**Format**")

            with size_col:
                st.markdown("**Size**")

            with action_col:
                st.markdown("**Action**")

            st.divider()

            for index, path in enumerate(filtered_files):

                name_col, format_col, size_col, action_col = (
                    st.columns(
                        [4, 1, 1, 1.5],
                        vertical_alignment="center"
                    )
                )

                report_name = (
                    path.stem
                    .replace("_", " ")
                    .title()
                )

                file_size = (
                    path.stat().st_size / 1024
                )

                with name_col:
                    st.markdown(
                        f"**{report_name}**"
                    )

                with format_col:
                    st.caption(
                        path.suffix
                        .replace(".", "")
                        .upper()
                    )

                with size_col:
                    if file_size >= 1024:
                        st.caption(
                            f"{file_size / 1024:,.2f} MB"
                        )
                    else:
                        st.caption(
                            f"{file_size:,.1f} KB"
                        )

                with action_col:
                    st.download_button(
                        label="↓ Download",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime=mime_types.get(
                            path.suffix.lower(),
                            "application/octet-stream"
                        ),
                        key=f"report_download_{path}",
                        use_container_width=True
                    )

                if index < len(filtered_files) - 1:
                    st.divider()

    st.caption(
        f"Showing {visible_reports} of "
        f"{total_files} generated reports."
    )

    st.divider()

    st.info(
        "Excel and CSV exports reflect your current dashboard "
        "filters. Previously generated reports belong to the "
        "datasets used by the offline analysis scripts."
    )


render_brand()

page = render_navigation()

st.sidebar.divider()

render_section_label("Data Source")

render_section_label("Data Source")

uploaded_file = st.sidebar.file_uploader(
    "Upload Market Dataset",
    type=["csv", "xlsx"],
    label_visibility="collapsed"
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
        try:
            quality_report = pd.read_csv(
                quality_path
            )

        except pd.errors.EmptyDataError:
            quality_report = None

    if invalid_path.exists():
        try:
            invalid_records = pd.read_csv(
                invalid_path
            )

        except pd.errors.EmptyDataError:
            invalid_records = pd.DataFrame()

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

render_section_label("Global Filters")

st.sidebar.button(
    "Reset All Filters",
    on_click=reset_filters,
    use_container_width=True
)

filtered_df = df.copy()

with st.sidebar.expander(
    "Location Filters",
    expanded=True
):
    for column, label in [
        ("state", "State"),
        ("district", "District"),
        ("market", "Market")
    ]:
        filtered_df = filter_dataframe(
            filtered_df,
            column,
            label
        )

with st.sidebar.expander(
    "Commodity Filters",
    expanded=True
):
    for column, label in [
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

render_section_label("Dataset Status")

st.sidebar.metric(
    "Filtered Records",
    format_number(len(filtered_df))
)

st.sidebar.caption(
    f"Total records: {len(df):,}"
)

st.sidebar.caption(
    f"Coverage: {len(filtered_df) / len(df) * 100:.1f}%"
)

dates = df["arrival_date"].dropna()

if not dates.empty:
    if dates.nunique() == 1:
        st.sidebar.caption(
            f"Reporting date: {dates.min():%d %b %Y}"
        )

    else:
        st.sidebar.caption(
            f"Reporting period: "
            f"{dates.min():%d %b %Y} — "
            f"{dates.max():%d %b %Y}"
        )

if uploaded_file is not None:
    st.sidebar.caption(
        f"Source: {uploaded_file.name}"
    )

else:
    st.sidebar.caption(
        "Source: data.gov.in"
    )

if filtered_df.empty:
    st.warning(
        "No records match the selected filters. "
        "Reset or modify your filters."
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
        "The saved model and evaluation metrics belong "
        "to the original training dataset."
    )

    render_predictive_modelling(filtered_df)

elif page == "Data Quality":
    st.caption(
        "Data quality metrics describe the complete dataset."
    )

    render_data_quality(
        df,
        quality_report,
        invalid_records
    )

elif page == "Reports & Downloads":
    render_reports(filtered_df)

st.divider()

left, right = st.columns([4, 1])

with left:
    st.caption(
        "AgriPulse © 2026 | Agricultural Market "
        "Analytics & Price Intelligence Platform"
    )

with right:
    st.caption("Version 1.0")