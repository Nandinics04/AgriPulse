import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO

from src.eda import (
    dataset_overview,
    commodity_analysis,
    state_analysis,
    market_analysis,
    detect_outliers,
    correlation_analysis,
    create_pivot_table
)


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/cleaned_mandi_prices.csv"

OUTPUT_DIR = ROOT / "reports/excel"


def create_formats(workbook):
    return {
        "title": workbook.add_format({
            "bold": True,
            "font_size": 20,
            "font_color": "#FFFFFF",
            "bg_color": "#064E3B",
            "valign": "vcenter"
        }),
        "subtitle": workbook.add_format({
            "font_size": 11,
            "font_color": "#64748B"
        }),
        "header": workbook.add_format({
            "bold": True,
            "font_color": "#FFFFFF",
            "bg_color": "#047857",
            "border": 1,
            "border_color": "#047857",
            "text_wrap": True,
            "valign": "vcenter"
        }),
        "number": workbook.add_format({
            "num_format": "#,##0.00"
        }),
        "integer": workbook.add_format({
            "num_format": "#,##0"
        }),
        "date": workbook.add_format({
            "num_format": "dd mmm yyyy"
        }),
        "percentage": workbook.add_format({
            "num_format": '0.00"%"'
        }),
        "kpi_label": workbook.add_format({
            "bold": True,
            "font_color": "#047857",
            "bg_color": "#ECFDF5",
            "align": "center",
            "valign": "vcenter"
        }),
        "kpi_value": workbook.add_format({
            "bold": True,
            "font_size": 24,
            "font_color": "#064E3B",
            "bg_color": "#ECFDF5",
            "align": "center",
            "valign": "vcenter",
            "num_format": "#,##0"
        }),
        "section": workbook.add_format({
            "bold": True,
            "font_size": 13,
            "font_color": "#064E3B"
        }),
        "warning": workbook.add_format({
            "bg_color": "#FEF3C7",
            "font_color": "#92400E"
        }),
        "success": workbook.add_format({
            "bg_color": "#DCFCE7",
            "font_color": "#166534"
        })
    }


def write_dataframe(
    writer,
    df,
    sheet_name,
    formats,
    use_table=True
):
    df = df.copy()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df.to_excel(
        writer,
        sheet_name=sheet_name,
        index=False,
        startrow=1,
        header=False
    )

    worksheet = writer.sheets[sheet_name]

    worksheet.hide_gridlines(2)

    rows, columns = df.shape

    if columns == 0:
        worksheet.write(
            0,
            0,
            "No data available"
        )
        return worksheet

    if rows > 0 and use_table:
        worksheet.add_table(
            0,
            0,
            rows,
            columns - 1,
            {
                "style": "Table Style Medium 4",
                "columns": [
                    {"header": str(column)}
                    for column in df.columns
                ]
            }
        )
    else:
        for index, column in enumerate(df.columns):
            worksheet.write(
                0,
                index,
                str(column),
                formats["header"]
            )

        if rows > 0:
            worksheet.autofilter(
                0,
                0,
                rows,
                columns - 1
            )

    worksheet.set_row(0, 28)

    worksheet.freeze_panes(1, 0)

    for index, column in enumerate(df.columns):
        lengths = (
            df[column]
            .astype(str)
            .str.len()
        )

        max_length = (
            lengths.max()
            if not lengths.empty
            else 0
        )

        width = min(
            max(
                len(str(column)) + 4,
                max_length + 3,
                13
            ),
            45
        )

        column_format = None

        if pd.api.types.is_datetime64_any_dtype(
            df[column]
        ):
            column_format = formats["date"]

        elif pd.api.types.is_numeric_dtype(
            df[column]
        ):
            if (
                "pct" in str(column)
                or "percentage" in str(column)
                or "variation" in str(column)
            ):
                column_format = formats["percentage"]

            elif pd.api.types.is_integer_dtype(
                df[column]
            ):
                column_format = formats["integer"]

            else:
                column_format = formats["number"]

        worksheet.set_column(
            index,
            index,
            width,
            column_format
        )

    return worksheet


def create_quality_summary(df):
    validations = {
        "Total Records": len(df),
        "Missing Values": int(
            df.isna().sum().sum()
        ),
        "Duplicate Records": int(
            df.duplicated().sum()
        ),
        "Non-positive Minimum Prices": int(
            (df["min_price"] <= 0).sum()
        ),
        "Modal Price Below Minimum": int(
            (
                df["modal_price"] <
                df["min_price"]
            ).sum()
        ),
        "Modal Price Above Maximum": int(
            (
                df["modal_price"] >
                df["max_price"]
            ).sum()
        ),
        "Invalid Dates": int(
            df["arrival_date"].isna().sum()
        )
    }

    return pd.DataFrame(
        list(validations.items()),
        columns=["Metric", "Value"]
    )


def create_data_dictionary():
    return pd.DataFrame([
        ["state", "Geographical state"],
        ["district", "District name"],
        ["market", "Agricultural market"],
        ["commodity", "Agricultural commodity"],
        ["variety", "Commodity variety"],
        ["grade", "Commodity grade"],
        ["arrival_date", "Reporting date"],
        ["min_price", "Minimum reported price"],
        ["max_price", "Maximum reported price"],
        ["modal_price", "Reported modal price"],
        ["price_spread", "Maximum minus minimum price"],
        [
            "price_spread_pct",
            "Price spread divided by modal price multiplied by 100"
        ],
        [
            "mid_price",
            "Average of minimum and maximum price"
        ],
        [
            "modal_mid_difference",
            "Modal price minus midpoint price"
        ]
    ], columns=[
        "Column",
        "Description"
    ])


def create_dashboard(
    writer,
    df,
    overview,
    formats,
    selection
):
    workbook = writer.book

    worksheet = writer.sheets[
        "Executive Summary"
    ]

    worksheet.hide_gridlines(2)

    worksheet.set_column("A:P", 12)

    worksheet.set_row(0, 35)

    worksheet.merge_range(
        "A1:P1",
        "AGRIPULSE | MARKET INTELLIGENCE",
        formats["title"]
    )

    worksheet.merge_range(
        "A2:P2",
        "Agricultural Market Analytics & Price Intelligence",
        formats["subtitle"]
    )

    metrics = [
        ("Total Records", overview["total_records"]),
        ("States", overview["total_states"]),
        ("Markets", overview["total_markets"]),
        ("Commodities", overview["total_commodities"]),
        ("Districts", overview["total_districts"]),
        ("Varieties", overview["total_varieties"]),
        ("Grades", overview["total_grades"]),
        ("Reporting Dates", overview["total_dates"])
    ]

    for index, (label, value) in enumerate(metrics):
        row = 3 + (index // 4) * 4

        column = (index % 4) * 4

        worksheet.merge_range(
            row,
            column,
            row,
            column + 3,
            label,
            formats["kpi_label"]
        )

        worksheet.merge_range(
            row + 1,
            column,
            row + 2,
            column + 3,
            value,
            formats["kpi_value"]
        )

    commodity_counts = (
        df["commodity"]
        .value_counts()
        .head(10)
        .rename_axis("Commodity")
        .reset_index(name="Records")
    )

    state_counts = (
        df["state"]
        .value_counts()
        .head(10)
        .rename_axis("State")
        .reset_index(name="Records")
    )

    commodity_start = 42

    state_start = 42

    worksheet.write(
        commodity_start,
        0,
        "Commodity",
        formats["header"]
    )

    worksheet.write(
        commodity_start,
        1,
        "Records",
        formats["header"]
    )

    for index, record in enumerate(
        commodity_counts.itertuples(index=False)
    ):
        worksheet.write(
            commodity_start + index + 1,
            0,
            record.Commodity
        )

        worksheet.write(
            commodity_start + index + 1,
            1,
            record.Records
        )

    worksheet.write(
        state_start,
        4,
        "State",
        formats["header"]
    )

    worksheet.write(
        state_start,
        5,
        "Records",
        formats["header"]
    )

    for index, record in enumerate(
        state_counts.itertuples(index=False)
    ):
        worksheet.write(
            state_start + index + 1,
            4,
            record.State
        )

        worksheet.write(
            state_start + index + 1,
            5,
            record.Records
        )

    commodity_chart = workbook.add_chart({
        "type": "bar"
    })

    commodity_chart.add_series({
        "name": "Reported Records",
        "categories": [
            "Executive Summary",
            commodity_start + 1,
            0,
            commodity_start + len(commodity_counts),
            0
        ],
        "values": [
            "Executive Summary",
            commodity_start + 1,
            1,
            commodity_start + len(commodity_counts),
            1
        ],
        "fill": {
            "color": "#059669"
        },
        "border": {
            "none": True
        },
        "data_labels": {
            "value": True
        }
    })

    commodity_chart.set_title({
        "name": "Top 10 Reported Commodities"
    })

    commodity_chart.set_y_axis({
        "reverse": True
    })

    commodity_chart.set_legend({
        "none": True
    })

    commodity_chart.set_size({
        "width": 650,
        "height": 360
    })

    state_chart = workbook.add_chart({
        "type": "column"
    })

    state_chart.add_series({
        "name": "Reported Records",
        "categories": [
            "Executive Summary",
            state_start + 1,
            4,
            state_start + len(state_counts),
            4
        ],
        "values": [
            "Executive Summary",
            state_start + 1,
            5,
            state_start + len(state_counts),
            5
        ],
        "fill": {
            "color": "#059669"
        },
        "border": {
            "none": True
        }
    })

    state_chart.set_title({
        "name": "State-wise Reporting Coverage"
    })

    state_chart.set_legend({
        "none": True
    })

    state_chart.set_size({
        "width": 650,
        "height": 360
    })

    worksheet.insert_chart(
        "A14",
        commodity_chart
    )

    worksheet.insert_chart(
        "I14",
        state_chart
    )

    worksheet.merge_range(
        "A34:P34",
        "EXCEL FORMULA-BASED METRICS",
        formats["section"]
    )

    price_column = (
        df.columns.get_loc("modal_price")
    )

    from xlsxwriter.utility import xl_col_to_name

    price_letter = xl_col_to_name(
        price_column
    )

    price_range = (
        f"'Market Data'!"
        f"{price_letter}2:"
        f"{price_letter}{len(df) + 1}"
    )

    formulas = [
        (
            "Average Modal Price",
            f"=AVERAGE({price_range})",
            float(df["modal_price"].mean())
        ),
        (
            "Median Modal Price",
            f"=MEDIAN({price_range})",
            float(df["modal_price"].median())
        ),
        (
            "Minimum Modal Price",
            f"=MIN({price_range})",
            float(df["modal_price"].min())
        ),
        (
            "Maximum Modal Price",
            f"=MAX({price_range})",
            float(df["modal_price"].max())
        )
    ]

    for index, (label, formula, value) in enumerate(
        formulas
    ):
        row = 34 + index

        worksheet.merge_range(
            row,
            0,
            row,
            3,
            label
        )

        worksheet.write_formula(
            row,
            4,
            formula,
            formats["number"],
            value
        )

    worksheet.merge_range(
        "A40:P40",
        "Regional comparison: " + " | ".join(selection),
        formats["subtitle"]
    )

    worksheet.merge_range(
        "A41:P41",
        "Record counts represent reporting coverage, not demand.",
        formats["subtitle"]
    )

    worksheet.freeze_panes(2, 0)


def generate_excel_report(df):
    if df.empty:
        raise ValueError(
            "Cannot generate a report from an empty dataset."
        )

    df = df.copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        errors="coerce"
    )

    output = BytesIO()

    overview = dataset_overview(df)

    commodities = commodity_analysis(df)

    selection = (
        df.groupby(
            ["commodity", "variety", "grade"]
        )
        .size()
        .sort_values(ascending=False)
        .index[0]
    )

    commodity, variety, grade = selection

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

    pivot = create_pivot_table(df)

    pivot = pivot.reset_index()

    correlation = (
        correlation_analysis(df)
        .rename_axis("Feature")
        .reset_index()
    )

    _, outliers = detect_outliers(df)

    quality = create_quality_summary(df)

    dictionary = create_data_dictionary()

    with pd.ExcelWriter(
        output,
        engine="xlsxwriter",
        datetime_format="dd mmm yyyy",
        engine_kwargs={
            "options": {
                "strings_to_formulas": False,
                "strings_to_urls": False
            }
        }
    ) as writer:

        workbook = writer.book

        formats = create_formats(workbook)

        summary = workbook.add_worksheet(
            "Executive Summary"
        )

        writer.sheets[
            "Executive Summary"
        ] = summary

        data_sheet = write_dataframe(
            writer,
            df,
            "Market Data",
            formats
        )

        commodity_sheet = write_dataframe(
            writer,
            commodities,
            "Commodity Analysis",
            formats
        )

        state_sheet = write_dataframe(
            writer,
            states,
            "Regional Analysis",
            formats
        )

        market_sheet = write_dataframe(
            writer,
            markets,
            "Market Analysis",
            formats
        )

        pivot_sheet = write_dataframe(
            writer,
            pivot,
            "Price Pivot",
            formats,
            use_table=False
        )

        correlation_sheet = write_dataframe(
            writer,
            correlation,
            "Correlation",
            formats,
            use_table=False
        )

        write_dataframe(
            writer,
            outliers,
            "Price Anomalies",
            formats
        )

        quality_sheet = write_dataframe(
            writer,
            quality,
            "Data Quality",
            formats
        )

        dictionary_sheet = write_dataframe(
            writer,
            dictionary,
            "Data Dictionary",
            formats
        )

        dictionary_sheet.set_column(
            "B:B",
            70
        )

        modal_index = df.columns.get_loc(
            "modal_price"
        )

        data_sheet.conditional_format(
            1,
            modal_index,
            len(df),
            modal_index,
            {
                "type": "data_bar",
                "bar_color": "#10B981"
            }
        )

        for worksheet, frame in [
            (commodity_sheet, commodities),
            (state_sheet, states),
            (market_sheet, markets)
        ]:
            if (
                not frame.empty
                and "average_price" in frame.columns
            ):
                column_index = (
                    frame.columns.get_loc(
                        "average_price"
                    )
                )

                worksheet.conditional_format(
                    1,
                    column_index,
                    len(frame),
                    column_index,
                    {
                        "type": "3_color_scale",
                        "min_color": "#DCFCE7",
                        "mid_color": "#FEF3C7",
                        "max_color": "#FCA5A5"
                    }
                )

        for index in range(1, len(pivot.columns)):
            pivot_sheet.conditional_format(
                1,
                index,
                len(pivot),
                index,
                {
                    "type": "3_color_scale",
                    "min_color": "#DCFCE7",
                    "mid_color": "#FEF3C7",
                    "max_color": "#FCA5A5"
                }
            )

        correlation_sheet.conditional_format(
            1,
            1,
            len(correlation),
            len(correlation.columns) - 1,
            {
                "type": "3_color_scale",
                "min_type": "num",
                "min_value": -1,
                "min_color": "#EF4444",
                "mid_type": "num",
                "mid_value": 0,
                "mid_color": "#FFFFFF",
                "max_type": "num",
                "max_value": 1,
                "max_color": "#10B981"
            }
        )

        quality_sheet.conditional_format(
            2,
            1,
            len(quality),
            1,
            {
                "type": "cell",
                "criteria": "==",
                "value": 0,
                "format": formats["success"]
            }
        )

        quality_sheet.conditional_format(
            2,
            1,
            len(quality),
            1,
            {
                "type": "cell",
                "criteria": ">",
                "value": 0,
                "format": formats["warning"]
            }
        )

        create_dashboard(
            writer,
            df,
            overview,
            formats,
            selection
        )

    output.seek(0)

    return output.getvalue()


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["arrival_date"]
    )

    report = generate_excel_report(df)

    output_path = (
        OUTPUT_DIR /
        "AgriPulse_Market_Report.xlsx"
    )

    output_path.write_bytes(report)

    print("Excel report generated successfully.")

    print(f"Records: {len(df):,}")

    print(f"Report: {output_path}")

    print(
        f"File size: "
        f"{output_path.stat().st_size / 1024:,.2f} KB"
    )


if __name__ == "__main__":
    main()