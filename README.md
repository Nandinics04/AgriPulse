# AgriPulse — Agricultural Market Analytics & Price Intelligence

AgriPulse is an end-to-end data analytics platform that transforms Indian agricultural market (Mandi) price data into interactive visualizations, statistical insights, predictive price estimates, automated Excel reports, and AI-assisted market analysis.

---

## 📊 Dataset

* **Source:** Government of India — Open Government Data Platform (`data.gov.in`)
* **Dataset:** [Current Daily Price of Various Commodities from Various Markets (Mandi)](https://www.data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi)

| Metric | Dataset Coverage |
| :--- | ---: |
| Cleaned Records | 11,947 |
| States | 26 |
| Districts | 387 |
| Markets | 1,077 |
| Commodities | 218 |
| Varieties | 383 |
| Grades | 12 |

---

## ✨ Key Features

* **Data Preprocessing:** Missing value handling, duplicate removal, price validation, and feature engineering (`price_spread`, `price_spread_pct`).
* **Exploratory Data Analysis (EDA):** Commodity distributions, regional comparisons, correlation matrices, and price spread analysis.
* **Statistical Analysis:** 95% confidence intervals, normality tests, Levene's test, Welch's t-test, One-Way ANOVA, and Kruskal-Wallis tests.
* **Predictive Modelling:** NumPy-based Linear and Ridge Regression with baseline comparison evaluated using MAE, RMSE, R², and MAPE.
* **Interactive Dashboard:** Multi-page Streamlit interface with cascading global filters, custom CSV/Excel uploads, and light/dark theme support.
* **Automated Excel Reporting:** Workbook generation with 10 worksheets, dynamic formulas, charts, conditional formatting, and summary tables.
* **AI Market Analyst:** Natural language Q&A grounded in computed dataset statistics using any OpenAI-compatible LLM provider (e.g., Groq, OpenAI).
* **Data Quality Monitoring:** Validation metrics, IQR-based potential anomaly detection, and inspection of flagged records.

---

## 🛠️ Technology Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Statistics | SciPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Predictive Modelling | NumPy |
| Dashboard | Streamlit |
| Excel Reporting | XlsxWriter, OpenPyXL |
| AI Integration | OpenAI SDK (OpenAI-compatible APIs, e.g. Groq), `python-dotenv` |
| Version Control | Git, GitHub |

---

## 📁 Project Structure

```text
AgriPulse/
├── app.py                   # Streamlit dashboard entry point
├── requirements.txt         # Project dependencies
├── .env.example             # Sample environment variables for AI Analyst
├── data/
│   ├── raw/                 # Raw downloaded Mandi CSV data
│   └── processed/           # Cleaned dataset (cleaned_mandi_prices.csv)
├── models/
│   └── best_model.json      # Saved NumPy regression artifact
├── reports/
│   ├── excel/               # Generated multi-sheet Excel workbooks
│   └── predictive_model/    # Model comparison, predictions & feature importance
└── src/
    ├── data_cleaning.py     # Cleaning, validation & feature engineering
    ├── eda.py               # Exploratory analysis & IQR outlier detection
    ├── statistical_analysis.py # Hypothesis tests & confidence intervals
    ├── predictive_model.py  # NumPy regression training & inference
    ├── report_generator.py  # Automated Excel report builder
    ├── ai_insights.py       # Context builder & LLM integration
    └── ui.py                # Custom Streamlit layout, CSS & navigation
