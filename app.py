import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="SurveyIQ",
    page_icon="📊",
    layout="wide"
)

st.title("SurveyIQ")

st.subheader(
    "Public Opinion & Survey Intelligence Platform"
)

st.write(
    "Transform raw survey data into actionable insights."
)

uploaded_file = st.file_uploader(
    "Upload your survey dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.write("Dataset Shape:", df.shape)

    st.dataframe(df.head(10))