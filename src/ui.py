import streamlit as st

from html import escape


def initialize_theme():
    pass


def get_theme():
    try:
        theme = st.context.theme.type
    except AttributeError:
        theme = "light"

    if theme == "dark":
        return {
            "background": "#000000",
            "surface": "#111111",
            "surface_hover": "#1C1C1C",
            "border": "#292929",
            "text": "#FFFFFF",
            "muted": "#D4D4D4",
            "primary": "#10B981",
            "grid": "#262626",
            "plotly": "plotly_dark"
        }

    return {
        "background": "#FFFFFF",
        "surface": "#F8F9FA",
        "surface_hover": "#F0F0F0",
        "border": "#E5E7EB",
        "text": "#111111",
        "muted": "#64748B",
        "primary": "#059669",
        "grid": "#E5E7EB",
        "plotly": "plotly_white"
    }


def apply_styles():
    st.markdown("""
    <style>

    .block-container {
        max-width: 1600px;
        padding: 2.5rem 2rem 1.5rem;
    }

    [data-testid="stHeader"] {
        background: var(--background-color);
    }

    .stAppDeployButton {
        display: none;
    }

    [data-testid="stSidebar"] {
        background: var(--secondary-background-color);
        border-right: 1px solid rgba(128,128,128,0.18);
    }

    [data-testid="stSidebarHeader"] {
        padding: 0.4rem 0.8rem 0 !important;
        min-height: 2rem !important;
        height: 2rem !important;
    }

    [data-testid="stSidebarUserContent"] {
        padding: 0.2rem 0.8rem 1rem !important;
    }

    [data-testid="stSidebar"]
    [data-testid="stVerticalBlock"] {
        gap: 0.3rem;
    }

    h1, h2, h3, h4 {
        color: var(--text-color) !important;
        font-weight: 650 !important;
        letter-spacing: -0.6px;
    }

    h1 {
        font-size: 1.9rem !important;
        padding: 0 !important;
        margin-bottom: 0.3rem !important;
    }

    h2 {
        font-size: 1.35rem !important;
    }

    h3 {
        font-size: 1.05rem !important;
    }

    [data-testid="stCaptionContainer"] {
        opacity: 0.8;
    }

    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 10px;
        padding: 16px 18px;
        min-height: 100px;
        height: 100%;
    }

    [data-testid="stMetric"]:hover {
        border-color: #059669;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--text-color) !important;
        font-size: 0.82rem !important;
        font-weight: 500;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-color) !important;
        font-size: 1.75rem !important;
        font-weight: 650;
        letter-spacing: -0.8px;
    }

    [data-testid="stPlotlyChart"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.20);
        border-radius: 12px;
        padding: 10px;
        overflow: hidden;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(128,128,128,0.20);
        border-radius: 8px;
        overflow: hidden;
    }

    [data-testid="stHorizontalBlock"] {
        gap: 1rem;
        align-items: stretch;
    }

    hr {
        border-color: rgba(128,128,128,0.20) !important;
        margin: 0.6rem 0 !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 7px;
        min-height: 36px;
        font-size: 0.85rem;
        font-weight: 500;
        transition: all 0.15s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #059669;
        color: #059669;
    }

    [data-testid="stSidebar"] .stButton {
        margin: 0 0 2px 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        min-height: 39px;
        height: 39px;
        padding: 0.4rem 0.75rem !important;
        border: 1px solid transparent;
        border-radius: 6px;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        background: transparent;
        color: var(--text-color);
    }

    [data-testid="stSidebar"] .stButton > button > div {
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 0.5rem;
    }

    [data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] {
        width: 100%;
        text-align: left !important;
    }

    [data-testid="stSidebar"] .stButton > button p {
        width: 100%;
        text-align: left !important;
        font-size: 0.85rem !important;
        font-weight: 500;
        margin: 0 !important;
        white-space: nowrap;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(5,150,105,0.09);
        color: #059669;
    }

    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: rgba(5,150,105,0.14) !important;
        color: var(--text-color) !important;
        border: 1px solid rgba(5,150,105,0.15);
        border-left: 3px solid #059669;
        font-weight: 600;
    }

    [data-testid="stSidebar"] .stButton > button[kind="primary"] p {
        color: var(--text-color) !important;
        font-weight: 600 !important;
    }

    [data-testid="stExpander"] {
        border-radius: 8px;
    }

    [data-testid="stExpander"] details {
        background: var(--background-color) !important;
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 8px;
        overflow: hidden;
    }

    [data-testid="stExpander"] summary {
        background: var(--secondary-background-color) !important;
        color: var(--text-color) !important;
        padding: 0.65rem 0.85rem;
    }

    [data-testid="stExpander"] summary p {
        color: var(--text-color) !important;
        font-weight: 500;
    }

    [data-testid="stExpander"] summary svg {
        color: var(--text-color) !important;
    }

    [data-testid="stExpander"] summary:hover {
        background: rgba(128,128,128,0.10) !important;
    }

    [data-testid="stExpanderDetails"] {
        background: var(--background-color) !important;
        color: var(--text-color) !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: var(--background-color);
        border: 1px dashed rgba(128,128,128,0.35);
        border-radius: 8px;
    }

    [data-testid="stWidgetLabel"] p {
        color: var(--text-color) !important;
    }

    [data-baseweb="tab-list"] {
        gap: 14px;
        border-bottom: 1px solid rgba(128,128,128,0.20);
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0 5px 10px;
        margin-top: -4px;
    }

    .brand-logo {
        width: 38px;
        height: 38px;
        flex-shrink: 0;
        background: #059669;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
    }

    .brand-name {
        font-size: 22px;
        font-weight: 700;
        color: var(--text-color);
        letter-spacing: -0.7px;
        line-height: 1.2;
    }

    .brand-caption {
        color: var(--text-color);
        opacity: 0.65;
        font-size: 9px;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    .section-label {
        display: block;
        color: var(--text-color);
        opacity: 0.65;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin: 12px 5px 8px;
        padding: 0;
        line-height: 1.4;
    }

    .breadcrumb {
        color: var(--text-color);
        opacity: 0.65;
        font-size: 12px;
        margin-bottom: 8px;
    }

    .page-description {
        color: var(--text-color);
        opacity: 0.8;
        font-size: 13px;
        margin-bottom: 12px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 2rem 1rem;
        }

        h1 {
            font-size: 1.5rem !important;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
        }
    }

    </style>
    """, unsafe_allow_html=True)


def render_brand():
    st.sidebar.markdown("""
    <div class="brand">
        <div class="brand-logo">🌾</div>
        <div>
            <div class="brand-name">AgriPulse</div>
            <div class="brand-caption">
                MARKET INTELLIGENCE
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section_label(label):
    st.sidebar.markdown(
        f'<div class="section-label">'
        f'{escape(label)}</div>',
        unsafe_allow_html=True
    )


def render_theme_toggle():
    pass


def render_navigation():
    pages = {
        "Executive Overview": ":material/dashboard:",
        "Commodity Analytics": ":material/bar_chart:",
        "Regional Market Analysis": ":material/public:",
        "Statistical Analysis": ":material/analytics:",
        "Predictive Modelling": ":material/trending_up:",
        "AI Market Analyst": ":material/auto_awesome:",
        "Data Quality": ":material/verified:",
        "Reports & Exports": ":material/download:"
    }

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Executive Overview"

    for page, icon in pages.items():
        active = st.session_state.active_page == page

        if st.sidebar.button(
            page,
            icon=icon,
            key=f"nav_{page}",
            type="primary" if active else "secondary",
            width="stretch"
        ):
            st.session_state.active_page = page
            st.rerun()

    return st.session_state.active_page


def render_page_header(title, description):
    st.markdown(
        f'<div class="breadcrumb">'
        f'Workspace / {escape(title)}</div>',
        unsafe_allow_html=True
    )

    st.title(title)

    st.markdown(
        f'<div class="page-description">'
        f'{escape(description)}</div>',
        unsafe_allow_html=True
    )


def render_chart(fig, height=340, key=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial, sans-serif",
            size=12
        ),
        title=dict(
            font=dict(size=15),
            x=0.02,
            xanchor="left"
        ),
        margin=dict(
            l=15,
            r=20,
            t=55,
            b=25
        ),
        height=height,
        colorway=[
            "#10B981",
            "#38BDF8",
            "#818CF8",
            "#F59E0B",
            "#F472B6",
            "#14B8A6"
        ],
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11)
        ),
        legend_title_text=""
    )

    fig.update_xaxes(
        gridcolor="rgba(128,128,128,0.15)",
        zerolinecolor="rgba(128,128,128,0.20)",
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="rgba(128,128,128,0.15)",
        zerolinecolor="rgba(128,128,128,0.20)",
        automargin=True
    )

    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit",
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
            "displayModeBar": False
        }
    )
