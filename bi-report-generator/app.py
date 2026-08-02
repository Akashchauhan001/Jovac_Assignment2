"""
Automated BI Report Generation from Tabular Data
--------------------------------------------------
Streamlit app: upload a CSV, get an automatic statistical profile,
then generate a natural-language Business Intelligence report using
the Anthropic API (Claude).

Run with:
    streamlit run app.py
"""

import io
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from bi_report.analyzer import build_data_profile, dataframe_sample_markdown
from bi_report.report_generator import generate_report, DEFAULT_MODEL

# Load ANTHROPIC_API_KEY (and anything else) from a local .env file, if present.
load_dotenv()

st.set_page_config(
    page_title="AI BI Report Generator",
    page_icon="📊",
    layout="wide",
)

MODEL_OPTIONS = {
    "Claude Sonnet 5 (balanced, recommended)": "claude-sonnet-5",
    "Claude Opus 4.8 (highest quality, slower)": "claude-opus-4-8",
    "Claude Haiku 4.5 (fastest, cheapest)": "claude-haiku-4-5-20251001",
}


def init_state():
    defaults = {
        "df": None,
        "profile": None,
        "sample_md": None,
        "report_md": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_dataframe(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    if name.endswith(".csv"):
        # Kaggle/real-world CSVs are often NOT valid UTF-8 (Windows-1252, Latin-1, etc).
        # Try a few common encodings before giving up.
        encodings_to_try = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
        last_error = None
        for enc in encodings_to_try:
            try:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding=enc)
            except (UnicodeDecodeError, UnicodeError) as e:
                last_error = e
                continue
        raise ValueError(
            f"Could not decode this CSV with any common encoding "
            f"({', '.join(encodings_to_try)}). Last error: {last_error}"
        )

    raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")


def render_sidebar():
    st.sidebar.header("⚙️ Configuration")

    env_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if env_key:
        st.sidebar.success("✅ API key loaded from .env file")

    api_key = st.sidebar.text_input(
        "Anthropic API Key",
        type="password",
        value=env_key,
        help="Loaded automatically from your .env file if present. "
        "Your key is only used for this session and is never stored or logged.",
    )

    model_label = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
    model = MODEL_OPTIONS[model_label]

    business_context = st.sidebar.text_area(
        "Business context (optional)",
        placeholder="e.g. 'This is monthly sales data for an e-commerce store. "
        "Focus on revenue drivers and customer churn.'",
        height=120,
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Get an API key at [console.anthropic.com](https://console.anthropic.com/settings/keys). "
        "No data is uploaded anywhere except directly to the Anthropic API when you click Generate."
    )

    return api_key, model, business_context


def render_overview(df: pd.DataFrame, profile: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile['n_rows']:,}")
    c2.metric("Columns", profile["n_columns"])
    c3.metric("Missing cells", f"{profile['missing_values']['pct_missing_overall']}%")
    c4.metric("Duplicate rows", profile["duplicate_rows"])

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Column details"):
        st.dataframe(pd.DataFrame(profile["columns"]), use_container_width=True)


def render_charts(df: pd.DataFrame, profile: dict):
    numeric_cols = profile["detected_numeric_columns"]
    categorical_cols = profile["detected_categorical_columns"]

    tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Categories"])

    with tab1:
        if numeric_cols:
            col = st.selectbox("Choose a numeric column", numeric_cols, key="dist_col")
            fig = px.histogram(df, x=col, nbins=40, title=f"Distribution of {col}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns detected.")

    with tab2:
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation heatmap",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least two numeric columns for correlations.")

    with tab3:
        if categorical_cols:
            col = st.selectbox("Choose a categorical column", categorical_cols, key="cat_col")
            counts = df[col].astype(str).value_counts().head(15).reset_index()
            counts.columns = [col, "count"]
            fig = px.bar(counts, x=col, y="count", title=f"Top values in {col}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical columns detected.")


def main():
    init_state()
    st.title("📊 Automated BI Report Generator")
    st.caption(
        "Upload a CSV or Excel file. The app computes a statistical profile, "
        "then uses Claude to draft a natural-language business intelligence report."
    )

    api_key, model, business_context = render_sidebar()

    uploaded_file = st.file_uploader("Upload a data file", type=["csv", "xlsx", "xls"])

    if uploaded_file is not None:
        try:
            df = load_dataframe(uploaded_file)
        except Exception as e:
            st.error(f"Couldn't read that file: {e}")
            return

        st.session_state.df = df
        with st.spinner("Profiling data..."):
            st.session_state.profile = build_data_profile(df)
            st.session_state.sample_md = dataframe_sample_markdown(df)

    if st.session_state.df is not None:
        df = st.session_state.df
        profile = st.session_state.profile

        st.success(f"Loaded **{uploaded_file.name if uploaded_file else 'dataset'}** — "
                   f"{profile['n_rows']:,} rows × {profile['n_columns']} columns")

        render_overview(df, profile)
        render_charts(df, profile)

        st.markdown("---")
        st.subheader("🤖 Generate BI Report")

        generate = st.button("Generate Report", type="primary", disabled=not api_key)
        if not api_key:
            st.info("Enter your Anthropic API key in the sidebar to enable report generation.")

        if generate:
            with st.spinner(f"Asking {model} to draft the report..."):
                try:
                    report = generate_report(
                        profile=profile,
                        sample_markdown=st.session_state.sample_md,
                        api_key=api_key,
                        business_context=business_context,
                        model=model,
                    )
                    st.session_state.report_md = report
                except Exception as e:
                    st.error(f"Report generation failed: {e}")

        if st.session_state.report_md:
            st.markdown("---")
            st.subheader("📄 Generated Report")
            st.markdown(st.session_state.report_md)

            st.download_button(
                "⬇️ Download report as Markdown",
                data=st.session_state.report_md,
                file_name="bi_report.md",
                mime="text/markdown",
            )
    else:
        st.info("👆 Upload a CSV or Excel file to get started.")


if __name__ == "__main__":
    main()
