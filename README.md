# 📊 Automated BI Report Generation from Tabular Data

Upload a CSV/Excel file, get an automatic statistical profile (summary stats,
missing values, correlations, category breakdowns, time trends), and use
**Claude (Anthropic API)** to draft a full natural-language Business
Intelligence report — all through a **Streamlit** UI.

## Features

- 📁 Upload CSV or Excel files
- 🔍 Automatic data profiling: shape, dtypes, missing values, duplicates, outliers
- 📈 Interactive charts: distributions, correlation heatmap, category breakdowns
- 🤖 AI-generated BI report (Executive Summary, Key Metrics, Correlations,
  Category Breakdown, Trends, Data Quality Risks, Recommendations)
- ⬇️ Download the generated report as Markdown
- 🔑 Bring your own Anthropic API key (entered in the UI, never stored)

## How it works

1. **`bi_report/analyzer.py`** — computes a structured statistical profile
   from the uploaded dataframe (pandas/numpy). This is the "ground truth"
   data sent to the model, so the LLM reports on real numbers instead of
   hallucinating them.
2. **`bi_report/report_generator.py`** — sends that profile (as JSON) plus a
   small sample of rows to the Anthropic API and asks Claude to write a
   structured BI report in markdown.
3. **`app.py`** — the Streamlit front end that ties it together: upload →
   profile → charts → generate report → download.

## Project structure

```
bi-report-generator/
├── app.py                      # Streamlit UI
├── bi_report/
│   ├── __init__.py
│   ├── analyzer.py             # Data profiling logic
│   └── report_generator.py     # Anthropic API call + prompt design
├── sample_data/
│   └── sample_sales.csv        # Small demo dataset
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd bi-report-generator
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get an Anthropic API key

Create a key at [console.anthropic.com](https://console.anthropic.com/settings/keys).

You can either:
- Paste it directly into the sidebar when the app is running, **or**
- Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY=...` (the app will
  pre-fill the sidebar field from this environment variable if present).

### 3. Run the app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### 4. Try it

Upload `sample_data/sample_sales.csv` to see it working end-to-end, or use
your own CSV/Excel file.

## Notes on design choices

- **Stats first, LLM second**: rather than dumping raw CSV rows into the
  prompt, the app pre-computes stats (means, correlations, missing %, etc.)
  and only sends those numbers plus a small row sample. This keeps the
  report grounded, keeps token usage low, and scales to large files that
  wouldn't fit in a context window.
- **No data leaves your machine except to Anthropic**: the app doesn't use
  any backend/database; your file stays in the Streamlit session, and the
  only network call is the Anthropic API request when you click **Generate
  Report**.

## Possible extensions

- Support multiple files / joins
- Cache profiles to avoid recomputation
- Add PDF export of the report
- Add anomaly detection (e.g., z-score based) as its own section
- Support scheduled/automated report generation via a cron job + CLI script

## License

MIT — feel free to reuse for coursework or personal projects.
