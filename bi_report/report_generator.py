"""
report_generator.py
--------------------
Sends the structured data profile (from analyzer.py) to the Anthropic API
and gets back a natural-language Business Intelligence report.

We deliberately send the *computed statistics*, not the raw dataset, so:
  1) the model can't hallucinate numbers it wasn't given, and
  2) large datasets don't blow the context window / cost.
"""

from __future__ import annotations

import json

import anthropic

DEFAULT_MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = """You are a senior business intelligence analyst. You write clear,
executive-friendly reports from statistical summaries of tabular datasets.

Rules:
- Only use the numbers provided in the data profile / sample rows. Never invent figures.
- Structure the report with markdown headings.
- Be specific: reference actual column names, values, and percentages from the profile.
- Call out data quality issues (missing values, duplicates, outliers) where relevant.
- Keep language professional and concise; avoid filler phrases.
- If the profile lacks the information to answer something (e.g., no date column for
  trend analysis), say so plainly instead of guessing.
"""

REPORT_SECTIONS = """Structure the report with these sections:

1. **Executive Summary** — 3-5 sentences on what this dataset is and the headline findings.
2. **Dataset Overview** — size, columns, data types, data quality (missing values, duplicates).
3. **Key Metrics & Distributions** — notable stats for the most important numeric columns.
4. **Correlations & Relationships** — the strongest relationships found, with plain-language interpretation.
5. **Category Breakdown** — dominant categories/segments and what they suggest.
6. **Trends Over Time** — only include this section if trend data was provided.
7. **Risks & Data Quality Notes** — outliers, missing data, anything that could mislead a decision-maker.
8. **Recommendations** — 3-5 concrete, actionable next steps for the business.
"""


def _build_user_prompt(profile: dict, sample_markdown: str, business_context: str) -> str:
    context_block = (
        f"Business context provided by the user:\n{business_context}\n\n"
        if business_context.strip()
        else ""
    )
    return f"""{context_block}Here is a statistical profile of the dataset (JSON):

```json
{json.dumps(profile, indent=2, default=str)}
```

Here is a small sample of the raw rows for context:

{sample_markdown}

Write a full Business Intelligence report based only on this data.

{REPORT_SECTIONS}
"""


def generate_report(
    profile: dict,
    sample_markdown: str,
    api_key: str,
    business_context: str = "",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4000,
) -> str:
    """Call the Anthropic API and return the generated markdown report as a string."""

    client = anthropic.Anthropic(api_key=api_key)

    user_prompt = _build_user_prompt(profile, sample_markdown, business_context)

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    text_parts = [block.text for block in response.content if block.type == "text"]
    return "\n".join(text_parts).strip()
