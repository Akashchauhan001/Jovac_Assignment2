"""
analyzer.py
-----------
Turns a raw pandas DataFrame into a structured "data profile" dictionary
that summarizes shape, types, missing values, distributions, correlations,
outliers, and (if present) time trends. This profile is what gets fed to
the LLM so the report is grounded in real numbers rather than guesses.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _safe_round(value, ndigits=3):
    try:
        if pd.isna(value):
            return None
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return value


def build_data_profile(df: pd.DataFrame, max_categories: int = 8) -> dict:
    """Build a JSON-serializable summary of a dataframe for BI reporting."""

    profile: dict = {}

    # --- Basic shape / schema -------------------------------------------------
    profile["n_rows"] = int(df.shape[0])
    profile["n_columns"] = int(df.shape[1])
    profile["columns"] = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()

    # Try to auto-detect date-like text columns that pandas didn't parse
    for col in df.columns:
        if col in numeric_cols or col in datetime_cols:
            continue
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(20)
            if len(sample) == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() > 0.8:
                datetime_cols.append(col)

    categorical_cols = [c for c in df.columns if c not in numeric_cols and c not in datetime_cols]

    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": _safe_round(df[col].isna().mean() * 100, 2),
            "unique_count": int(df[col].nunique(dropna=True)),
        }
        profile["columns"].append(col_info)

    # --- Missing values overview ----------------------------------------------
    total_cells = df.shape[0] * df.shape[1]
    total_missing = int(df.isna().sum().sum())
    profile["missing_values"] = {
        "total_missing_cells": total_missing,
        "pct_missing_overall": _safe_round((total_missing / total_cells) * 100 if total_cells else 0, 2),
        "columns_with_missing": [
            c["name"] for c in profile["columns"] if c["missing_count"] > 0
        ],
    }

    # --- Duplicate rows ----------------------------------------------------
    profile["duplicate_rows"] = int(df.duplicated().sum())

    # --- Numeric summary ---------------------------------------------------
    numeric_summary = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        numeric_summary[col] = {
            "mean": _safe_round(series.mean()),
            "median": _safe_round(series.median()),
            "std": _safe_round(series.std()),
            "min": _safe_round(series.min()),
            "max": _safe_round(series.max()),
            "q1": _safe_round(q1),
            "q3": _safe_round(q3),
            "outlier_count": int(outliers.shape[0]),
            "skew": _safe_round(series.skew()),
        }
    profile["numeric_summary"] = numeric_summary

    # --- Categorical summary ------------------------------------------------
    categorical_summary = {}
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue
        value_counts = series.value_counts().head(max_categories)
        categorical_summary[col] = {
            "top_values": [
                {"value": v, "count": int(c), "pct": _safe_round(c / len(series) * 100, 2)}
                for v, c in value_counts.items()
            ],
            "n_unique": int(series.nunique()),
        }
    profile["categorical_summary"] = categorical_summary

    # --- Correlations (numeric only, top pairs) -----------------------------
    correlations = []
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True)
        pairs = []
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1 :]:
                val = corr_matrix.loc[c1, c2]
                if pd.notna(val):
                    pairs.append((c1, c2, float(val)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for c1, c2, val in pairs[:10]:
            correlations.append({"col_1": c1, "col_2": c2, "correlation": _safe_round(val)})
    profile["top_correlations"] = correlations

    # --- Time trends (if a datetime column + numeric columns exist) ---------
    trends = {}
    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        try:
            tmp = df.copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna(subset=[date_col]).sort_values(date_col)
            if not tmp.empty:
                span_days = (tmp[date_col].max() - tmp[date_col].min()).days
                freq = "M" if span_days > 120 else ("W" if span_days > 30 else "D")
                for col in numeric_cols[:5]:
                    resampled = tmp.set_index(date_col)[col].resample(freq).mean().dropna()
                    if len(resampled) >= 2:
                        pct_change = _safe_round(
                            (resampled.iloc[-1] - resampled.iloc[0])
                            / (abs(resampled.iloc[0]) if resampled.iloc[0] != 0 else 1)
                            * 100,
                            2,
                        )
                        trends[col] = {
                            "date_column": date_col,
                            "period_start": str(resampled.index[0].date()),
                            "period_end": str(resampled.index[-1].date()),
                            "start_value": _safe_round(resampled.iloc[0]),
                            "end_value": _safe_round(resampled.iloc[-1]),
                            "pct_change": pct_change,
                        }
        except Exception:
            pass
    profile["trends"] = trends

    profile["detected_datetime_columns"] = datetime_cols
    profile["detected_numeric_columns"] = numeric_cols
    profile["detected_categorical_columns"] = categorical_cols

    return profile


def dataframe_sample_markdown(df: pd.DataFrame, n: int = 8) -> str:
    """Small markdown preview of the data to give the LLM concrete context."""
    return df.head(n).to_markdown(index=False)
