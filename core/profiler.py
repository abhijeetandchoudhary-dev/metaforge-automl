"""Dataset profiling, ID/constant detection, and meta-feature extraction."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Create an enriched Dataset Passport with column roles and meta-features."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    categorical_cols = list(df.select_dtypes(include=["object", "category", "bool", "string"]).columns)

    datetime_cols: List[str] = []
    for col in categorical_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            converted = pd.to_datetime(df[col], errors="coerce")
        if len(df) > 0 and converted.notna().mean() > 0.8:
            datetime_cols.append(col)

    id_cols: List[str] = []
    constant_cols: List[str] = []
    for col in df.columns:
        nunique = int(df[col].nunique(dropna=True))
        if nunique <= 1 and n_rows > 1:
            constant_cols.append(col)
        elif col not in datetime_cols and n_rows >= 20:
            ratio = nunique / max(1, n_rows)
            col_lower = col.lower()
            is_string_key = col in categorical_cols and ratio >= 0.9
            named_id = ("id" in col_lower or col_lower.endswith("_key")) and ratio >= 0.85
            if is_string_key or named_id:
                id_cols.append(col)

    skew_vals = []
    outlier_rates = []
    for col in numeric_cols:
        series = df[col].dropna().astype(float)
        if len(series) >= 5 and series.std() > 0:
            skew_vals.append(abs(float(series.skew())))
            q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                outliers = ((series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))).mean()
                outlier_rates.append(float(outliers))

    missing_dict = {str(k): int(v) for k, v in df.isnull().sum().to_dict().items()}
    total_cells = max(1, n_rows * n_cols)
    missing_ratio = sum(missing_dict.values()) / total_cells

    column_stats = []
    for col in df.columns:
        role = (
            "datetime"
            if col in datetime_cols
            else "identifier"
            if col in id_cols
            else "constant"
            if col in constant_cols
            else "numeric"
            if col in numeric_cols
            else "categorical"
        )
        column_stats.append(
            {
                "name": str(col),
                "role": role,
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isnull().sum()),
                "unique": int(df[col].nunique(dropna=True)),
            }
        )

    meta_features = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "log_rows": round(math.log10(max(1, n_rows)), 3),
        "dimensionality_ratio": round(n_cols / max(1, n_rows), 4),
        "numeric_ratio": round(len(numeric_cols) / max(1, n_cols), 3),
        "categorical_ratio": round(max(0, len(categorical_cols) - len(datetime_cols)) / max(1, n_cols), 3),
        "missing_ratio": round(missing_ratio, 4),
        "mean_abs_skew": round(float(np.mean(skew_vals)) if skew_vals else 0.0, 3),
        "mean_outlier_ratio": round(float(np.mean(outlier_rates)) if outlier_rates else 0.0, 4),
        "has_datetime": len(datetime_cols) > 0,
        "id_column_count": len(id_cols),
    }

    return {
        "rows": n_rows,
        "columns": n_cols,
        "column_names": [str(c) for c in df.columns],
        "missing_values": missing_dict,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "id_columns": id_cols,
        "constant_columns": constant_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "column_stats": column_stats,
        "meta_features": meta_features,
    }


def data_quality_score(profile: Dict[str, Any]) -> float:
    """Compute a 0–100 dataset quality score accounting for missingness, duplicates, and noise."""
    total_cells = profile["rows"] * profile["columns"]
    if total_cells == 0:
        return 0.0

    missing_ratio = sum(profile["missing_values"].values()) / total_cells
    duplicate_penalty = min(profile["duplicate_rows"] / max(profile["rows"], 1), 1.0)
    const_penalty = min(len(profile.get("constant_columns", [])) / max(profile["columns"], 1), 0.3)

    score = 100.0 - (missing_ratio * 60.0) - (duplicate_penalty * 35.0) - (const_penalty * 20.0)
    return round(max(score, 0.0), 2)
