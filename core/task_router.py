"""Intelligent ML task routing and feature-leakage diagnostics."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import pandas as pd


def detect_task_type(df: pd.DataFrame, target_column: Optional[str]) -> str:
    """Detect whether the workflow is classification, regression, time-series/regression, or clustering."""
    if target_column is None or target_column == "None" or target_column == "":
        return "clustering"

    if target_column not in df.columns:
        return "unknown"

    target = df[target_column]
    unique_count = int(target.nunique(dropna=True))

    datetime_candidates = []
    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        if col == target_column:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            converted = pd.to_datetime(df[col], errors="coerce")
        if len(df) > 0 and converted.notna().mean() > 0.8:
            datetime_candidates.append(col)

    if len(datetime_candidates) > 0 and pd.api.types.is_numeric_dtype(target):
        return "time-series/regression"

    if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
        if unique_count <= 10:
            return "classification"
        return "regression"

    return "classification"


def analyze_target_diagnostics(
    df: pd.DataFrame,
    target_column: Optional[str],
    task_type: str,
) -> Dict[str, Any]:
    """Check class imbalance, missing targets, and high-correlation target leakage suspects."""
    if not target_column or target_column not in df.columns or task_type == "clustering":
        return {"imbalance_ratio": 1.0, "class_distribution": {}, "leakage_suspects": []}

    target = df[target_column].dropna()
    leakage_suspects: List[str] = []

    if task_type == "classification":
        counts = target.value_counts()
        dist = {str(k): int(v) for k, v in counts.items()}
        ratio = round(float(counts.max() / max(1, counts.min())), 2) if len(counts) > 1 else 1.0
        y_num = pd.factorize(df[target_column])[0]
        for col in df.select_dtypes(include=["number"]).columns:
            if col == target_column or df[col].nunique(dropna=True) <= 1:
                continue
            corr = abs(float(df[col].fillna(df[col].median()).corr(pd.Series(y_num, index=df.index))))
            if corr >= 0.96:
                leakage_suspects.append(f"{col} (r={corr:.2f})")
        return {"imbalance_ratio": ratio, "class_distribution": dist, "leakage_suspects": leakage_suspects}

    y_vals = pd.to_numeric(df[target_column], errors="coerce")
    for col in df.select_dtypes(include=["number"]).columns:
        if col == target_column or df[col].nunique(dropna=True) <= 1:
            continue
        corr = abs(float(df[col].corr(y_vals)))
        if corr >= 0.97:
            leakage_suspects.append(f"{col} (r={corr:.2f})")

    return {"imbalance_ratio": 1.0, "class_distribution": {}, "leakage_suspects": leakage_suspects}
