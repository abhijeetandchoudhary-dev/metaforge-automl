"""Meta-learning & multi-objective model recommendation engine."""

from __future__ import annotations

from typing import Any, Dict, List

MODEL_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "classification": {
        "Logistic Regression": {
            "speed": 0.95,
            "interpretability": 0.95,
            "accuracy_prior": 0.74,
            "reason": "Linear coefficients give transparent feature attributions with sub-millisecond inference.",
        },
        "Random Forest Classifier": {
            "speed": 0.76,
            "interpretability": 0.65,
            "accuracy_prior": 0.88,
            "reason": "Bagged trees resist outliers, mixed feature types, and non-linear sensor interactions.",
        },
        "Extra Trees Classifier": {
            "speed": 0.82,
            "interpretability": 0.62,
            "accuracy_prior": 0.87,
            "reason": "Randomized splits reduce variance and train faster than standard Random Forest.",
        },
        "HistGradientBoosting Classifier": {
            "speed": 0.84,
            "interpretability": 0.50,
            "accuracy_prior": 0.91,
            "reason": "Histogram gradient boosting excels on tabular numerical interactions and native missingness.",
        },
        "Support Vector Machine (RBF)": {
            "speed": 0.58,
            "interpretability": 0.35,
            "accuracy_prior": 0.83,
            "reason": "Effective margin classifier on compact, well-scaled numeric industrial datasets.",
        },
        "Neural MLP Classifier": {
            "speed": 0.52,
            "interpretability": 0.25,
            "accuracy_prior": 0.81,
            "reason": "Captures smooth continuous boundaries once features are standardized.",
        },
    },
    "regression": {
        "Ridge Regression": {
            "speed": 0.96,
            "interpretability": 0.94,
            "accuracy_prior": 0.72,
            "reason": "L2-regularized linear baseline with deterministic closed-form / fast optimization.",
        },
        "Random Forest Regressor": {
            "speed": 0.74,
            "interpretability": 0.65,
            "accuracy_prior": 0.87,
            "reason": "Handles non-linear physical thresholds and skewed sensor telemetry reliably.",
        },
        "Extra Trees Regressor": {
            "speed": 0.80,
            "interpretability": 0.62,
            "accuracy_prior": 0.86,
            "reason": "Low-variance randomized ensemble suited for noisy measurements.",
        },
        "HistGradientBoosting Regressor": {
            "speed": 0.84,
            "interpretability": 0.50,
            "accuracy_prior": 0.90,
            "reason": "High predictive accuracy on continuous tabular relationships.",
        },
        "SVR (RBF)": {
            "speed": 0.60,
            "interpretability": 0.35,
            "accuracy_prior": 0.81,
            "reason": "Robust epsilon-insensitive regression margin on scaled continuous inputs.",
        },
        "Neural MLP Regressor": {
            "speed": 0.50,
            "interpretability": 0.25,
            "accuracy_prior": 0.80,
            "reason": "Smooth multi-layer neural approximator for complex continuous curves.",
        },
    },
    "clustering": {
        "K-Means (k=2..5 Sweep)": {
            "speed": 0.92,
            "interpretability": 0.85,
            "accuracy_prior": 0.86,
            "reason": "Centroid-based partitioning swept across k to maximize Silhouette separation.",
        },
        "Agglomerative Clustering": {
            "speed": 0.75,
            "interpretability": 0.78,
            "accuracy_prior": 0.82,
            "reason": "Hierarchical bottom-up linkage capturing non-spherical operating regimes.",
        },
    },
}
MODEL_PROFILES["time-series/regression"] = MODEL_PROFILES["regression"]


def _meta_adjustment(model_name: str, meta: Dict[str, Any], imbalance: float) -> tuple[float, List[str]]:
    """Adjust expected accuracy prior based on dataset meta-features and justify why."""
    n_rows = int(meta.get("n_rows", 100))
    skew = float(meta.get("mean_abs_skew", 0.0))
    outliers = float(meta.get("mean_outlier_ratio", 0.0))
    cat_ratio = float(meta.get("categorical_ratio", 0.0))
    dim_ratio = float(meta.get("dimensionality_ratio", 0.05))

    adj = 0.0
    notes: List[str] = []

    if "Tree" in model_name or "Forest" in model_name or "Boosting" in model_name:
        if skew > 0.8 or outliers > 0.03:
            adj += 0.05
            notes.append(f"robust to skewness ({skew:.2f}) & outliers")
        if cat_ratio > 0.2:
            adj += 0.03
            notes.append("handles mixed numeric/categorical splits")
        if "Boosting" in model_name and n_rows >= 150:
            adj += 0.04
            notes.append(f"sufficient samples ({n_rows}) for gradient boosting")
    elif "Logistic" in model_name or "Ridge" in model_name:
        if dim_ratio > 0.15 or n_rows < 120:
            adj += 0.06
            notes.append("low overfitting risk on smaller sample-to-feature ratio")
        if skew > 1.2:
            adj -= 0.04
            notes.append("linear boundary penalized by feature skew")
    elif "SVM" in model_name or "SVR" in model_name:
        if n_rows <= 800:
            adj += 0.04
            notes.append("optimal regime for kernel margins (<=800 rows)")
        else:
            adj -= 0.06
    elif "MLP" in model_name and n_rows < 150:
        adj -= 0.07
        notes.append("small sample size limits neural convergence")

    if imbalance >= 2.5 and ("Forest" in model_name or "Boosting" in model_name):
        adj += 0.03
        notes.append(f"tree ensembles handle {imbalance}x class imbalance well")

    return adj, notes


def recommend_models(
    task_type: str,
    meta_features: Dict[str, Any] | None = None,
    weights: Dict[str, float] | None = None,
    imbalance_ratio: float = 1.0,
) -> List[Dict[str, Any]]:
    """Rank candidate models using dataset meta-features and multi-objective weights."""
    catalog = MODEL_PROFILES.get(task_type)
    if not catalog:
        return [{"model": "Manual Review Required", "meta_score": 0.0, "reason": "Unsupported task structure."}]

    w = weights or {"accuracy": 0.55, "speed": 0.25, "interpretability": 0.20}
    w_sum = max(1e-6, float(w.get("accuracy", 0.55)) + float(w.get("speed", 0.25)) + float(w.get("interpretability", 0.20)))
    wa = float(w.get("accuracy", 0.55)) / w_sum
    ws = float(w.get("speed", 0.25)) / w_sum
    wi = float(w.get("interpretability", 0.20)) / w_sum

    meta = meta_features or {}
    ranked: List[Dict[str, Any]] = []
    for name, info in catalog.items():
        adj, notes = _meta_adjustment(name, meta, imbalance_ratio)
        acc_prior = max(0.1, min(0.99, info["accuracy_prior"] + adj))
        utility = wa * acc_prior + ws * info["speed"] + wi * info["interpretability"]
        reason = info["reason"]
        if notes:
            reason += " Meta-signal: " + ", ".join(notes) + "."
        ranked.append(
            {
                "model": name,
                "meta_score": round(utility * 100.0, 1),
                "accuracy_prior": round(acc_prior * 100.0, 1),
                "speed_score": round(info["speed"] * 100.0, 1),
                "interpretability_score": round(info["interpretability"] * 100.0, 1),
                "reason": reason,
            }
        )

    ranked.sort(key=lambda item: item["meta_score"], reverse=True)
    return ranked
