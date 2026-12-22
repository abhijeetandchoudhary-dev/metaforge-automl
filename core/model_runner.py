"""Cross-validated AutoML benchmarking, feature importance, clustering & model export."""

from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from core.profiler import profile_dataset

MODEL_META = {
    "Logistic Regression": (0.95, 0.95),
    "Random Forest Classifier": (0.76, 0.65),
    "Extra Trees Classifier": (0.82, 0.62),
    "HistGradientBoosting Classifier": (0.84, 0.50),
    "Support Vector Machine (RBF)": (0.58, 0.35),
    "Neural MLP Classifier": (0.52, 0.25),
    "Ridge Regression": (0.96, 0.94),
    "Random Forest Regressor": (0.74, 0.65),
    "Extra Trees Regressor": (0.80, 0.62),
    "HistGradientBoosting Regressor": (0.84, 0.50),
    "SVR (RBF)": (0.60, 0.35),
    "Neural MLP Regressor": (0.50, 0.25),
}


def _extract_feature_frame(df: pd.DataFrame, target_column: Optional[str]) -> tuple[pd.DataFrame, Optional[pd.Series], List[str], List[str], List[str]]:
    """Build leakage-free feature matrix dropping IDs/constants and expanding datetime columns."""
    prof = profile_dataset(df)
    drop_cols = set(prof["id_columns"]) | set(prof["constant_columns"])
    if target_column and target_column in df.columns:
        X = df.drop(columns=[c for c in ([target_column] + list(drop_cols)) if c in df.columns]).copy()
        y = df[target_column].copy()
    else:
        X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
        y = None

    dt_cols = [c for c in prof["datetime_columns"] if c in X.columns]
    for c in dt_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(X[c], errors="coerce")
        X[f"{c}_hour"] = parsed.dt.hour.fillna(0).astype(float)
        X[f"{c}_dayofweek"] = parsed.dt.day_of_week.fillna(0).astype(float)
        X[f"{c}_month"] = parsed.dt.month.fillna(1).astype(float)
        X = X.drop(columns=[c])

    num_cols = list(X.select_dtypes(include=["number"]).columns)
    cat_cols = list(X.select_dtypes(include=["object", "category", "bool", "string"]).columns)
    return X, y, num_cols, cat_cols, sorted(drop_cols)


def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=12, sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _compute_multi_objective_score(
    perf: float,
    latency_ms: float,
    model_name: str,
    weights: Dict[str, float],
) -> float:
    speed_prior, interp = MODEL_META.get(model_name, (0.7, 0.5))
    speed_obs = max(0.1, min(1.0, 1.0 - (latency_ms / 1500.0)))
    speed = 0.5 * speed_prior + 0.5 * speed_obs

    wa = float(weights.get("accuracy", 0.55))
    ws = float(weights.get("speed", 0.25))
    wi = float(weights.get("interpretability", 0.20))
    total = max(1e-6, wa + ws + wi)
    return round(((wa * perf + ws * speed + wi * interp) / total) * 100.0, 2)


def benchmark_models_stream(
    df: pd.DataFrame,
    task_type: str,
    target_column: Optional[str],
    weights: Optional[Dict[str, float]] = None,
    cv_folds: int = 3,
    export_dir: Optional[Path] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream per-model CV benchmarks, compute permutation importance & Pareto selection."""
    w = weights or {"accuracy": 0.55, "speed": 0.25, "interpretability": 0.20}
    X, y, num_cols, cat_cols, dropped_cols = _extract_feature_frame(df, target_column)

    if X.shape[1] == 0:
        yield {"type": "error", "detail": "No usable feature columns remain after dropping IDs/constants."}
        return

    pre = _build_preprocessor(num_cols, cat_cols)

    if task_type == "clustering":
        X_proc = clone(pre).fit_transform(X)
        candidates = [
            ("K-Means (k=2)", KMeans(n_clusters=2, random_state=42, n_init=10)),
            ("K-Means (k=3)", KMeans(n_clusters=3, random_state=42, n_init=10)),
            ("K-Means (k=4)", KMeans(n_clusters=4, random_state=42, n_init=10)),
            ("Agglomerative (k=3)", AgglomerativeClustering(n_clusters=3)),
        ]
        yield {"type": "started", "total": len(candidates), "dropped_columns": dropped_cols}

        leaderboard: List[Dict[str, Any]] = []
        best_labels = None
        best_sil = -1.0
        best_pipe = None

        for idx, (name, est) in enumerate(candidates, start=1):
            t0 = time.perf_counter()
            labels = est.fit_predict(X_proc)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            sil = float(silhouette_score(X_proc, labels)) if len(set(labels)) > 1 else 0.0
            row = {
                "model": name,
                "silhouette": round(sil, 4),
                "clusters": int(len(set(labels))),
                "latency_ms": round(lat_ms, 2),
                "pareto_score": _compute_multi_objective_score(max(0.0, (sil + 1.0) / 2.0), lat_ms, name, w),
            }
            leaderboard.append(row)
            if sil >= best_sil:
                best_sil = sil
                best_labels = labels
                best_pipe = Pipeline([("prep", clone(pre).fit(X)), ("model", est)])
            yield {"type": "model_done", "index": idx, "total": len(candidates), "entry": row}

        pca_points = []
        if X_proc.shape[0] >= 3 and best_labels is not None:
            coords = PCA(n_components=2, random_state=42).fit_transform(X_proc)
            for i in range(min(300, len(coords))):
                pca_points.append({"x": round(float(coords[i, 0]), 3), "y": round(float(coords[i, 1]), 3), "cluster": int(best_labels[i])})

        leaderboard.sort(key=lambda r: r["pareto_score"], reverse=True)
        winner = leaderboard[0]
        if export_dir and best_pipe is not None:
            export_dir.mkdir(parents=True, exist_ok=True)
            with (export_dir / "best_pipeline.pkl").open("wb") as f:
                pickle.dump({"pipeline": best_pipe, "task_type": task_type, "features": list(X.columns)}, f)

        yield {
            "type": "completed",
            "result": {
                "best_model": winner["model"],
                "metric_name": "Silhouette Score",
                "metric_value": winner["silhouette"],
                "dropped_columns": dropped_cols,
                "leaderboard": leaderboard,
                "pca_points": pca_points,
                "feature_importance": [],
                "note": "Unsupervised K-Means & Agglomerative models benchmarked via Silhouette separation.",
            },
        }
        return

    if y is None:
        yield {"type": "error", "detail": "Select a target column for supervised AutoML."}
        return

    valid_mask = y.notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    is_clf = task_type == "classification"
    class_names: List[str] = []
    if is_clf:
        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(y.astype(str))
        class_names = [str(c) for c in encoder.classes_]
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("Random Forest Classifier", RandomForestClassifier(n_estimators=120, random_state=42)),
            ("Extra Trees Classifier", ExtraTreesClassifier(n_estimators=120, random_state=42)),
            ("HistGradientBoosting Classifier", HistGradientBoostingClassifier(random_state=42)),
            ("Support Vector Machine (RBF)", SVC(probability=True, random_state=42)),
            ("Neural MLP Classifier", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42)),
        ]
    else:
        y_enc = pd.to_numeric(y, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        models = [
            ("Ridge Regression", Ridge(random_state=42)),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=120, random_state=42)),
            ("Extra Trees Regressor", ExtraTreesRegressor(n_estimators=120, random_state=42)),
            ("HistGradientBoosting Regressor", HistGradientBoostingRegressor(random_state=42)),
            ("SVR (RBF)", SVR()),
            ("Neural MLP Regressor", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42)),
        ]

    yield {"type": "started", "total": len(models), "dropped_columns": dropped_cols}

    n_splits = max(2, min(cv_folds, len(X) // 5 or 2))
    if task_type == "time-series/regression":
        splitter = TimeSeriesSplit(n_splits=n_splits)
        split_note = f"Leakage-safe chronological TimeSeriesSplit ({n_splits} folds)"
        split_idx = int(len(X) * 0.75)
        X_tr, X_te = X.iloc[:split_idx], X.iloc[split_idx:]
        y_tr, y_te = y_enc[:split_idx], y_enc[split_idx:]
    else:
        if is_clf and pd.Series(y_enc).value_counts().min() >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        strat = y_enc if (is_clf and pd.Series(y_enc).value_counts().min() >= 2) else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.25, random_state=42, stratify=strat)
        split_note = f"{n_splits}-Fold Cross-Validation + 25% holdout evaluation"

    leaderboard: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}
    holdout_preds: Dict[str, np.ndarray] = {}

    for idx, (name, est) in enumerate(models, start=1):
        cv_scores: List[float] = []
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr_i, va_i in splitter.split(X, y_enc):
                pipe_cv = Pipeline([("prep", clone(pre)), ("model", clone(est))])
                pipe_cv.fit(X.iloc[tr_i], y_enc[tr_i])
                p_va = pipe_cv.predict(X.iloc[va_i])
                if is_clf:
                    cv_scores.append(float(f1_score(y_enc[va_i], p_va, average="weighted")))
                else:
                    cv_scores.append(float(r2_score(y_enc[va_i], p_va)))

            full_pipe = Pipeline([("prep", clone(pre)), ("model", clone(est))])
            full_pipe.fit(X_tr, y_tr)
            pred_te = full_pipe.predict(X_te)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        trained_pipelines[name] = full_pipe
        holdout_preds[name] = pred_te

        speed_s, interp_s = MODEL_META.get(name, (0.7, 0.5))
        if is_clf:
            f1 = float(f1_score(y_te, pred_te, average="weighted"))
            acc = float(accuracy_score(y_te, pred_te))
            auc = None
            if len(class_names) == 2 and hasattr(full_pipe, "predict_proba"):
                try:
                    probs = full_pipe.predict_proba(X_te)[:, 1]
                    auc = round(float(roc_auc_score(y_te, probs)), 4)
                except Exception:
                    auc = None
            cv_mean = float(np.mean(cv_scores))
            pareto = _compute_multi_objective_score(max(0.0, cv_mean), lat_ms, name, w)
            entry = {
                "model": name,
                "cv_score": round(cv_mean, 4),
                "cv_std": round(float(np.std(cv_scores)), 4),
                "f1_score": round(f1, 4),
                "accuracy": round(acc, 4),
                "roc_auc": auc,
                "latency_ms": round(lat_ms, 1),
                "interpretability": round(interp_s * 100, 0),
                "pareto_score": pareto,
            }
        else:
            mae = float(mean_absolute_error(y_te, pred_te))
            rmse = float(root_mean_squared_error(y_te, pred_te))
            r2 = float(r2_score(y_te, pred_te))
            cv_mean = float(np.mean(cv_scores))
            perf_norm = max(0.0, min(1.0, (max(0.0, r2) + max(0.0, cv_mean)) / 2.0))
            pareto = _compute_multi_objective_score(perf_norm, lat_ms, name, w)
            entry = {
                "model": name,
                "cv_r2": round(cv_mean, 4),
                "r2_score": round(r2, 4),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "latency_ms": round(lat_ms, 1),
                "interpretability": round(interp_s * 100, 0),
                "pareto_score": pareto,
            }

        leaderboard.append(entry)
        yield {"type": "model_done", "index": idx, "total": len(models), "entry": entry}

    leaderboard.sort(key=lambda r: r["pareto_score"], reverse=True)
    winner_name = leaderboard[0]["model"]
    winner_pipe = trained_pipelines[winner_name]

    # Permutation Feature Importance on holdout set
    feat_imp: List[Dict[str, Any]] = []
    try:
        scoring = "f1_weighted" if is_clf else "neg_mean_absolute_error"
        perm = permutation_importance(winner_pipe, X_te, y_te, n_repeats=5, random_state=42, scoring=scoring)
        for col_name, imp_val in sorted(zip(X.columns, perm.importances_mean), key=lambda t: abs(t[1]), reverse=True)[:10]:
            feat_imp.append({"feature": str(col_name), "importance": round(float(imp_val), 5)})
    except Exception:
        pass

    conf_mat = None
    scatter_pts = []
    if is_clf:
        conf_mat = {
            "labels": class_names,
            "matrix": confusion_matrix(y_te, holdout_preds[winner_name]).tolist(),
        }
    else:
        for act_v, pred_v in list(zip(y_te, holdout_preds[winner_name]))[:120]:
            scatter_pts.append({"actual": round(float(act_v), 3), "pred": round(float(pred_v), 3)})

    model_file = None
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)
        ckpt = export_dir / "best_pipeline.pkl"
        with ckpt.open("wb") as handle:
            pickle.dump(
                {
                    "pipeline": winner_pipe,
                    "task_type": task_type,
                    "target_column": target_column,
                    "features": list(X.columns),
                    "class_names": class_names,
                },
                handle,
            )
        model_file = ckpt.name

    winner_row = leaderboard[0]
    yield {
        "type": "completed",
        "result": {
            "best_model": winner_name,
            "metric_name": "CV Weighted F1" if is_clf else "Holdout MAE",
            "metric_value": winner_row["f1_score"] if is_clf else winner_row["mae"],
            "pareto_score": winner_row["pareto_score"],
            "dropped_columns": dropped_cols,
            "split_strategy": split_note,
            "leaderboard": leaderboard,
            "feature_importance": feat_imp,
            "confusion_matrix": conf_mat,
            "regression_points": scatter_pts,
            "model_file": model_file,
            "input_schema": [
                {"name": col, "kind": "numeric" if col in num_cols else "categorical", "default": float(X[col].median()) if col in num_cols else str(X[col].mode().iloc[0])}
                for col in X.columns
            ],
            "note": f"Ranked via Pareto Multi-Objective Utility ({split_note}).",
        },
    }


def run_baseline(
    df: pd.DataFrame,
    task_type: str,
    target_column: Optional[str],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Synchronous wrapper returning final benchmark summary (backward-compatible with CLI)."""
    final: Dict[str, Any] = {}
    for ev in benchmark_models_stream(df, task_type, target_column, weights=weights):
        if ev["type"] == "completed":
            final = ev["result"]
        elif ev["type"] == "error":
            return {"best_model": "No safe baseline", "metric_name": "N/A", "metric_value": "N/A", "note": ev["detail"]}
    return final
