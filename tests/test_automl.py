"""Unit and API integration tests for MetaForge AutoML Studio."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import demo_cli
from core.model_recommender import recommend_models
from core.profiler import profile_dataset
from server import create_app


def test_demo_cli_accepts_custom_dataset_and_target(monkeypatch, tmp_path, capsys) -> None:
    dataset = tmp_path / "custom.csv"
    dataset.write_text("value,outcome\n1,yes\n2,no\n", encoding="utf-8")
    detected = {}

    monkeypatch.setattr(
        demo_cli,
        "profile_dataset",
        lambda df: {
            "rows": len(df),
            "column_stats": [
                {"name": "outcome", "dtype": "object", "role": "categorical"}
            ],
        },
    )
    monkeypatch.setattr(
        demo_cli,
        "detect_task_type",
        lambda df, target: (detected.update(target=target) or "classification"),
    )
    monkeypatch.setattr(demo_cli, "recommend_models", lambda task: [])
    monkeypatch.setattr(
        demo_cli,
        "run_baseline",
        lambda df, task, target: {
            "target": target,
            "leaderboard": [
                {
                    "model": "An intentionally descriptive example model name",
                    "score": 0.9,
                }
            ],
        },
    )
    monkeypatch.setattr(demo_cli, "generate_explanation", lambda task, recs, result: "demo")

    demo_cli.main(["--data", str(dataset), "--target", "outcome"])

    assert detected["target"] == "outcome"
    output = capsys.readouterr().out
    assert "'rows': 2" in output
    assert " 'column_stats': [" in output
    assert " 'leaderboard': [" in output


def test_demo_cli_reports_missing_target(monkeypatch, tmp_path, capsys) -> None:
    dataset = tmp_path / "custom.csv"
    dataset.write_text("value,outcome\n1,yes\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        demo_cli.main(["--data", str(dataset), "--target", "missing"])

    assert exc_info.value.code == 2
    assert "target column 'missing' not found" in capsys.readouterr().err


def test_demo_cli_reports_dataset_without_data_rows(tmp_path, capsys) -> None:
    dataset = tmp_path / "empty.csv"
    dataset.write_text("value,outcome\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        demo_cli.main(["--data", str(dataset)])

    assert exc_info.value.code == 2
    assert "dataset contains no data rows" in capsys.readouterr().err


def test_demo_cli_normalizes_none_target_for_clustering(monkeypatch, tmp_path) -> None:
    dataset = tmp_path / "custom.csv"
    dataset.write_text("value\n1\n2\n", encoding="utf-8")
    received = {}

    def detect_task(df, target):
        received["detected"] = target
        return "clustering"

    def run_baseline(df, task, target):
        received["baseline"] = target
        return {}

    monkeypatch.setattr(demo_cli, "detect_task_type", detect_task)
    monkeypatch.setattr(demo_cli, "recommend_models", lambda task: [])
    monkeypatch.setattr(demo_cli, "run_baseline", run_baseline)
    monkeypatch.setattr(demo_cli, "generate_explanation", lambda task, recs, result: "")

    demo_cli.main(["--data", str(dataset), "--target", "None"])

    assert received == {"detected": None, "baseline": None}


def test_profiler_detects_motor_id_and_meta_features() -> None:
    import pandas as pd

    df = pd.read_csv("sample_data/motor_health_sample.csv")
    prof = profile_dataset(df)
    assert "motor_id" in prof["id_columns"]
    assert prof["rows"] == 180
    assert "mean_abs_skew" in prof["meta_features"]


def test_multi_objective_recommender_shifts_with_weights() -> None:
    meta = {"n_rows": 300, "n_cols": 8, "mean_abs_skew": 1.4, "mean_outlier_ratio": 0.05, "categorical_ratio": 0.1, "dimensionality_ratio": 0.03}
    acc_first = recommend_models("classification", meta_features=meta, weights={"accuracy": 0.9, "speed": 0.05, "interpretability": 0.05})
    interp_first = recommend_models("classification", meta_features=meta, weights={"accuracy": 0.1, "speed": 0.45, "interpretability": 0.45})
    assert acc_first[0]["model"] != interp_first[0]["model"]
    assert interp_first[0]["model"] == "Logistic Regression"


def test_full_automl_pipeline_classification_ts_clustering_and_exports() -> None:
    client = TestClient(create_app())

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "MetaForge AutoML" in r_idx.text

    # 1. Motor Health Classification + SSE Benchmark + Prediction + Downloads
    r_sample = client.post("/api/dataset/load_sample", json={"sample_id": "motor_health"})
    assert r_sample.status_code == 200
    assert "motor_id" in r_sample.json()["profile"]["id_columns"]

    r_rec = client.post("/api/recommend", json={"target_column": "failure_status", "weight_accuracy": 0.6, "weight_speed": 0.2, "weight_interpretability": 0.2})
    assert r_rec.status_code == 200
    assert r_rec.json()["task_type"] == "classification"

    r_bench = client.post("/api/benchmark/stream", json={"target_column": "failure_status", "cv_folds": 3})
    assert r_bench.status_code == 200
    evs = [json.loads(l[6:]) for l in r_bench.text.splitlines() if l.startswith("data: ")]
    done = [e for e in evs if e.get("type") == "completed"]
    assert len(done) == 1
    res = done[0]["result"]
    assert "motor_id" in res["dropped_columns"]
    assert len(res["leaderboard"]) == 6
    assert len(res["feature_importance"]) >= 1

    r_pred = client.post("/api/predict", json={"features": {"temperature_c": 79.0, "vibration_mm_s": 1.8, "voltage_v": 412.0, "current_a": 25.0, "load_percent": 95, "running_hours": 4500, "days_since_maintenance": 180}})
    assert r_pred.status_code == 200
    assert "prediction" in r_pred.json()

    assert client.get("/api/export/model").status_code == 200
    assert "MetaForge AutoML Report" in client.get("/api/export/report").text

    # 2. Time-Series Regression
    r_ts = client.post("/api/dataset/load_sample", json={"sample_id": "energy_timeseries"})
    assert r_ts.status_code == 200
    r_ts_bench = client.post("/api/benchmark/stream", json={"target_column": "power_load_kw", "cv_folds": 2})
    assert "TimeSeriesSplit" in r_ts_bench.text

    # 3. Unsupervised Clustering
    r_cl = client.post("/api/dataset/load_sample", json={"sample_id": "sensor_clusters"})
    assert r_cl.status_code == 200
    r_cl_bench = client.post("/api/benchmark/stream", json={"target_column": "None"})
    assert "Silhouette" in r_cl_bench.text
