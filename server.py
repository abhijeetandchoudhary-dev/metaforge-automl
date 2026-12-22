"""FastAPI backend for MetaForge AutoML Studio (ModelMind-DS)."""

from __future__ import annotations

import io
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.explanation import generate_explanation
from core.model_recommender import recommend_models
from core.model_runner import benchmark_models_stream
from core.profiler import data_quality_score, profile_dataset
from core.task_router import analyze_target_diagnostics, detect_task_type

PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
SAMPLE_CSV = PROJECT_DIR / "sample_data" / "motor_health_sample.csv"


class SampleRequest(BaseModel):
    sample_id: str = "motor_health"


class RecommendRequest(BaseModel):
    target_column: Optional[str] = None
    weight_accuracy: float = Field(default=0.55, ge=0.0, le=1.0)
    weight_speed: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_interpretability: float = Field(default=0.20, ge=0.0, le=1.0)


class BenchmarkRequest(BaseModel):
    target_column: Optional[str] = None
    weight_accuracy: float = Field(default=0.55, ge=0.0, le=1.0)
    weight_speed: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_interpretability: float = Field(default=0.20, ge=0.0, le=1.0)
    cv_folds: int = Field(default=3, ge=2, le=5)


class PredictRequest(BaseModel):
    features: Dict[str, Any]


def _make_sample_df(sample_id: str) -> tuple[pd.DataFrame, Optional[str], str]:
    if sample_id == "energy_timeseries":
        rng = np.random.default_rng(7)
        dates = pd.date_range("2026-01-01", periods=240, freq="h")
        temp = 20.0 + 7.0 * np.sin(np.arange(240) * 2 * np.pi / 24.0) + rng.normal(0, 1.2, 240)
        shift = (dates.hour >= 8) & (dates.hour <= 18)
        load_kw = 120.0 + 45.0 * shift.astype(float) + 2.4 * temp + rng.normal(0, 4.5, 240)
        df = pd.DataFrame(
            {
                "timestamp": dates.strftime("%Y-%m-%d %H:%M:%S"),
                "ambient_temp_c": np.round(temp, 2),
                "occupancy_index": np.round(0.3 + 0.6 * shift.astype(float) + rng.uniform(-0.1, 0.1, 240), 2),
                "voltage_v": np.round(230.0 + rng.normal(0, 1.8, 240), 2),
                "power_load_kw": np.round(load_kw, 2),
            }
        )
        return df, "power_load_kw", "Industrial Energy Time-Series (240h)"

    if sample_id == "sensor_clusters":
        rng = np.random.default_rng(19)
        centers = [(45, 0.7, 14), (68, 1.4, 21), (88, 2.3, 29)]
        rows = []
        for idx, (t, v, c) in enumerate(centers):
            for _ in range(60):
                rows.append(
                    {
                        "rpm": round(float(1200 + idx * 350 + rng.normal(0, 45)), 1),
                        "temperature_c": round(float(t + rng.normal(0, 2.8)), 2),
                        "vibration_mm_s": round(float(v + rng.normal(0, 0.14)), 3),
                        "current_a": round(float(c + rng.normal(0, 1.2)), 2),
                    }
                )
        return pd.DataFrame(rows), None, "Multi-Regime Sensor Clustering (180 rows)"

    if not SAMPLE_CSV.is_file():
        raise HTTPException(status_code=404, detail="Sample motor_health_sample.csv not found")
    return pd.read_csv(SAMPLE_CSV), "failure_status", "Motor Health Telemetry (180 rows)"


def create_app() -> FastAPI:
    app = FastAPI(title="MetaForge AutoML Studio", version="2.0.0")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    state: Dict[str, Any] = {
        "df": None,
        "dataset_name": None,
        "profile": None,
        "quality": 0.0,
        "last_report_md": "",
    }

    def _set_df(df: pd.DataFrame, name: str, suggested_target: Optional[str]) -> Dict[str, Any]:
        profile = profile_dataset(df)
        quality = data_quality_score(profile)
        state["df"] = df
        state["dataset_name"] = name
        state["profile"] = profile
        state["quality"] = quality
        preview = df.head(12).fillna("NULL").to_dict(orient="records")
        return {
            "dataset_name": name,
            "profile": profile,
            "quality_score": quality,
            "suggested_target": suggested_target,
            "preview": preview,
        }

    @app.get("/")
    def index() -> FileResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found")
        return FileResponse(str(idx))

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "online",
            "app": "MetaForge AutoML Studio",
            "samples": [
                {"id": "motor_health", "label": "Motor Health Failure (Classification)"},
                {"id": "energy_timeseries", "label": "Factory Power Load (Time-Series Regression)"},
                {"id": "sensor_clusters", "label": "Operating Regimes (Clustering)"},
            ],
            "active_dataset": state["dataset_name"],
        }

    @app.post("/api/dataset/load_sample")
    def load_sample(req: SampleRequest) -> Dict[str, Any]:
        df, target, label = _make_sample_df(req.sample_id)
        return _set_df(df, label, target)

    @app.post("/api/dataset/upload")
    async def upload_csv(file: UploadFile = File(...)) -> Dict[str, Any]:
        name = Path(file.filename or "dataset.csv").name
        if not name.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV datasets are supported.")
        raw = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc
        if df.shape[0] < 10 or df.shape[1] < 2:
            raise HTTPException(status_code=400, detail="Dataset needs at least 10 rows and 2 columns.")
        return _set_df(df, name, df.columns[-1])

    @app.post("/api/recommend")
    def get_recommendations(req: RecommendRequest) -> Dict[str, Any]:
        df = state.get("df")
        profile = state.get("profile")
        if df is None or profile is None:
            raise HTTPException(status_code=400, detail="Load or upload a dataset first.")

        target = None if req.target_column in {None, "", "None"} else req.target_column
        task_type = detect_task_type(df, target)
        diagnostics = analyze_target_diagnostics(df, target, task_type)
        weights = {
            "accuracy": req.weight_accuracy,
            "speed": req.weight_speed,
            "interpretability": req.weight_interpretability,
        }
        recs = recommend_models(
            task_type=task_type,
            meta_features=profile["meta_features"],
            weights=weights,
            imbalance_ratio=diagnostics.get("imbalance_ratio", 1.0),
        )
        return {
            "task_type": task_type,
            "diagnostics": diagnostics,
            "recommendations": recs,
        }

    @app.post("/api/benchmark/stream")
    def benchmark_stream(req: BenchmarkRequest) -> StreamingResponse:
        df = state.get("df")
        profile = state.get("profile")
        if df is None or profile is None:
            raise HTTPException(status_code=400, detail="Load or upload a dataset first.")

        target = None if req.target_column in {None, "", "None"} else req.target_column
        task_type = detect_task_type(df, target)
        diagnostics = analyze_target_diagnostics(df, target, task_type)
        weights = {
            "accuracy": req.weight_accuracy,
            "speed": req.weight_speed,
            "interpretability": req.weight_interpretability,
        }
        recs = recommend_models(
            task_type=task_type,
            meta_features=profile["meta_features"],
            weights=weights,
            imbalance_ratio=diagnostics.get("imbalance_ratio", 1.0),
        )

        def events() -> Iterator[str]:
            try:
                for ev in benchmark_models_stream(
                    df,
                    task_type,
                    target,
                    weights=weights,
                    cv_folds=req.cv_folds,
                    export_dir=ARTIFACTS_DIR,
                ):
                    if ev.get("type") == "completed":
                        res = ev["result"]
                        explanation = generate_explanation(task_type, recs, res, diagnostics=diagnostics)
                        res["explanation_md"] = explanation
                        res["task_type"] = task_type
                        res["diagnostics"] = diagnostics
                        state["last_report_md"] = (
                            f"# MetaForge AutoML Report — {state['dataset_name']}\n\n"
                            f"- Rows: `{profile['rows']}`, Columns: `{profile['columns']}`, Quality Score: `{state['quality']}/100`\n\n"
                            + explanation
                        )
                    yield f"data: {json.dumps(ev)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/predict")
    def predict_what_if(req: PredictRequest) -> Dict[str, Any]:
        ckpt = ARTIFACTS_DIR / "best_pipeline.pkl"
        if not ckpt.is_file():
            raise HTTPException(status_code=400, detail="Run the AutoML benchmark first to train a model.")
        with ckpt.open("rb") as handle:
            bundle = pickle.load(handle)

        pipe = bundle["pipeline"]
        cols = bundle["features"]
        row = {col: req.features.get(col) for col in cols}
        X_in = pd.DataFrame([row])
        pred = pipe.predict(X_in)[0]

        task_type = bundle["task_type"]
        classes = bundle.get("class_names") or []
        label = classes[int(pred)] if (task_type == "classification" and classes and int(pred) < len(classes)) else str(pred)

        probs = None
        if task_type == "classification" and hasattr(pipe, "predict_proba") and classes:
            try:
                raw_p = pipe.predict_proba(X_in)[0]
                probs = {c: round(float(p), 4) for c, p in zip(classes, raw_p)}
            except Exception:
                probs = None

        return {"prediction": label if task_type == "classification" else round(float(pred), 4), "probabilities": probs}

    @app.get("/api/export/model")
    def download_model() -> FileResponse:
        ckpt = ARTIFACTS_DIR / "best_pipeline.pkl"
        if not ckpt.is_file():
            raise HTTPException(status_code=404, detail="No trained pipeline available yet.")
        return FileResponse(str(ckpt), filename="metaforge_best_pipeline.pkl")

    @app.get("/api/export/report")
    def download_report() -> PlainTextResponse:
        if not state["last_report_md"]:
            raise HTTPException(status_code=404, detail="Run a benchmark first to generate a report.")
        return PlainTextResponse(
            content=state["last_report_md"],
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="metaforge_automl_report.md"'},
        )

    return app


app = create_app()
