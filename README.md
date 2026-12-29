# MetaForge AutoML Studio (ModelMind-DS)

An adaptive meta-learning & multi-objective AutoML workbench built on **FastAPI**, **Scikit-learn**, and **Pandas** (`http://127.0.0.1:8005/`).

## Features

- **Enriched Dataset Passport**: Computes quality scores, skewness, outlier rates, duplicate counts, and automatically detects & excludes identifier columns (e.g. `motor_id`) and constant features.
- **Meta-Learning & Multi-Objective Model Recommender**: Scores candidate model families using dataset meta-features paired with live **Accuracy vs. Speed vs. Interpretability** Pareto weights.
- **Cross-Validated 6-Model Benchmarking**: Streams `StratifiedKFold`/`KFold` CV (or leakage-safe `TimeSeriesSplit` for datetime regressions) across Logistic/Ridge, Random Forest, Extra Trees, HistGradientBoosting, SVM/SVR, and MLP—plus K-Means/Agglomerative Silhouette sweeps for unsupervised datasets.
- **Explainability, Diagnostics & Exports**: Computes **Permutation Feature Importance**, Confusion Matrices, 2D PCA Cluster projections, live **What-If Inference**, and downloadable `.pkl` pipelines + `.md` engineering reports.

## Quick Start (Windows)

```bat
setup.bat
run.bat
```

## Demo CLI

Run the bundled dataset demo or provide a CSV and target column:

```powershell
.\.venv\Scripts\python.exe demo_cli.py
.\.venv\Scripts\python.exe demo_cli.py --data path\to\data.csv --target target_column
```

Use `--target None` to run the demo in clustering mode.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
