#!/usr/bin/env python3
"""Compare two cross-validation schemes for predicting downstream `score` from
tabular quality metrics (same columns as pooled-correlation analysis).

  1) LOO row: for each row, train Ridge on all other rows, predict that row.
  2) LOO benchmark: for each benchmark, train on rows from all *other* benchmarks,
     predict every row of the held-out benchmark (no leakage from same benchmark).

Scaling and median imputation use training folds only.

Outputs:
  artifacts/analysis/quality_prediction/loo_score_cv_results.json

Usage:
  cd no-recipe && python scripts/loo_score_metrics.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = NO_RECIPE_DIR / "artifacts" / "analysis" / "quality_prediction" / "unified_data.csv"
OUTPUT_PATH = NO_RECIPE_DIR / "artifacts" / "analysis" / "quality_prediction" / "loo_score_cv_results.json"

# Set to None to use every benchmark present in the CSV.
BENCHMARK_FILTER = [
    "banking77", "bfcl", "clinc150", "conll2003", "gsm8k_cot_llama",
    "hellaswag", "mnli", "squad_v2", "xsum",
]

EXCLUDE_COLS = {
    "category",
    "method",
    "benchmark",
    "task_type",
    "score",
    "real_score",
    "gap_to_real",
    "n_examples",
    "n_errors",
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def impute_train_median(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train[cols].copy()
    te = test[cols].copy()
    for c in cols:
        med = tr[c].median()
        if pd.isna(med):
            med = 0.0
        tr[c] = tr[c].fillna(med)
        te[c] = te[c].fillna(med)
    return tr, te


def evaluate_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    rho, _ = spearmanr(y_true, y_pred)
    rho = float(rho) if rho == rho else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": rho, "n": len(y_true)}


def loo_row(df: pd.DataFrame, cols: list[str], alpha: float) -> dict:
    df = df.dropna(subset=["score"]).reset_index(drop=True)
    n = len(df)
    y_true, y_pred = [], []

    for i in range(n):
        train = df.drop(index=i)
        test = df.iloc[[i]]
        X_tr, X_te = impute_train_median(train, test, cols)
        y_tr = train["score"].values
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)
        reg = Ridge(alpha=alpha).fit(Z_tr, y_tr)
        pred = float(reg.predict(Z_te)[0])
        y_true.append(float(test["score"].iloc[0]))
        y_pred.append(pred)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    overall = evaluate_preds(y_true, y_pred)
    return {"scheme": "loo_row", "alpha": alpha, "overall": overall, "per_fold": None}


def loo_benchmark(df: pd.DataFrame, cols: list[str], alpha: float) -> dict:
    df = df.dropna(subset=["score"]).reset_index(drop=True)
    benchmarks = sorted(df["benchmark"].unique())
    y_true_all, y_pred_all = [], []
    per_bench = []

    for b in benchmarks:
        train = df[df["benchmark"] != b]
        test = df[df["benchmark"] == b]
        if len(train) < 2 or len(test) < 1:
            continue
        X_tr, X_te = impute_train_median(train, test, cols)
        y_tr = train["score"].values
        y_te = test["score"].values
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)
        reg = Ridge(alpha=alpha).fit(Z_tr, y_tr)
        preds = reg.predict(Z_te)
        y_true_all.extend(y_te.tolist())
        y_pred_all.extend(preds.tolist())
        ev = evaluate_preds(y_te, preds)
        per_bench.append({"benchmark": b, "n_test": len(test), **ev})

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    overall = evaluate_preds(y_true_all, y_pred_all)
    return {
        "scheme": "loo_benchmark",
        "alpha": alpha,
        "overall": overall,
        "per_benchmark": per_bench,
    }


def main():
    df = pd.read_csv(CSV_PATH)
    if BENCHMARK_FILTER is not None:
        df = df[df["benchmark"].isin(BENCHMARK_FILTER)].copy()
    cols = feature_columns(df)

    # Default Ridge strength (same order of magnitude as component_sweep)
    alpha = 10.0

    r_row = loo_row(df, cols, alpha)
    r_bench = loo_benchmark(df, cols, alpha)

    out = {
        "target": "score",
        "benchmarks_used": sorted(df["benchmark"].unique().tolist()),
        "features": cols,
        "n_features": len(cols),
        "ridge_alpha": alpha,
        "loo_row": r_row,
        "loo_benchmark": r_bench,
        "note": (
            "loo_row: each fold trains on n-1 rows, tests on 1 row. "
            "loo_benchmark: each fold trains on rows from other benchmarks only, "
            "tests on all rows of the held-out benchmark."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Features ({len(cols)}): {', '.join(cols[:8])}...")
    print(f"Ridge alpha = {alpha}\n")

    o = r_row["overall"]
    print("LOO row (pooled over all held-out predictions)")
    print(f"  n predictions: {o['n']}")
    print(f"  MAE:  {o['mae']:.4f}")
    print(f"  RMSE: {o['rmse']:.4f}")
    print(f"  R²:   {o['r2']:.4f}")
    print(f"  Spearman(pred, true): {o['spearman']:.4f}")

    o = r_bench["overall"]
    print("\nLOO benchmark (pooled over all test rows)")
    print(f"  n predictions: {o['n']}")
    print(f"  MAE:  {o['mae']:.4f}")
    print(f"  RMSE: {o['rmse']:.4f}")
    print(f"  R²:   {o['r2']:.4f}")
    print(f"  Spearman(pred, true): {o['spearman']:.4f}")

    print("\nPer-benchmark (LOO benchmark)")
    for p in r_bench["per_benchmark"]:
        print(
            f"  {p['benchmark']:<20}  n={p['n_test']:2d}  "
            f"MAE={p['mae']:.4f}  R²={p['r2']:.4f}  ρ={p['spearman']:.4f}"
        )

    print(f"\nWrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
