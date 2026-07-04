"""Train the fraud-detection model and log verified metrics.

Runs identically locally and as an Azure ML command job (see
infra/train_job.yml). Metrics (recall / precision / f1 / roc_auc + k-fold
stratified CV recall) are logged to MLflow when available and always printed,
so the numbers are measured, never assumed.

The pipeline itself lives in features.build_pipeline() — the same code the
serving path imports — so training and serving cannot diverge.
"""

import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from features import FEATURES, TARGET, build_pipeline


def resolve_csv(path: str) -> str:
    if os.path.isdir(path):
        hits = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
        if not hits:
            raise FileNotFoundError(f"No CSV found under {path}")
        return sorted(hits)[0]
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV file or a folder containing one")
    ap.add_argument("--model_output", default="models", help="Directory to write model.pkl")
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    try:
        import mlflow  # noqa: F401
        mlflow_on = True
    except Exception:
        mlflow_on = False

    csv = resolve_csv(args.data)
    print(f"[data] loading {csv}", flush=True)
    df = pd.read_csv(csv, usecols=FEATURES + [TARGET])
    print(f"[data] rows={len(df):,} fraud={int(df[TARGET].sum()):,} "
          f"rate={df[TARGET].mean():.5f}", flush=True)

    X, y = df[FEATURES], df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    pipe = build_pipeline()

    print(f"[cv] {args.cv_folds}-fold stratified CV (recall) ...", flush=True)
    skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
    cv_recall = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="recall", n_jobs=-1)
    print(f"[cv] recall per fold = {np.round(cv_recall, 4).tolist()}", flush=True)
    print(f"[cv] recall mean={cv_recall.mean():.4f} std={cv_recall.std():.4f}", flush=True)

    print("[fit] final fit on train split ...", flush=True)
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)[:, 1]

    metrics = {
        "test_recall": float(recall_score(y_te, pred)),
        "test_precision": float(precision_score(y_te, pred)),
        "test_f1": float(f1_score(y_te, pred)),
        "test_roc_auc": float(roc_auc_score(y_te, proba)),
        "cv_recall_mean": float(cv_recall.mean()),
        "cv_recall_std": float(cv_recall.std()),
        "cv_folds": int(args.cv_folds),
        "n_rows": int(len(df)),
        "fraud_rate": float(df[TARGET].mean()),
    }
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})

    print("[metrics] " + json.dumps(metrics, indent=2), flush=True)

    if mlflow_on:
        import mlflow
        for k, v in metrics.items():
            try:
                mlflow.log_metric(k, v)
            except Exception:
                pass

    os.makedirs(args.model_output, exist_ok=True)
    out = os.path.join(args.model_output, "model.pkl")
    joblib.dump(pipe, out)
    with open(os.path.join(args.model_output, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] wrote {out}", flush=True)

    if mlflow_on:
        import mlflow.sklearn
        try:
            mlflow.sklearn.log_model(pipe, artifact_path="model")
        except Exception as e:
            print(f"[mlflow] log_model skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
