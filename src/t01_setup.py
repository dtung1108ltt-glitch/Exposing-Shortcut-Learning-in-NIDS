"""T01 (SHOR-2): Verify locked ML/XAI environment, seed reproducibility, and config logging."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.utils import (
    FIXED_SEEDS,
    PROJECT_ROOT,
    ensure_project_dirs,
    save_run_config,
    set_seed,
    sha256_file,
)


def _array_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:16]


def run_sample_pipeline(
    seed: int = 42,
    output_dir: Path = PROJECT_ROOT / "results" / "T01",
    run_name: str = "sample_run",
) -> dict[str, Any]:
    """Run a deterministic smoke experiment exercising XGBoost, LightGBM, CatBoost, and TreeSHAP."""
    ensure_project_dirs()
    seed_info = set_seed(seed)

    X, y = make_classification(
        n_samples=240,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=3,
        random_state=seed,
    )
    feature_names = [f"f{i}" for i in range(X.shape[1])]
    df_X = pd.DataFrame(X, columns=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        df_X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )

    models = [
        (
            "xgboost",
            xgb.XGBClassifier(
                max_depth=4,
                learning_rate=0.1,
                n_estimators=15,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=1,
                tree_method="hist",
            ),
        ),
        (
            "lightgbm",
            lgb.LGBMClassifier(
                num_leaves=15,
                learning_rate=0.05,
                n_estimators=15,
                objective="multiclass",
                random_state=seed,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                verbose=-1,
            ),
        ),
        (
            "catboost",
            CatBoostClassifier(
                depth=4,
                iterations=20,
                loss_function="MultiClass",
                random_seed=seed,
                thread_count=1,
                allow_writing_files=False,
                verbose=False,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, model in models:
        model.fit(X_train, y_train)
        proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
        pred = np.argmax(proba, axis=1)
        acc = float(accuracy_score(y_test, pred))
        macro_f1 = float(f1_score(y_test, pred, average="macro"))

        mean_abs_shap = np.nan
        if name == "xgboost":
            explainer = shap.TreeExplainer(model)
            shap_vals = np.asarray(explainer.shap_values(X_test), dtype=np.float64)
            mean_abs_shap = float(np.mean(np.abs(shap_vals)))

        rows.append(
            {
                "model": name,
                "seed": seed,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "accuracy": round(acc, 8),
                "macro_f1": round(macro_f1, 8),
                "mean_abs_shap": "" if np.isnan(mean_abs_shap) else round(mean_abs_shap, 8),
                "proba_sha256_16": _array_sha256(np.round(proba, 8)),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{run_name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
    csv_sha = sha256_file(csv_path)

    config_path = save_run_config(
        output_dir=output_dir,
        ticket="SHOR-2/T01",
        seed=seed,
        params={
            "run_name": run_name,
            "fixed_seeds_convention": list(FIXED_SEEDS),
            "n_samples": 240,
            "n_features": 10,
            "n_classes": 3,
            "test_size": 0.25,
            "models": ["xgboost", "lightgbm", "catboost"],
            "shap_check": "xgboost_TreeExplainer",
        },
        extra={
            "seed_info": seed_info,
            "output_csv": str(csv_path.relative_to(PROJECT_ROOT))
            if csv_path.is_relative_to(PROJECT_ROOT)
            else str(csv_path),
            "output_csv_sha256": csv_sha,
        },
        filename=f"{run_name}_config.json" if run_name != "sample_run" else "run_config.json",
    )

    return {
        "seed": seed,
        "csv_path": str(csv_path),
        "csv_sha256": csv_sha,
        "config_path": str(config_path),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T01 environment & deterministic seed verification script."
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "T01",
        help="Output directory for CSV and run_config.json.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="sample_run",
        help="Base filename for output CSV.",
    )
    args = parser.parse_args()

    result = run_sample_pipeline(
        seed=args.seed,
        output_dir=args.output_dir,
        run_name=args.run_name,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
