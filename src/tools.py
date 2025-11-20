"""
Tools for the Kaggle competition agent.
These tools handle data loading, model training, and prediction operations.
"""
from __future__ import annotations

import os
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


def set_global_seed(seed: int) -> None:
    """Set global random seed for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_competition_data(input_dir: str) -> Dict[str, str]:
    """
    Load competition data files (train.csv, test.csv, sample_submission.csv).
    
    Args:
        input_dir: Directory containing the CSV files
        
    Returns:
        Dictionary with status and data info
    """
    input_path = Path(input_dir).expanduser().resolve()
    train_path = input_path / "train.csv"
    test_path = input_path / "test.csv"
    sample_path = input_path / "sample_submission.csv"
    
    missing = []
    for name, path in [("train.csv", train_path), ("test.csv", test_path), ("sample_submission.csv", sample_path)]:
        if not path.exists():
            missing.append(name)
    
    if missing:
        return {
            "status": "error",
            "message": f"Missing required files: {', '.join(missing)}"
        }
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)
    
    return {
        "status": "success",
        "message": f"Loaded data: train={train_df.shape}, test={test_df.shape}, sample={sample_df.shape}",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_columns": list(train_df.columns),
        "test_columns": list(test_df.columns),
        "sample_columns": list(sample_df.columns)
    }


def determine_columns(
    train_df: pd.DataFrame, test_df: pd.DataFrame, sample_df: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Determine ID and target columns from dataframes."""
    sample_columns = list(sample_df.columns)
    id_columns: List[str] = [col for col in sample_columns if col in test_df.columns]
    target_columns = [col for col in sample_columns if col not in id_columns]
    
    if not target_columns:
        raise ValueError(
            "Unable to infer target columns from sample_submission.csv. "
            "Ensure it has at least one column that is absent from test.csv."
        )
    
    missing_targets = [t for t in target_columns if t not in train_df.columns]
    if missing_targets:
        raise ValueError(
            f"The following target columns are missing in train.csv: {missing_targets}"
        )
    
    return id_columns, target_columns


def infer_task_type(series: pd.Series) -> str:
    """Infer if task is classification or regression."""
    if not pd.api.types.is_numeric_dtype(series):
        return "classification"
    unique_values = series.dropna().unique()
    if series.dtype.kind in {"b", "i", "u"} and len(unique_values) <= 20:
        return "classification"
    return "regression"


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline."""
    numeric_selector = make_column_selector(dtype_include=np.number)
    categorical_selector = make_column_selector(dtype_exclude=np.number)
    
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_selector),
            ("cat", categorical_pipeline, categorical_selector),
        ],
        remainder="drop",
    )
    return preprocessor


def build_estimator(task_type: str, seed: int):
    """Build model estimator based on task type."""
    if task_type == "classification":
        return HistGradientBoostingClassifier(random_state=seed)
    return HistGradientBoostingRegressor(random_state=seed)


def build_pipeline(task_type: str, seed: int) -> Pipeline:
    """Build complete ML pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", build_estimator(task_type, seed)),
        ]
    )


def choose_scoring(task_type: str) -> str:
    """Choose appropriate scoring metric."""
    if task_type == "classification":
        return "roc_auc_ovr"
    # TODO: Confirm the official competition metric
    return "neg_root_mean_squared_error"


def build_cv(y: pd.Series, task_type: str, seed: int):
    """Build cross-validation strategy."""
    n_samples = len(y)
    n_splits = max(2, min(5, n_samples))
    if task_type == "classification":
        counts = y.value_counts(dropna=True)
        min_class = counts.min() if not counts.empty else 0
        strat_splits = min(n_splits, int(min_class)) if min_class else 0
        if strat_splits >= 2:
            return StratifiedKFold(
                n_splits=strat_splits, shuffle=True, random_state=seed
            )
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def train_model(input_dir: str, model_path: str, seed: int = 42) -> Dict[str, str]:
    """
    Train ML model on competition data.
    
    Args:
        input_dir: Directory containing train.csv, test.csv, sample_submission.csv
        model_path: Path to save the trained model
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with training status and results
    """
    try:
        set_global_seed(seed)
        warnings.warn("Follow Kaggle rules. No test label usage.")
        
        input_path = Path(input_dir).expanduser().resolve()
        train_path = input_path / "train.csv"
        test_path = input_path / "test.csv"
        sample_path = input_path / "sample_submission.csv"
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        sample_df = pd.read_csv(sample_path)
        
        id_columns, target_columns = determine_columns(train_df, test_df, sample_df)
        
        features = [
            col for col in train_df.columns 
            if col not in set(target_columns + id_columns)
        ]
        
        if not features:
            return {"status": "error", "message": "No feature columns detected."}
        
        from src.models import AgentArtifact, TargetModel
        from datetime import datetime
        
        artifact = AgentArtifact(
            version="1.0.0",
            created_at=datetime.now().isoformat(),
            seed=seed,
            id_columns=id_columns,
            target_columns=target_columns,
            feature_columns=features,
            submission_columns=list(sample_df.columns),
            target_models={},
        )
        
        results = []
        for target in target_columns:
            task_type = infer_task_type(train_df[target])
            pipeline = build_pipeline(task_type, seed)
            scoring = choose_scoring(task_type)
            cv = build_cv(train_df[target], task_type, seed)
            
            try:
                scores = cross_val_score(
                    pipeline,
                    train_df[features],
                    train_df[target],
                    scoring=scoring,
                    cv=cv,
                    n_jobs=None,
                )
                cv_mean = scores.mean()
                cv_std = scores.std()
            except Exception as exc:
                warnings.warn(f"Cross-validation failed for {target}: {exc}")
                cv_mean = 0.0
                cv_std = 0.0
            
            pipeline.fit(train_df[features], train_df[target])
            artifact.target_models[target] = TargetModel(
                name=target,
                task_type=task_type,
                metric_name=scoring,
                cv_scores=[],
                pipeline=pipeline,
            )
            
            results.append(f"{target}: {task_type}, CV={cv_mean:.4f}±{cv_std:.4f}")
        
        model_path_obj = Path(model_path)
        model_path_obj.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, model_path_obj)
        
        return {
            "status": "success",
            "message": f"Model trained and saved to {model_path}",
            "results": "\n".join(results),
            "targets": target_columns
        }
    except Exception as e:
        return {"status": "error", "message": f"Training failed: {str(e)}"}


def predict_model(
    input_dir: str, model_path: str, output_file: str = "submission.csv"
) -> Dict[str, str]:
    """
    Generate predictions using trained model.
    
    Args:
        input_dir: Directory containing test.csv and sample_submission.csv
        model_path: Path to the trained model
        output_file: Path to save predictions
        
    Returns:
        Dictionary with prediction status
    """
    try:
        warnings.warn("Follow Kaggle rules. No test label usage.")
        
        input_path = Path(input_dir).expanduser().resolve()
        test_path = input_path / "test.csv"
        sample_path = input_path / "sample_submission.csv"
        
        test_df = pd.read_csv(test_path)
        sample_df = pd.read_csv(sample_path)
        
        from src.models import AgentArtifact
        artifact: AgentArtifact = joblib.load(model_path)
        
        predictions = artifact.predict(test_df)
        predictions = predictions[artifact.submission_columns]
        
        dtype_map = sample_df.dtypes.to_dict()
        for col, dtype in dtype_map.items():
            if col in predictions.columns:
                try:
                    predictions[col] = predictions[col].astype(dtype)
                except Exception:
                    pass
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output_path, index=False)
        
        from datetime import datetime, timezone
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        timestamped_path = output_path.with_name(f"{output_path.stem}_{timestamp}.csv")
        predictions.to_csv(timestamped_path, index=False)
        
        return {
            "status": "success",
            "message": f"Predictions saved to {output_file} and {timestamped_path.name}",
            "rows": len(predictions),
            "columns": list(predictions.columns)
        }
    except Exception as e:
        return {"status": "error", "message": f"Prediction failed: {str(e)}"}

