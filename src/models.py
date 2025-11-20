"""
Data models for the agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class TargetModel:
    """Model for a single target variable."""
    name: str
    task_type: str
    metric_name: str
    cv_scores: List[float] = field(default_factory=list)
    pipeline: Pipeline | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions for this target."""
        if self.pipeline is None:
            raise ValueError(f"Pipeline for target '{self.name}' is not fitted.")
        if self.task_type == "classification":
            if hasattr(self.pipeline, "predict_proba"):
                proba = self.pipeline.predict_proba(X)
                if proba.ndim == 2 and proba.shape[1] > 1:
                    return proba[:, 1]
                return proba.ravel()
        preds = self.pipeline.predict(X)
        return np.asarray(preds)


@dataclass
class AgentArtifact:
    """Complete model artifact containing all trained models."""
    version: str
    created_at: str
    seed: int
    id_columns: List[str]
    target_columns: List[str]
    feature_columns: List[str]
    submission_columns: List[str]
    target_models: Dict[str, TargetModel]
    extra_metadata: Dict[str, str] = field(default_factory=dict)

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions for all targets."""
        feature_frame = test_df[self.feature_columns]
        predictions = []
        for target in self.target_columns:
            model = self.target_models[target]
            preds = model.predict(feature_frame)
            predictions.append(preds)

        submission = pd.DataFrame()
        for col in self.id_columns:
            submission[col] = test_df[col].values
        for target, preds in zip(self.target_columns, predictions):
            submission[target] = preds

        # Reorder according to sample submission columns
        submission = submission[self.submission_columns]
        return submission

