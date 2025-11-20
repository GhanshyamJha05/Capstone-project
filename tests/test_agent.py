"""Basic smoke tests for the Agents Intensive capstone agent."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import joblib

from src import agent


DATA_DIR = Path("data")
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODEL_PATH = Path("model.joblib")
SUBMISSION_PATH = Path("submission.csv")


def require_files(*paths: Path):
    missing = [path for path in paths if not path.exists()]
    if missing:
        pytest.skip(f"Missing required artifact(s): {missing}")


def test_submission_matches_sample_structure():
    require_files(SAMPLE_PATH, SUBMISSION_PATH)
    sample_df = pd.read_csv(SAMPLE_PATH)
    submission_df = pd.read_csv(SUBMISSION_PATH)

    assert submission_df.shape[0] == sample_df.shape[0], "Row count mismatch."
    assert list(submission_df.columns) == list(
        sample_df.columns
    ), "Columns differ from sample template."

    numeric_values = submission_df.select_dtypes(include=[np.number]).to_numpy()
    assert np.isfinite(numeric_values).all(), "Non-finite values in submission."


def test_model_round_trip_prediction():
    require_files(MODEL_PATH, TEST_PATH, SAMPLE_PATH)
    # Import classes to ensure they're available for unpickling
    from src.agent import AgentArtifact, TargetModel
    import sys
    # Register classes in __main__ namespace for joblib compatibility
    # (models saved via CLI have classes in __main__ namespace)
    if not hasattr(sys.modules.get('__main__', None) or type('obj', (object,), {})(), 'AgentArtifact'):
        import types
        if '__main__' not in sys.modules:
            sys.modules['__main__'] = types.ModuleType('__main__')
        sys.modules['__main__'].AgentArtifact = AgentArtifact
        sys.modules['__main__'].TargetModel = TargetModel
    artifact = joblib.load(MODEL_PATH)
    _, test_df, sample_df = agent.load_competition_data(DATA_DIR)

    output = artifact.predict(test_df)
    assert list(output.columns) == list(
        sample_df.columns
    ), "Prediction columns should mirror sample submission."
    numeric_values = output.select_dtypes(include=[np.number]).to_numpy()
    assert np.isfinite(numeric_values).all(), "Predictions must be finite."

