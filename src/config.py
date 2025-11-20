"""
Configuration for the ADK agent.
"""
from __future__ import annotations

import os
from pathlib import Path

# Model configuration
DEFAULT_MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash-exp")
DEFAULT_SEED = 42

# Paths
DEFAULT_DATA_DIR = Path("data")
DEFAULT_MODEL_PATH = Path("model.joblib")
DEFAULT_OUTPUT_FILE = Path("submission.csv")

