"""
ADK-based agent for the Agents Intensive – Capstone Project competition.

This is the main agent file that provides an interactive web interface
for training and prediction using Google's Agent Development Kit (ADK).

Run with: adk web
"""
from __future__ import annotations

import warnings
from pathlib import Path

try:
    from google.genai import types
    from google.genai.client import Client
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False
    warnings.warn("google-adk not installed. Install with: pip install google-adk")

from src import config
from src.tools import load_competition_data, predict_model, train_model

warnings.filterwarnings("ignore")


def create_agent() -> types.Agent:
    """
    Create the main ADK agent for Kaggle competition tasks.
    
    This agent orchestrates training and prediction workflows for
    the Agents Intensive Capstone Project competition.
    """
    if not ADK_AVAILABLE:
        raise ImportError("google-adk is required. Install with: pip install google-adk")
    
    client = Client()
    
    agent = client.agents.create(
        name="kaggle_competition_agent",
        model=config.DEFAULT_MODEL,
        description=(
            "An intelligent agent for Kaggle machine learning competitions. "
            "I help you train models, generate predictions, and create submission files "
            "for the Agents Intensive Capstone Project. I ensure all submissions follow "
            "Kaggle rules and never use test labels."
        ),
        instructions=(
            "You are a helpful assistant for Kaggle machine learning competitions. "
            "Your primary tasks are:\n\n"
            "1. **Data Loading**: Load and validate competition data files (train.csv, test.csv, sample_submission.csv)\n"
            "2. **Model Training**: Train machine learning models on the training data with proper cross-validation\n"
            "3. **Prediction**: Generate predictions on test data and create submission files\n"
            "4. **Validation**: Ensure submissions match the sample_submission.csv format exactly\n\n"
            "Always:\n"
            "- Warn users about following Kaggle rules (no test label usage)\n"
            "- Validate data files before processing\n"
            "- Provide clear status updates during training and prediction\n"
            "- Ensure submission files match the required format\n"
            "- Use deterministic random seeds for reproducibility\n\n"
            "When training, provide information about:\n"
            "- Number of features and targets detected\n"
            "- Task types (classification vs regression)\n"
            "- Cross-validation scores\n"
            "- Model save location\n\n"
            "When predicting, confirm:\n"
            "- Model loaded successfully\n"
            "- Predictions generated\n"
            "- Submission file created with correct format\n"
        ),
        tools=[
            {
                "function_declarations": [
                    {
                        "name": "load_competition_data",
                        "description": "Load and validate competition data files from the specified directory. Checks for train.csv, test.csv, and sample_submission.csv.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input_dir": {
                                    "type": "string",
                                    "description": "Directory path containing the competition CSV files (default: 'data')"
                                }
                            },
                            "required": []
                        }
                    },
                    {
                        "name": "train_model",
                        "description": "Train a machine learning model on the competition training data. Performs preprocessing, cross-validation, and saves the trained model.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input_dir": {
                                    "type": "string",
                                    "description": "Directory containing train.csv, test.csv, and sample_submission.csv (default: 'data')"
                                },
                                "model_path": {
                                    "type": "string",
                                    "description": "Path where the trained model will be saved (default: 'model.joblib')"
                                },
                                "seed": {
                                    "type": "integer",
                                    "description": "Random seed for reproducibility (default: 42)"
                                }
                            },
                            "required": []
                        }
                    },
                    {
                        "name": "predict_model",
                        "description": "Generate predictions using a trained model and create a submission file in the correct format.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input_dir": {
                                    "type": "string",
                                    "description": "Directory containing test.csv and sample_submission.csv (default: 'data')"
                                },
                                "model_path": {
                                    "type": "string",
                                    "description": "Path to the trained model file (default: 'model.joblib')"
                                },
                                "output_file": {
                                    "type": "string",
                                    "description": "Path for the submission CSV file (default: 'submission.csv')"
                                }
                            },
                            "required": []
                        }
                    }
                ]
            }
        ]
    )
    
    return agent


# Tool handlers for ADK
def handle_load_data(input_dir: str = "data") -> dict:
    """Handle load_competition_data tool call."""
    return load_competition_data(input_dir)


def handle_train(input_dir: str = "data", model_path: str = "model.joblib", seed: int = 42) -> dict:
    """Handle train_model tool call."""
    return train_model(input_dir, model_path, seed)


def handle_predict(input_dir: str = "data", model_path: str = "model.joblib", output_file: str = "submission.csv") -> dict:
    """Handle predict_model tool call."""
    return predict_model(input_dir, model_path, output_file)


# Tool registry for ADK
TOOL_HANDLERS = {
    "load_competition_data": handle_load_data,
    "train_model": handle_train,
    "predict_model": handle_predict,
}


# Keep legacy CLI support
if __name__ == "__main__":
    import sys
    from src.agent_legacy import main as legacy_main
    legacy_main(sys.argv[1:])
