"""
ADK-based agent for the Agents Intensive – Capstone Project competition.

This agent provides an interactive web interface for training and prediction
using Google's Agent Development Kit (ADK).
"""
from __future__ import annotations

import os
import warnings

try:
    from google.adk import Agent
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False
    warnings.warn("google-adk not installed. Install with: pip install google-adk")

from src import config
from src.tools import load_competition_data, predict_model, train_model

warnings.filterwarnings("ignore")

# API key should be set via GOOGLE_API_KEY environment variable
# Set it before running: $env:GOOGLE_API_KEY="your-api-key-here"


def create_kaggle_agent():
    """
    Create the main ADK agent for Kaggle competition tasks.
    
    This agent orchestrates training and prediction workflows for
    the Agents Intensive Capstone Project competition.
    """
    if not ADK_AVAILABLE:
        raise ImportError("google-adk is required. Install with: pip install google-adk")
    
    # Create agent with model and instructions
    agent = Agent(
        name="kaggle_competition_agent",
        model=config.DEFAULT_MODEL,
        instruction=(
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
            load_competition_data,
            train_model,
            predict_model
        ]
    )
    
    return agent


# Export root_agent for ADK web interface
root_agent = create_kaggle_agent()
