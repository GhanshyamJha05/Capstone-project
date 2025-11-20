# Agents Intensive – Capstone Project

An ADK-based agent for Kaggle machine learning competitions, providing an interactive web interface for training and prediction workflows.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API Key
Copy `.env.example` to `.env` and add your Google API key:
```bash
GOOGLE_API_KEY=your-api-key-here
```

Or set it as an environment variable:
```bash
# Linux/Mac
export GOOGLE_API_KEY=your-api-key-here

# Windows PowerShell
$env:GOOGLE_API_KEY="your-api-key-here"
```

Get your API key from: https://ai.google.dev/

### 3. Start Web Interface
```bash
python -m google.adk.cli web .
```

Open http://127.0.0.1:8000 in your browser to interact with the agent.

## Overview

This agent provides:
- **Interactive web interface** powered by Google's Agent Development Kit (ADK)
- **ML tools** for data loading, model training, and prediction generation
- **Reproducible notebook** (`notebook.ipynb`) for end-to-end workflow
- **Validation tests** to ensure submission correctness

Through the web interface, you can:
- Load and validate competition data
- Train machine learning models with cross-validation
- Generate predictions and create submission files
- All via natural language conversation

## Project Structure
```
capstone/
├── agent.py              # Main ADK agent
├── adk.yaml             # ADK configuration
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
├── notebook.ipynb       # Jupyter notebook workflow
├── src/                 # Source code
│   ├── tools.py         # ML operations (load, train, predict)
│   ├── models.py        # Data models
│   ├── config.py        # Configuration
│   └── agent_legacy.py  # CLI agent (optional)
├── tests/               # Test files
└── data/                # Competition data (not in git)
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

## Using the Web Interface

### Start the Agent
```bash
python -m google.adk.cli web .
```

Navigate to http://127.0.0.1:8000 and select the agent from the list.

### Agent Capabilities

**Load Data:**
- "Load the competition data from the data directory"
- Validates train.csv, test.csv, and sample_submission.csv

**Train Model:**
- "Train a model on the data"
- Performs preprocessing, cross-validation, and model training
- Saves model to `model.joblib`

**Generate Predictions:**
- "Generate predictions and create a submission file"
- Creates predictions on test data
- Saves `submission.csv` in the correct format

The agent ensures:
- Submissions match sample_submission.csv format exactly
- No test labels are used (follows Kaggle rules)
- Deterministic results with fixed random seeds

## Data Setup

Place the competition files inside `data/`:
- `train.csv`
- `test.csv`
- `sample_submission.csv`

The agent automatically infers ID vs. target columns from `sample_submission.csv` and never uses test labels.

## Alternative: Jupyter Notebook

Open `notebook.ipynb` and run all cells:
1. Load and validate data
2. Exploratory data analysis
3. Train model with cross-validation
4. Generate predictions and create submission.csv

The notebook uses the same ML pipeline as the ADK agent.

## Testing

After generating artifacts, run tests:
```bash
pytest
```

Tests verify:
- Submission format matches sample_submission.csv
- Predictions are valid (finite values)
- Model can be loaded and used for prediction

## Kaggle Submission

Submit `submission.csv` via Kaggle website or CLI:
```bash
kaggle competitions submit -c <competition-slug> -f submission.csv -m "Submission message"
```

## Requirements

- Python 3.10+
- Google API key for Gemini models
- Dependencies listed in `requirements.txt`


