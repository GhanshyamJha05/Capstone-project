# How to run

## Quick Start (ADK Web Interface)
```bash
pip install -r requirements.txt
adk web
```
Then open http://localhost:8000 in your browser to interact with the agent through a web interface.

## Overview
This repo contains an ADK-based agent for the **Agents Intensive – Capstone Project** competition. Built with Google's Agent Development Kit (ADK), it provides:
- **Interactive web interface** via `adk web` command
- **Multi-agent system** for training and prediction workflows
- **ML tools** for data loading, model training, and prediction generation
- **Reproducible notebook** (`notebook.ipynb`) for end-to-end workflow
- **Validation tests** (`tests/`) to ensure submission correctness

The agent uses ADK to provide an interactive experience where you can:
- Load and validate competition data
- Train machine learning models with cross-validation
- Generate predictions and create submission files
- All through a conversational web interface

All paths are relative so the project runs unchanged on both Kaggle Notebooks and local machines.

## Data expectations
Place the official competition files inside `data/`:
- `train.csv`
- `test.csv`
- `sample_submission.csv`

The agent automatically infers ID vs. target columns from `sample_submission.csv` and never touches hidden labels.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Note:** You'll need a Google AI API key for ADK. Set it as an environment variable:
```bash
export GOOGLE_API_KEY=your-api-key-here  # Linux/Mac
set GOOGLE_API_KEY=your-api-key-here     # Windows
```

## Using the ADK Web Interface

### Start the Web Interface
```bash
adk web
```
This starts a local web server at http://localhost:8000 where you can interact with the agent.

### Agent Capabilities
Through the web interface, you can:

1. **Load Data**: Ask the agent to "load the competition data" - it will validate train.csv, test.csv, and sample_submission.csv
2. **Train Model**: Say "train a model on the data" - the agent will:
   - Perform preprocessing (handling missing values, encoding categoricals)
   - Run cross-validation
   - Train HistGradientBoosting models
   - Save the model to model.joblib
3. **Generate Predictions**: Ask to "generate predictions" - the agent will:
   - Load the trained model
   - Create predictions on test data
   - Save submission.csv in the correct format

The agent ensures:
- All submissions match sample_submission.csv format exactly
- No test labels are used (follows Kaggle rules)
- Deterministic results with fixed random seeds
- Both submission.csv and timestamped backups are created

### Legacy CLI (Alternative)
If you prefer command-line usage, you can still use the legacy CLI:
```bash
python -m src.agent_legacy --mode train --input-dir data --model-path model.joblib
python -m src.agent_legacy --mode predict --input-dir data --model-path model.joblib --output-file submission.csv
```

## Notebook workflow
Open `notebook.ipynb` and run all cells end-to-end:
1. Data loading + sanity checks
2. Lightweight EDA
3. Shared preprocessing + cross-validation
4. Model training
5. Inference and submission export (final cell writes `submission.csv`)

Running the notebook reproduces the agent behavior with inline visuals and commentary. The notebook uses the same ML pipeline as the ADK agent.

## Tests
After generating `model.joblib` and `submission.csv`, run:
```bash
pytest
```
Tests confirm:
- submission rows & columns equal the sample template
- predictions are finite
- the saved model reloads and predicts without crashing
Graceful skips occur if the necessary artifacts are absent.

## Kaggle submission
Submit your `submission.csv` file via the Kaggle website or using the Kaggle CLI:
```bash
kaggle competitions submit -c <competition-slug> -f submission.csv -m "Submission message"
```

## Reproducible packaging
Use `Compress-Archive` (Windows) or `zip` (Linux/Mac) to regenerate `submission_package.zip`. Uploading this archive to Kaggle ensures every required artifact (agent, notebook, tests, docs) travels together.


