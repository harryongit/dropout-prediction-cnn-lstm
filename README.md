# CNN‑LSTM Dropout Prediction

Predicts student dropout risk using a hybrid CNN‑LSTM that models both feature interactions and temporal patterns. Includes a full training pipeline, metrics, saved visualizations, and a Streamlit dashboard.

**Highlights**
- End‑to‑end pipeline with data generation, scaling, SMOTE, reshaping to sequences, training, and evaluation
- TensorFlow model with automatic scikit‑learn fallback when TensorFlow is unavailable
- Saved artifacts for reproducible results and a one‑click dashboard

## Quick Start

- Create a virtual environment (optional)
```
python -m venv .venv
.venv\Scripts\activate
```
- Install dependencies
```
python -m pip install -r requirements.txt
```
- Train the model
```
python -m src.train
```
- Launch the dashboard
```
python -m streamlit run demo\app.py
```

## Results

- Final metrics (from `results/final_metrics.json`):
  - Accuracy: 0.853
  - Precision: 0.465
  - Recall: 0.915
  - F1‑score: 0.616
  - AUC‑ROC: 0.951
  - Specificity: 0.844
- Confusion matrix (from `results/metrics.json`):
  - [[735, 136], [11, 118]] where rows are `[Non‑Dropout, Dropout]`
- Comparison vs baseline DNN (from `results/model_comparison.json`):
  - Baseline shows higher accuracy and precision
  - CNN‑LSTM improves recall significantly (+0.155), useful when catching at‑risk students is prioritized

### Visualization

- Composite results image: `results/model_results_complete.png`
- The Streamlit dashboard reproduces these plots and tables live:
  - Training loss and accuracy over epochs
  - Confusion matrix, ROC curve, Precision‑Recall curve
  - Feature analysis table (top numeric features correlated with target)
  - Performance comparison table (baseline vs CNN‑LSTM)

## What Gets Saved

- Models
  - `models/cnn_lstm.keras` (TensorFlow) or `models/cnn_lstm.joblib` (fallback)
  - `models/final_cnn_lstm_model.h5` and `models/best_cnn_lstm_model.h5` when using TensorFlow
  - `models/metadata.json` with input shape and timesteps
- Results
  - `results/metrics.json` and `results/final_metrics.json`
  - `results/model_results_complete.png` (composite figure)
  - `results/model_comparison.json` (baseline vs CNN‑LSTM)
  - `results/training_history.csv` (per‑epoch metrics)
  - `results/real_time_predictions.csv` (sample predictions)
- Data
  - `data/raw/student_data_raw.csv` (synthetic raw dataset)
  - `data/processed/*.npy` (train/test arrays)

## Dashboard

- Start with `python -m streamlit run demo\app.py`
- Loads the trained model automatically from `models/`
- Shows the composite results if `data/processed` and `results/training_history.csv` exist
- Falls back to saved image and metrics when processed arrays aren’t present

## Architecture

- CNN blocks extract local feature patterns, followed by stacked LSTMs to capture sequence dynamics; dense layers produce a sigmoid output
- Code reference: `src/model.py:1`

## Data & Preprocessing

- Synthetic dataset with academic performance, attendance, LMS engagement, trends, and demographics
- One‑hot encoding, scaling, SMOTE upsampling, then reshape to sequences
- Timesteps and features per step are saved in `models/metadata.json`
- Code references:
  - Data generation: `src/data_loader.py:12`
  - Training and preprocessing: `src/train.py:1`

## Configuration

- `config/config.yaml` controls seed, epochs, batch size, learning rate
- `config/paths.yaml` controls directories for models and results

## Troubleshooting

- Import errors for `src`: use `python -m src.train`
- TensorFlow missing: training still works via scikit‑learn fallback; model saved as `.joblib`
- Streamlit plots missing: run training to regenerate `data/processed` and `results/training_history.csv`

## Project Structure

```
dropout-prediction-cnn-lstm/
├─ config/
├─ demo/
├─ models/
├─ results/
├─ src/
└─ tests/
```
