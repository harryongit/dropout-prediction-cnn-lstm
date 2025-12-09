# CNN‑LSTM Dropout Prediction

Predicts student dropout risk using a hybrid CNN‑LSTM that models both feature interactions and temporal patterns. The repo provides a reproducible training pipeline, saved artifacts, and a Streamlit dashboard with live plots and tables.

**Highlights**
- End‑to‑end pipeline: data generation → scaling → SMOTE → sequence reshape → training → evaluation
- TensorFlow model with automatic scikit‑learn fallback if TensorFlow is unavailable
- Persisted artifacts for easy inspection and sharing; dashboard renders live or from saved files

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
- Train the model (saves models, metrics, and visualizations)
```
python -m src.train
```
- Launch the dashboard
```
python -m streamlit run demo\app.py
```

## Results (from repo outputs)

- Final metrics (`results/final_metrics.json`):
  - Accuracy: `0.853`
  - Precision: `0.4646`
  - Recall: `0.9147`
  - F1‑score: `0.6162`
  - AUC‑ROC: `0.9507`
  - Specificity: `0.8439`
- Confusion matrix (`results/metrics.json`):
  - `[[735, 136], [11, 118]]` with rows `[Non‑Dropout, Dropout]`
  - True negatives `735`, false positives `136`, false negatives `11`, true positives `118`
- Baseline vs CNN‑LSTM (`results/model_comparison.json`):
  - Accuracy: baseline `0.901` → cnn_lstm `0.853` (−0.048)
  - Precision: baseline `0.590` → cnn_lstm `0.465` (−0.126)
  - Recall: baseline `0.760` → cnn_lstm `0.915` (+0.155)
  - F1‑score: baseline `0.664` → cnn_lstm `0.616` (−0.048)
  - AUC‑ROC: baseline `0.958` → cnn_lstm `0.951` (−0.007)
  - Specificity: cnn_lstm `0.844` (baseline N/A)

### Visualizations

- Composite figure saved to `results/model_results_complete.png` showing:
  - Training loss over epochs and validation loss
  - Training accuracy and validation accuracy
  - Confusion matrix heatmap
  - ROC curve with AUC and random classifier reference
- Streamlit dashboard reproduces these and adds Precision‑Recall curve, Feature Analysis, and Performance Comparison tables.

## Saved Artifacts

- Models
  - `models/cnn_lstm.keras` (TensorFlow) or `models/cnn_lstm.joblib` (fallback)
  - `models/final_cnn_lstm_model.h5`, `models/best_cnn_lstm_model.h5` (TensorFlow runs)
  - `models/metadata.json` (timesteps, features_per_step, input_shape)
- Results
  - `results/metrics.json`, `results/final_metrics.json`
  - `results/model_results_complete.png`
  - `results/model_comparison.json`
  - `results/training_history.csv` (per‑epoch metrics used in dashboard)
  - `results/real_time_predictions.csv` (sample predictions for demo)
- Data
  - `data/raw/student_data_raw.csv` (synthetic raw dataset)
  - `data/processed/*.npy` (train/test arrays consumed by the dashboard)

## Dashboard

- Start with `python -m streamlit run demo\app.py`
- Automatically loads the trained model from `models/`
- Shows the composite results when `data/processed` arrays and `results/training_history.csv` exist
- Falls back to saved image and metrics if processed arrays are missing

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
├─ data/
├─ demo/
├─ docs/
├─ models/
├─ results/
├─ src/
└─ tests/
```

## Model Results

![Model Results](results/model_results_complete.png)
