# Freight Rate Prediction Challenge

This repository contains the code and workflow for predicting freight load rates, generating validation submissions, and producing the December 2025 chart output.

## Project structure

- `prepare_data.py` - data cleaning and imputation logic.
- `train_model.py` - model training, validation, and prediction generation.
- `score.py` - submission validation and December chart creation.
- `requirements.txt` - Python dependencies.
- `data/` - input and output CSV datasets.

## Key files

- `data/train-test.csv` - labeled training dataset with `posted_rate`.
- `data/validation.csv` - validation dataset with unique `load_id` values.
- `data/validation_predictions_template.csv` - prediction template for validation submission.
- `data/december-chart-inputs.csv` - December prediction inputs that need `predicted_rate` values.
- `data/validation_predictions.csv` - generated validation predictions for submission.

## How to run

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Prepare data (if needed):

```bash
python prepare_data.py
```

3. Train the model and create predictions:

```bash
python train_model.py
```

4. Validate submission files and create the December chart:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

## Validation and data split approach

- Use `data/train-test.csv` as the labeled training dataset.
- If the provided `validation.csv` / `validation_clean.csv` file contains no `posted_rate` labels, the model pipeline creates an internal 80/20 train/validation split from `train-test_clean.csv` for evaluation.
- The model is trained on the internal training split and evaluated on the internal validation split using mean absolute error (MAE) and R².
- After evaluation, the model is retrained on the full `train-test_clean.csv` dataset to produce the final predictions.
- Final outputs are:
  - `data/validation_predictions.csv` with `load_id` and `predicted_rate`
  - `data/december-chart-inputs.csv` updated with `predicted_rate` values
- December predictions use fixed input values and impute missing `market_index` and `quote_signal` from the training set medians.

## Model and features

- Model: `RandomForestRegressor`
- Pipeline:
  - One-hot encoding for categorical features: `pickup`, `delivery`, `equipment`, `route`
  - Passthrough numeric features: `distance`, `weight`, `market_index`, `quote_signal`, `month`, `day_of_week`, `day_of_month`, `distance_sq`, `log_weight`
- Feature engineering adds:
  - `route` = `pickup` + `->` + `delivery`
  - `month`, `day_of_week`, `day_of_month`
  - `distance_sq`
  - `log_weight`

## Data quality and imputation

- Missing `weight` values are imputed using route-level medians when available, otherwise the overall training median.
- Missing `market_index` values are imputed using date-level medians, otherwise the overall training median.
- For December predictions, missing `market_index` and `quote_signal` values are filled using training-set medians.

## Submission files

- `validation_predictions.csv` - final validation predictions in `load_id,predicted_rate` format.
- `data/december-chart-inputs.csv` - completed December predictions preserving the original fixed input columns.

## Notes

- Do not include large media files like `Freight_Rate.mkv` in the repository; GitHub limits files to 100MB.
- The validation path supports both labeled and unlabeled validation inputs by creating an internal split when labels are unavailable.
