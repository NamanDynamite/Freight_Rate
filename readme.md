# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train-test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `data/validation_predictions.csv`.
4. Predict every row in `data/december-chart-inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Validation and data split approach

- Use `data/train-test.csv` as the labeled training dataset.
- If the provided `validation.csv` / `validation_clean.csv` file contains no `posted_rate` labels, the model pipeline creates an internal 80/20 train/validation split from `train-test_clean.csv` for evaluation.
- The model is trained on the internal training split and evaluated on the internal validation split using mean absolute error (MAE) and R².
- After evaluation, the model is retrained on the full `train-test_clean.csv` dataset to produce the final predictions.
- Final outputs are:
  - `data/validation_predictions.csv` with `load_id` and `predicted_rate`
  - `data/december-chart-inputs.csv` updated with `predicted_rate` values
- December predictions use fixed input values and impute missing `market_index` and `quote_signal` from the training set medians.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link