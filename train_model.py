from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'


def load_data(path: Path) -> pd.DataFrame:
    print(f"Loading data from: {path}")
    df = pd.read_csv(path, parse_dates=['date'])
    print(f"Loaded {len(df)} rows with columns: {list(df.columns)}")
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    print("Starting feature engineering...")
    df = df.copy()
    df['route'] = df['pickup'] + '->' + df['delivery']
    df['pickup_delivery'] = df['pickup'] + '_' + df['delivery']
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['distance_sq'] = df['distance'] ** 2
    safe_weight = pd.to_numeric(df['weight'], errors='coerce').clip(lower=0.0)
    df['log_weight'] = np.log1p(safe_weight)
    print(f"Feature engineering complete. Shape: {df.shape}")
    print(f"Sample log_weight values: {df['log_weight'].head().tolist()}")
    return df


def build_pipeline() -> ColumnTransformer:
    categorical_features = ['pickup', 'delivery', 'equipment', 'route']
    numeric_features = ['distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_features),
            ('num', 'passthrough', numeric_features),
        ],
        remainder='drop'
    )
    return preprocessor


def train_model(train: pd.DataFrame) -> Pipeline:
    features = ['pickup', 'delivery', 'equipment', 'route', 'distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
    target = 'posted_rate'

    print("Preparing training data...")
    train = feature_engineer(train)

    X_train = train[features]
    y_train = train[target].values

    print(f"Training shape: {X_train.shape}")
    print(f"Target range: min={y_train.min()}, max={y_train.max()}")

    preprocessor = build_pipeline()
    model = RandomForestRegressor(random_state=42, n_jobs=-1, max_depth=18, n_estimators=250)
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

    print("Fitting model...")
    pipeline.fit(X_train, y_train)
    return pipeline


def save_model_predictions(model, valid: pd.DataFrame, path: Path) -> None:
    features = ['pickup', 'delivery', 'equipment', 'route', 'distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
    valid = feature_engineer(valid)
    preds = model.predict(valid[features])
    valid['predicted_rate'] = preds
    valid[['load_id', 'predicted_rate']].to_csv(path, index=False)

def save_december_predictions(model, december: pd.DataFrame, path: Path, default_market_index: float, default_quote_signal: float) -> None:
    features = ['pickup', 'delivery', 'equipment', 'route', 'distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
    december = december.copy()
    if 'market_index' not in december.columns:
        december['market_index'] = default_market_index
    if 'quote_signal' not in december.columns:
        december['quote_signal'] = default_quote_signal
    december = feature_engineer(december)
    preds = model.predict(december[features])
    december['predicted_rate'] = preds
    december[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']].to_csv(path, index=False)


def main() -> None:
    print(f"Using data directory: {DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train = load_data(DATA_DIR / 'train-test_clean.csv')
    valid = load_data(DATA_DIR / 'validation_clean.csv')
    december = load_data(DATA_DIR / 'december-chart-inputs.csv')

    default_market_index = float(train['market_index'].median())
    default_quote_signal = float(train['quote_signal'].median())
    
    if 'posted_rate' not in valid.columns:
        print('Validation set has no labels — creating internal train/validation split for evaluation.')
        train_internal, eval_internal = train_test_split(train, test_size=0.2, random_state=42)

        print('Training model on internal training split...')
        model = train_model(train_internal)

        print('Evaluating on internal validation split...')
        eval_fe = feature_engineer(eval_internal)
        eval_features = ['pickup', 'delivery', 'equipment', 'route', 'distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
        eval_preds = model.predict(eval_fe[eval_features])
        eval_mae = mean_absolute_error(eval_fe['posted_rate'], eval_preds)
        eval_r2 = r2_score(eval_fe['posted_rate'], eval_preds)
        print(f'Internal validation MAE: {eval_mae:.3f}')
        print(f'Internal validation R2: {eval_r2:.3f}')

        print('Retraining model on the full training dataset for final predictions...')
        model = train_model(train)
    else:
        print('Starting model training on full training set...')
        model = train_model(train)

        print('Evaluating validation performance on provided validation set...')
        valid_fe = feature_engineer(valid)
        eval_features = ['pickup', 'delivery', 'equipment', 'route', 'distance', 'weight', 'market_index', 'quote_signal', 'month', 'day_of_week', 'day_of_month', 'distance_sq', 'log_weight']
        valid_preds = model.predict(valid_fe[eval_features])
        valid_mae = mean_absolute_error(valid_fe['posted_rate'], valid_preds)
        valid_r2 = r2_score(valid_fe['posted_rate'], valid_preds)
        print(f'Validation MAE: {valid_mae:.3f}')
        print(f'Validation R2: {valid_r2:.3f}')

    print("Saving validation predictions...")
    save_model_predictions(model, valid, DATA_DIR / 'validation_predictions.csv')
    print(f'Saved validation_predictions.csv in {DATA_DIR}')

    print("Saving December chart predictions...")
    save_december_predictions(model, december, DATA_DIR / 'december-chart-inputs.csv', default_market_index, default_quote_signal)
    print(f'Saved december-chart-inputs.csv in {DATA_DIR}')


if __name__ == '__main__':
    main()
