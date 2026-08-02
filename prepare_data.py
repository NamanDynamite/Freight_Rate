from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=['date'])


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def build_imputers(train: pd.DataFrame) -> tuple[dict[pd.Timestamp, float], dict[tuple[str, str], float], float, float]:
    date_median = (
        train.loc[train['market_index'].notna()]
        .groupby('date')['market_index']
        .median()
        .to_dict()
    )
    route_median = (
        train.loc[train['weight'].notna()]
        .groupby(['pickup', 'delivery'])['weight']
        .median()
        .to_dict()
    )
    overall_weight = float(train['weight'].median())
    overall_market = float(train['market_index'].median())
    return date_median, route_median, overall_weight, overall_market


def fill_weight(df: pd.DataFrame, route_median: dict[tuple[str, str], float], overall_weight: float) -> pd.Series:
    def route_fill(row):
        if pd.notna(row['weight']):
            return row['weight']
        key = (row['pickup'], row['delivery'])
        return route_median.get(key, overall_weight)

    return df.apply(route_fill, axis=1).astype(float)


def fill_market_index(df: pd.DataFrame, date_median: dict[pd.Timestamp, float], overall_market: float) -> pd.Series:
    def date_fill(row):
        if pd.notna(row['market_index']):
            return row['market_index']
        return date_median.get(row['date'], overall_market)

    return df.apply(date_fill, axis=1).astype(float)


def clean_dataframe(df: pd.DataFrame, date_median: dict[pd.Timestamp, float], route_median: dict[tuple[str, str], float], overall_weight: float, overall_market: float) -> pd.DataFrame:
    df = df.copy()
    if 'weight' in df.columns:
        df['weight'] = fill_weight(df, route_median, overall_weight)
    if 'market_index' in df.columns:
        df['market_index'] = fill_market_index(df, date_median, overall_market)
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_test = load_csv(DATA_DIR / 'train-test.csv')
    validation = load_csv(DATA_DIR / 'validation.csv')

    date_median, route_median, overall_weight, overall_market = build_imputers(train_test)

    train_test_clean = clean_dataframe(train_test, date_median, route_median, overall_weight, overall_market)
    validation_clean = clean_dataframe(validation, date_median, route_median, overall_weight, overall_market)

    save_csv(train_test_clean, DATA_DIR / 'train-test_clean.csv')
    save_csv(validation_clean, DATA_DIR / 'validation_clean.csv')

    print('Saved cleaned files:')
    print(' - train-test_clean.csv', len(train_test_clean), 'rows')
    print(' - validation_clean.csv', len(validation_clean), 'rows')
    print('Missing values after cleaning:')
    for name, df in [('train-test_clean', train_test_clean), ('validation_clean', validation_clean)]:
        print(name, df.isna().sum().to_dict())


if __name__ == '__main__':
    main()
