import os
import pandas as pd
from .config import RAW_DATA_PATH, PROCESSED_DATA_PATH, ID_COLUMNS

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df

def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw data not found at {path}")
    df = pd.read_csv(path)
    df = normalize_columns(df)
    return df

def save_processed_data(df: pd.DataFrame, path: str = PROCESSED_DATA_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

def load_processed_data(path: str = PROCESSED_DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed data not found at {path}")
    df = pd.read_csv(path)
    df = normalize_columns(df)
    return df

def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    existing_ids = [c for c in ID_COLUMNS if c in df.columns]
    return df.drop(columns=existing_ids) if existing_ids else df
