import pandas as pd
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from .config import TARGET_COLUMN, TEST_SIZE, RANDOM_STATE
from .data_loader import drop_id_columns

def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataframe")
    X = df.drop(columns=[TARGET_COLUMN])
    y_raw = df[TARGET_COLUMN]

    # Map Yes/No to 1/0
    if y_raw.dtype == "object":
        y = y_raw.map({"Yes": 1, "No": 0})
    else:
        y = y_raw

    if y.isna().any():
        raise ValueError("Target column contains values outside {'Yes','No'} or NaN after mapping")

    return X, y

def get_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric_features, categorical_features

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features, categorical_features = get_feature_types(X)

    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor

def prepare_data_for_training(df: pd.DataFrame):
    df = drop_id_columns(df)
    df = df.dropna(axis=0)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    return X_train, X_test, y_train, y_test, preprocessor
