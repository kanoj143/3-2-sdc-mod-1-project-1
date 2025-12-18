import os
from src.data_loader import load_raw_data
from src.preprocess import prepare_data_for_training
from src.train import build_model_pipeline

def test_preprocess_and_model():
    df = load_raw_data()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_for_training(df)
    pipe = build_model_pipeline(preprocessor)

    pipe.fit(X_train, y_train)
    score = pipe.score(X_test, y_test)

    assert 0.0 <= score <= 1.0
    assert len(X_test) == len(y_test)
