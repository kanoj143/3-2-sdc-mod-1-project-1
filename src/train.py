import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from .config import BEST_MODEL_PATH, CV_FOLDS, SCORING
from .data_loader import load_raw_data
from .preprocess import prepare_data_for_training

def build_model_pipeline(preprocessor) -> Pipeline:
    clf = LogisticRegression(max_iter=1000, solver="liblinear")
    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ]
    )
    return pipe

def train_and_select_model():
    df_raw = load_raw_data()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_for_training(df_raw)

    pipe = build_model_pipeline(preprocessor)

    param_grid = {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__penalty": ["l1", "l2"],
    }

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=CV_FOLDS,
        scoring=SCORING,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)

    return best_model, (X_train, X_test, y_train, y_test), search.best_params_, search.best_score_
