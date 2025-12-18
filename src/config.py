import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw", "patients.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed", "patients_processed.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

# Column configuration
TARGET_COLUMN = "Readmission"   # Yes/No as target
ID_COLUMNS = ["Patient_ID"]

# Model configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "roc_auc"
