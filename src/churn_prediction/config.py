RANDOM_STATE = 6967
TEST_SIZE = 0.2

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

TARGET_MAPPING = {
    "No": 0,
    "Yes": 1,
}

# Threshold selection: max F1 over out-of-fold predictions on the dev set
# (same procedure as notebooks/07_cross_validation.ipynb).
CV_FOLDS = 5
CV_RANDOM_STATE = 99
THRESHOLD_GRID = (0.10, 0.90, 0.01)

# Training fails (non-zero exit, nothing saved) below this hold-out ROC-AUC.
MIN_TEST_ROC_AUC = 0.80
