"""Settings for the Titanic models and experiments."""

from pathlib import Path


class Config:
    """Paths, cross-validation settings, and model hyperparameters."""

    PROJECT_ROOT = Path(__file__).resolve().parent
    DATA_DIR = PROJECT_ROOT / "data"
    TRAIN_PATH = DATA_DIR / "train.csv"
    TEST_PATH = DATA_DIR / "test.csv"
    PASSENGER_ID_COLUMN = "PassengerId"
    TARGET_COLUMN = "Survived"

    # Experiment settings.
    RANDOM_STATE = 888
    SHUFFLE = True
    CV_SPLITS = 5
    MODE = "DL"  # "ML" or "DL"
    USE_ENSEMBLE = False
    ENSEMBLE_MODELS = ["logreg", "forest", "knn", "cat", "xg"]
    ENSEMBLE_TYPE = "hard"  # "hard", "soft", "stack_logreg", "stack_ridge"
    EXPERIMENTS = [
        "baseline",
        "exp1",
        "exp2",
        "exp3",
        "exp4",
        "exp5",
        "exp6",
        "all",
    ]

    BASELINE_COLS = ["Pclass", "Sex", "SibSp", "Parch", "Fare", "Age"]

    # PyTorch training settings.
    TRAIN_BATCH_SIZE = 64
    TEST_BATCH_SIZE = 256
    N_EPOCHS = 45
    LR = 3e-3

    # Scikit-learn model settings.
    MODEL_NAME = "logreg"

    MODEL_SCALING = {
        "logreg": True,
        "knn": True,
        "tree": False,
        "forest": False,
        "cat": False,
        "xg": False,
        "light": False,
    }

    LOGREG_PARAMS = {
        "solver": "saga",
        "l1_ratio": 0.2,
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 42,
    }

    KNN_PARAMS = {
        "n_neighbors": 25,
        "weights": "uniform",
        "p": 2,
    }

    TREE_PARAMS = {
        "criterion": "entropy",
        "max_depth": 4,
        "min_samples_split": 10,
        "min_samples_leaf": 10,
        "max_features": 0.8,
        "ccp_alpha": 0.01,
    }

    FOREST_PARAMS = {
        "n_estimators": 300,
        "min_samples_split": 2,
        "min_samples_leaf": 5,
        "max_samples": None,
        "max_features": 0.6,
        "max_depth": 4,
        "criterion": "entropy",
        "random_state": 42,
    }

    CAT_PARAMS = {
        "random_strength": 1,
        "learning_rate": 0.015,
        "l2_leaf_reg": 8,
        "iterations": 300,
        "depth": 4,
        "verbose": False,
        "allow_writing_files": False,
    }

    XG_PARAMS = {
        "subsample": 0.8,
        "reg_lambda": 10,
        "reg_alpha": 1,
        "n_estimators": 300,
        "max_depth": 2,
        "learning_rate": 0.025,
        "gamma": 0.1,
    }

    LIGHT_PARAMS = {
        "reg_lambda": 0.5,
        "reg_alpha": 0.1,
        "num_leaves": 6,
        "n_estimators": 150,
        "max_depth": 2,
        "learning_rate": 0.03,
    }

    # Parameter grids for notebook tuning experiments.
    GS_LOGREG_PARAMS = {
        "logisticregression__l1_ratio": [0.2, 0.5, 0.8],
        "logisticregression__C": [0.05, 0.1, 0.25, 0.5, 1.0],
        "logisticregression__solver": ["saga"],
        "logisticregression__max_iter": [1000],
    }

    GS_KNN_PARAMS = {
        "kneighborsclassifier__n_neighbors": list(range(1, 100, 2)),
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__p": [1, 2],
    }

    GS_TREE_PARAMS = {
        "decisiontreeclassifier__criterion": ["gini", "entropy"],
        "decisiontreeclassifier__max_depth": [3, 4, 5],
        "decisiontreeclassifier__min_samples_split": [10, 20, 30],
        "decisiontreeclassifier__min_samples_leaf": [5, 10, 15],
        "decisiontreeclassifier__max_features": [None, 0.8],
        "decisiontreeclassifier__ccp_alpha": [0.0, 0.002, 0.005, 0.01, 0.02],
    }

    GS_FOREST_PARAMS = {
        "randomforestclassifier__n_estimators": [100, 200, 300],
        "randomforestclassifier__criterion": ["gini", "entropy"],
        "randomforestclassifier__max_depth": [3, 4, 5, 6],
        "randomforestclassifier__min_samples_split": [2, 5, 10, 20],
        "randomforestclassifier__min_samples_leaf": [3, 5, 8, 12],
        "randomforestclassifier__max_features": ["sqrt", "log2", 0.6],
        "randomforestclassifier__max_samples": [0.7, 0.85, None],
    }

    GS_CAT_PARAMS = {
        "catboostclassifier__iterations": [100, 300, 500],
        "catboostclassifier__learning_rate": [0.015, 0.025, 0.03],
        "catboostclassifier__depth": [4, 5],
        "catboostclassifier__l2_leaf_reg": [3, 5, 8, 10],
        "catboostclassifier__random_strength": [0, 1, 5, 3],
    }

    GS_XG_PARAMS = {
        "xgbclassifier__n_estimators": [50, 100, 150, 300],
        "xgbclassifier__learning_rate": [0.015, 0.025, 0.03],
        "xgbclassifier__max_depth": [2, 4, 5],
        "xgbclassifier__gamma": [0, 0.1, 0.3],
        "xgbclassifier__subsample": [0.8],
        "xgbclassifier__reg_alpha": [0, 0.01, 0.1, 1],
        "xgbclassifier__reg_lambda": [0.1, 10],
    }

    GS_LIGHT_PARAMS = {
        "lgbmclassifier__n_estimators": [150],
        "lgbmclassifier__learning_rate": [0.01, 0.03, 0.05],
        "lgbmclassifier__num_leaves": [4, 6, 8],
        "lgbmclassifier__max_depth": [2],
        "lgbmclassifier__reg_alpha": [0, 0.1, 0.3],
        "lgbmclassifier__reg_lambda": [0, 0.1, 0.5],
    }
