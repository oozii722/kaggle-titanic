"""Scikit-learn models, ensembles, and experiment helpers."""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import Config
from evaluation import collect_cv_results
from preprocessing import TitanicFeatureEngineer as TitanicFeatureEngineer
from preprocessing import build_preprocessing_steps
from submissions import save_submission


def get_model(model_name=None):
    """Create the estimator for a model name or use the configured default."""
    if model_name is None:
        model_name = Config.MODEL_NAME

    model_specs = {
        "logreg": (LogisticRegression, Config.LOGREG_PARAMS),
        "knn": (KNeighborsClassifier, Config.KNN_PARAMS),
        "tree": (DecisionTreeClassifier, Config.TREE_PARAMS),
        "forest": (RandomForestClassifier, Config.FOREST_PARAMS),
        "cat": (CatBoostClassifier, Config.CAT_PARAMS),
        "light": (LGBMClassifier, Config.LIGHT_PARAMS),
        "xg": (XGBClassifier, Config.XG_PARAMS),
    }
    model_spec = model_specs.get(model_name)
    if model_spec is None:
        return None

    estimator_class, parameters = model_spec
    return estimator_class(**parameters)


def train_model(X_train, y_train, model_name, version):
    """Fit an ML pipeline on the supplied training passengers."""
    return build_pipeline(version=version, name=model_name).fit(X_train, y_train)


def build_pipeline(version, name=None):
    """Build an unfitted ML pipeline for one model and feature experiment."""
    model_name = Config.MODEL_NAME if name is None else name
    model = get_model(model_name)
    steps = build_preprocessing_steps(version, scale=Config.MODEL_SCALING[model_name])
    return make_pipeline(*steps, model)


def build_ensemble(name, version, base_model_names):
    """Build a voting or stacking classifier from independent ML pipelines."""
    estimators = [
        (model_name, build_pipeline(version=version, name=model_name))
        for model_name in base_model_names
    ]

    if name in {"hard", "soft"}:
        return VotingClassifier(estimators=estimators, voting=name)

    if name in {"stack_logreg", "stack_ridge"}:
        final_estimator = (
            LogisticRegression(max_iter=1000)
            if name == "stack_logreg"
            else RidgeClassifier()
        )
        # Stacking trains the final estimator on out-of-fold probabilities.
        return StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=Config.CV_SPLITS,
            stack_method="predict_proba",
        )


def run_experiments(data, y, experiments, cv, scoring="accuracy", n_jobs=-1):
    """Return ranked CV results and the highest-scoring feature experiment."""

    def score_version(version):
        """Cross-validate a fresh pipeline for this feature experiment."""
        return cross_val_score(
            build_pipeline(version=version),
            data,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
        )

    results = collect_cv_results(experiments, score_version)
    results = results.sort_values("CV Mean", ascending=False).reset_index(drop=True)
    return results, results.loc[0, "Experiment"]


def get_cv():
    """Create the stratified cross-validator for survival labels."""
    return StratifiedKFold(
        n_splits=Config.CV_SPLITS,
        shuffle=Config.SHUFFLE,
        random_state=Config.RANDOM_STATE,
    )


def make_submission(model, X_test, test_ids, filename="submission.csv"):
    """Predict survival with a fitted ML model and save the submission CSV."""
    predictions = model.predict(X_test).astype(int)
    submission, submission_path = save_submission(test_ids, predictions, filename)
    print(f"Submission saved: {submission_path}")
    print(f"Submission shape: {submission.shape}")
    return submission
