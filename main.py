"""Run the configured Titanic experiment and write its results and submission."""

from functools import partial

import pandas as pd
from sklearn.model_selection import cross_val_score

import ML
from config import Config
from evaluation import collect_cv_results


def evaluate_versions(mode, model_name, score_version):
    """Save the ranked CV report and return the best feature experiment."""
    results = collect_cv_results(Config.EXPERIMENTS, score_version, show_progress=True)
    fold_scores = pd.DataFrame(results.pop("Fold Scores").tolist())
    fold_scores.columns = [f"Fold {number}" for number in range(1, len(fold_scores.columns) + 1)]
    results.insert(0, "Model", model_name)
    results = pd.concat([results, fold_scores], axis=1)
    # When scores tie, prefer the first experiment listed in Config.EXPERIMENTS.
    results = results.sort_values("CV Mean", ascending=False, kind="stable")
    results_dir = Config.PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"cv_results_{mode.lower()}.csv"
    results.to_csv(results_path, index=False)

    best_result = results.iloc[0]
    print(f"Best feature experiment: {best_result['Experiment']}")
    print(f"Best CV accuracy: {best_result['CV Mean']:.4f}")
    print("\nCross-validation results:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults saved to: {results_path}")
    return best_result["Experiment"]


def run_ml(X_train, y_train, X_test, test_ids, folds):
    """Select the ML feature experiment, refit on all data, and save predictions."""
    if Config.USE_ENSEMBLE:
        ensemble_type = Config.ENSEMBLE_TYPE
        model_names = Config.ENSEMBLE_MODELS
        model_name = f"{ensemble_type} ({', '.join(model_names)})"
        build_model = partial(
            ML.build_ensemble, name=ensemble_type, base_model_names=model_names
        )
    else:
        model_name = Config.MODEL_NAME
        build_model = partial(ML.build_pipeline, name=model_name)

    def score_version(version):
        """Score a fresh model configuration on the shared CV folds."""
        model = build_model(version=version)
        return cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")

    best_version = evaluate_versions("ML", model_name, score_version)
    model = build_model(version=best_version)
    model.fit(X_train, y_train)
    ML.make_submission(model, X_test, test_ids, filename="submission_ml.csv")


def run_dl(X_train, y_train, X_test, test_ids, folds):
    """Select the MLP feature experiment, refit on all data, and save predictions."""
    import DL

    def score_version(version):
        """Fit and evaluate a separate MLP for each fold."""
        fold_scores = []
        for train_indices, validation_indices in folds:
            model, preprocessor = DL.train(
                X_train.iloc[train_indices], y_train.iloc[train_indices], version=version
            )
            # Apply the preprocessing fitted on this fold's training rows.
            X_validation = preprocessor.transform(X_train.iloc[validation_indices])
            validation_loader = DL.get_loaders(
                X_validation,
                y_train.iloc[validation_indices],
                batch_size=Config.TEST_BATCH_SIZE,
            )
            fold_scores.append(DL.evaluate(validation_loader, model))
        return fold_scores

    best_version = evaluate_versions("DL", "MLP", score_version)
    model, preprocessor = DL.train(X_train, y_train, version=best_version)
    filename = "submission_dl.csv"
    DL.make_submission(model, preprocessor, X_test, test_ids, filename=filename)
    print(f"Submission saved: {Config.PROJECT_ROOT / 'submission' / filename}")


def main():
    """Load the Kaggle datasets and run the configured training mode."""
    runners = {"ML": run_ml, "DL": run_dl}
    run = runners[Config.MODE]

    train_data = pd.read_csv(Config.TRAIN_PATH)
    test_data = pd.read_csv(Config.TEST_PATH)
    X_train = train_data.drop(columns=[Config.TARGET_COLUMN, Config.PASSENGER_ID_COLUMN])
    y_train = train_data[Config.TARGET_COLUMN]
    X_test = test_data.drop(columns=Config.PASSENGER_ID_COLUMN)
    # Materialize the indices so all feature experiments reuse the same folds.
    folds = list(ML.get_cv().split(X_train, y_train))

    run(X_train, y_train, X_test, test_data[Config.PASSENGER_ID_COLUMN], folds)


if __name__ == "__main__":
    main()
