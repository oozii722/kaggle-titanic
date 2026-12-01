"""Feature engineering and preprocessing shared by the ML and DL models."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from config import Config


def _normalized_tickets(tickets):
    """Group missing ticket numbers under a single key for counting."""
    return tickets.fillna("__MISSING_TICKET__")


def _add_age_bands(features, ages):
    """Add decade indicators; missing ages have all indicators set to zero."""
    for lower_bound in range(0, 80, 10):
        upper_bound = lower_bound + 10
        # Include age 80 in the last band while keeping the bands disjoint.
        inclusive = "both" if upper_bound == 80 else "left"
        in_band = ages.between(lower_bound, upper_bound, inclusive=inclusive)
        features[f"Age_{lower_bound}_{upper_bound}"] = in_band.fillna(False).astype(int)


def _encode_cabin_decks(cabins):
    """One-hot encode the grouped deck letters, including unknown cabins."""
    decks = cabins.fillna("Unknown").astype(str).str[0].replace({
        "A": "ABC",
        "B": "ABC",
        "C": "ABC",
        "F": "FGT",
        "G": "FGT",
        "T": "FGT",
    })
    encoded_decks = pd.get_dummies(decks, dtype=int)
    # Each split needs the same columns even when some decks are absent.
    return encoded_decks.reindex(columns=["ABC", "D", "E", "FGT", "U"], fill_value=0)


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transform raw Titanic passenger records for a feature experiment."""

    def __init__(self, version="baseline", baseline_cols=None):
        """Store the experiment name and any override of the baseline columns."""
        self.version = version
        self.baseline_cols = baseline_cols

    def fit(self, X, y=None):
        """Learn ticket frequencies from the training passengers when needed."""
        if self.version in {"exp1", "all"}:
            self.ticket_counts_ = _normalized_tickets(X["Ticket"]).value_counts()
        return self

    def transform(self, X):
        """Build numeric features for the configured experiment."""
        baseline_cols = (
            Config.BASELINE_COLS if self.baseline_cols is None else self.baseline_cols
        )
        features = X[baseline_cols].copy()
        features["Sex"] = features["Sex"].map({"male": 0, "female": 1, 0: 0, 1: 1})

        if self.version in {"exp1", "exp2", "exp3", "exp4", "all"}:
            relatives_onboard = X["SibSp"] + X["Parch"]
            if self.version in {"exp1", "all"}:
                features["SoloFare"] = X["Fare"] / (relatives_onboard + 1)
                tickets = _normalized_tickets(X["Ticket"])
                # Use frequencies learned in fit; tickets unseen in training get zero.
                features["QpT"] = tickets.map(self.ticket_counts_).fillna(0)
            if self.version in {"exp2", "exp4", "all"}:
                features["NoR"] = relatives_onboard
            if self.version in {"exp3", "exp4", "all"}:
                features["IsAlone"] = (relatives_onboard == 0).astype(int)

        if self.version in {"exp5", "all"}:
            _add_age_bands(features, X["Age"])
        if self.version in {"exp6", "all"}:
            features = pd.concat([features, _encode_cabin_decks(X["Cabin"])], axis=1)

        return features


def build_preprocessing_steps(version, *, scale):
    """Create fresh feature engineering, imputation, and optional scaling steps."""
    steps = [TitanicFeatureEngineer(version=version), SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    return steps
