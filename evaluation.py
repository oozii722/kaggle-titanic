"""Cross-validation summaries shared by the scripts and ML experiments."""

import numpy as np
import pandas as pd


def collect_cv_results(experiments, score_version, *, show_progress=False):
    """Collect accuracy or other CV scores in the supplied experiment order."""
    rows = []
    for version in experiments:
        if show_progress:
            print(f"Evaluating {version}...", flush=True)
        fold_scores = np.asarray(score_version(version))
        rows.append({
            "Experiment": version,
            "CV Mean": fold_scores.mean(),
            "CV STD": fold_scores.std(),
            "Fold Scores": fold_scores,
        })
    return pd.DataFrame(rows)
