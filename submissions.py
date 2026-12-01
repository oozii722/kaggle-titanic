"""CSV output for Titanic competition submissions."""

import pandas as pd

from config import Config


def save_submission(test_ids, predictions, filename):
    """Write passenger IDs and predictions to a submission CSV."""
    submission = pd.DataFrame({
        Config.PASSENGER_ID_COLUMN: test_ids,
        Config.TARGET_COLUMN: predictions,
    })
    submission_dir = Config.PROJECT_ROOT / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    submission_path = submission_dir / filename
    submission.to_csv(submission_path, index=False)
    return submission, submission_path
