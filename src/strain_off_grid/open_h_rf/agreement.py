"""Agreement between estimates and a reference."""

import numpy as np


def agreement(estimate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Bias, errors and correlation of an estimate, ignoring missing values.

    The root mean square of the reference is the error of always predicting zero.
    """
    estimate, reference = np.asarray(estimate, float), np.asarray(reference, float)
    is_valid = np.isfinite(estimate) & np.isfinite(reference)
    estimate, reference = estimate[is_valid], reference[is_valid]
    error = estimate - reference
    return {
        "n": int(is_valid.sum()),
        "bias": float(np.mean(error)),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "root_mean_square_error": float(np.sqrt(np.mean(error**2))),
        "root_mean_square_reference": float(np.sqrt(np.mean(reference**2))),
        "correlation": float(np.corrcoef(estimate, reference)[0, 1]),
    }
