import numpy as np
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    classification_report, mean_absolute_error
)

LABELS = [0, 1, 2, 3, 4]

def adjacent_error_rate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    wrong = y_true != y_pred
    if not wrong.any():
        return 0.0
    return float((np.abs(y_true[wrong] - y_pred[wrong]) == 1).mean())

def evaluate_predictions(y_true, y_pred, labels=LABELS, verbose=True):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    result = {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "mean_absolute_ordinal_error": float(mean_absolute_error(y_true, y_pred)),
        "adjacent_error_rate_among_errors": adjacent_error_rate(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if verbose:
        for key, value in result.items():
            print(f"{key}:")
            print(value)
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    return result

def random_baseline(y_true, seed=42, labels=LABELS):
    rng = np.random.default_rng(seed)
    pred = rng.choice(labels, size=len(y_true))
    return pred

def majority_baseline(y_train, n_predictions):
    values, counts = np.unique(np.asarray(y_train), return_counts=True)
    majority_label = int(values[np.argmax(counts)])
    return np.full(n_predictions, majority_label, dtype=int)
