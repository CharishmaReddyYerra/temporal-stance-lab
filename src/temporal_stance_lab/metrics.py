from collections import Counter
from math import sqrt


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute macro F1 for string labels without external dependencies."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true and y_pred cannot be empty")

    labels = sorted(set(y_true) | set(y_pred))
    scores = []

    for label in labels:
        tp = sum(true == label and pred == label for true, pred in zip(y_true, y_pred))
        fp = sum(true != label and pred == label for true, pred in zip(y_true, y_pred))
        fn = sum(true == label and pred != label for true, pred in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    return sum(scores) / len(scores)


def bootstrap_metric_ci(
    y_true: list[str],
    y_pred: list[str],
    *,
    metric=macro_f1,
    n_resamples: int = 500,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Return metric estimate with an approximate 95% bootstrap confidence interval."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true and y_pred cannot be empty")
    if n_resamples < 30:
        raise ValueError("n_resamples should be at least 30")

    # Tiny deterministic linear congruential generator keeps this dependency-free.
    state = seed

    def randint(limit: int) -> int:
        nonlocal state
        state = (1103515245 * state + 12345) % (2**31)
        return state % limit

    scores = []
    n = len(y_true)
    for _ in range(n_resamples):
        indices = [randint(n) for _ in range(n)]
        sample_true = [y_true[i] for i in indices]
        sample_pred = [y_pred[i] for i in indices]
        scores.append(metric(sample_true, sample_pred))

    scores.sort()
    lower = scores[int(0.025 * n_resamples)]
    upper = scores[min(n_resamples - 1, int(0.975 * n_resamples))]
    return metric(y_true, y_pred), lower, upper


def label_distribution(labels: list[str]) -> dict[str, int]:
    if not labels:
        raise ValueError("labels cannot be empty")
    return dict(Counter(labels))

