from temporal_stance_lab.metrics import bootstrap_metric_ci, label_distribution, macro_f1


def test_macro_f1_perfect_predictions():
    assert macro_f1(["pro", "anti", "neutral"], ["pro", "anti", "neutral"]) == 1.0


def test_macro_f1_handles_missing_predicted_class():
    score = macro_f1(["pro", "anti", "anti"], ["pro", "pro", "pro"])
    assert 0.0 < score < 1.0


def test_bootstrap_metric_ci_contains_estimate():
    estimate, lower, upper = bootstrap_metric_ci(
        ["pro", "anti", "neutral", "pro"],
        ["pro", "anti", "pro", "pro"],
        n_resamples=100,
    )
    assert lower <= estimate <= upper


def test_label_distribution_counts_labels():
    assert label_distribution(["pro", "pro", "anti"]) == {"pro": 2, "anti": 1}

