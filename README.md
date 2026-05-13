# Temporal Stance Lab

Classify how opinions shift over time in noisy, code-mixed discourse using retrieval, weak supervision, and uncertainty-aware evaluation.

## Why This Project Exists

Social and political language changes over time. A model that treats every post as independent can miss drift, sarcasm, topic changes, and label noise. This project is designed as a research-style NLP system that tracks stance trajectories while making uncertainty visible.

## Demo

- Static report: `docs/index.html`
- Metrics artifact: `artifacts/report_metrics.json`
- Next app target: Streamlit dashboard for stance slices and retrieval evidence

## Dataset Plan

The public baseline uses the SemEval-2016 Task 6 stance detection training data from a public GitHub mirror. The dataset includes tweet text, target, and stance label. It does not include timestamps, so the current report uses row-order chunks as a temporal-readiness proxy and documents that limitation explicitly.

## Method

The project will compare three levels of modeling:

1. Statistical baseline with TF-IDF and logistic regression.
2. Transformer classifier with temporal splits.
3. Retrieval-filtered or weakly supervised model with silver labels.

The evaluation will prioritize temporal generalization, calibration, and robustness to label noise rather than only reporting a single accuracy score.

## Architecture

```text
raw text -> cleaning -> temporal split -> baseline -> retrieval/silver labels -> model -> calibrated evaluation -> dashboard
```

## Statistical Evaluation

- Macro F1 with bootstrap confidence intervals
- Expected calibration error
- Reliability diagram
- Ablation: baseline vs transformer vs retrieval-assisted model
- Label-noise sensitivity analysis

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_report.py
pytest
```

## Current Status

Baseline report builder created. It downloads the public SemEval stance dataset, audits target and stance distributions, computes a majority-class macro F1 baseline, and writes a GitHub Pages-ready report.

## Limitations

This project should not claim real-world stance understanding without careful dataset documentation, annotation review, and bias analysis. Any LLM-generated silver labels must be treated as noisy supervision, not ground truth.
