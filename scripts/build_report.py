from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from temporal_stance_lab.metrics import bootstrap_metric_ci, macro_f1


DATA_URL = "https://raw.githubusercontent.com/emsrc/SemEval2016_T6_Stance_Detection/master/semeval2016-task6-trainingdata-utf-8.txt"
DATA_PATH = ROOT / "data" / "raw" / "semeval2016_task6_train.tsv"
ARTIFACT_PATH = ROOT / "artifacts" / "report_metrics.json"
DOCS_PATH = ROOT / "docs" / "index.html"


def download_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        try:
            urlretrieve(DATA_URL, DATA_PATH)
        except URLError:
            subprocess.run(["curl", "-L", "--fail", DATA_URL, "-o", str(DATA_PATH)], check=True)


def load_rows() -> list[dict[str, str]]:
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def chunk_distribution(rows: list[dict[str, str]], chunks: int = 4) -> list[dict[str, object]]:
    size = max(1, len(rows) // chunks)
    output = []
    for index in range(chunks):
        start = index * size
        end = len(rows) if index == chunks - 1 else (index + 1) * size
        slice_rows = rows[start:end]
        output.append(
            {
                "chunk": index + 1,
                "rows": len(slice_rows),
                "stance_distribution": dict(Counter(row["Stance"] for row in slice_rows)),
            }
        )
    return output


def target_table(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        grouped[row["Target"]][row["Stance"]] += 1
    return [
        {"target": target, "total": sum(counts.values()), **dict(counts)}
        for target, counts in sorted(grouped.items())
    ]


def majority_predictions(rows: list[dict[str, str]]) -> list[str]:
    majority = Counter(row["Stance"] for row in rows).most_common(1)[0][0]
    return [majority for _ in rows]


def html_table(records: list[dict[str, object]]) -> str:
    keys = sorted({key for record in records for key in record})
    header = "".join(f"<th>{escape(key)}</th>" for key in keys)
    body = []
    for record in records:
        body.append("<tr>" + "".join(f"<td>{escape(str(record.get(key, '')))}</td>" for key in keys) + "</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(rows: list[dict[str, str]]) -> None:
    labels = [row["Stance"] for row in rows]
    predictions = majority_predictions(rows)
    estimate, lower, upper = bootstrap_metric_ci(labels, predictions, n_resamples=250)
    metrics = {
        "dataset_url": DATA_URL,
        "rows": len(rows),
        "targets": len(set(row["Target"] for row in rows)),
        "stance_distribution": dict(Counter(labels)),
        "majority_macro_f1": round(estimate, 4),
        "majority_macro_f1_ci95": [round(lower, 4), round(upper, 4)],
        "mean_tweet_length": round(sum(len(row["Tweet"]) for row in rows) / len(rows), 2),
        "temporal_proxy_chunks": chunk_distribution(rows),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    target_records = target_table(rows)
    chunk_records = [
        {
            "chunk": item["chunk"],
            "rows": item["rows"],
            **item["stance_distribution"],
        }
        for item in metrics["temporal_proxy_chunks"]
    ]
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Temporal Stance Lab</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; margin: 0; color: #18212f; background: #f7f9fc; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 48px 20px; }}
    h1 {{ font-size: 42px; margin-bottom: 8px; }}
    .lede {{ font-size: 18px; line-height: 1.55; color: #405066; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 28px 0; }}
    .metric {{ background: white; border: 1px solid #dfe6ef; border-radius: 8px; padding: 18px; }}
    .metric strong {{ display: block; font-size: 28px; color: #0f766e; }}
    table {{ width: 100%; border-collapse: collapse; background: white; margin: 20px 0 32px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e6ebf2; font-size: 14px; }}
    th {{ background: #edf4f7; }}
    code {{ background: #e9eef5; padding: 2px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
<main>
  <h1>Temporal Stance Lab</h1>
  <p class="lede">A stance-detection baseline built on the public SemEval-2016 Task 6 dataset. The first report audits class balance, target balance, and majority-class performance before adding richer temporal and retrieval-assisted models.</p>
  <section class="grid">
    <div class="metric"><span>Rows</span><strong>{metrics["rows"]}</strong></div>
    <div class="metric"><span>Targets</span><strong>{metrics["targets"]}</strong></div>
    <div class="metric"><span>Majority macro F1</span><strong>{metrics["majority_macro_f1"]}</strong></div>
    <div class="metric"><span>95% CI</span><strong>{metrics["majority_macro_f1_ci95"][0]}-{metrics["majority_macro_f1_ci95"][1]}</strong></div>
  </section>
  <h2>Target and Stance Distribution</h2>
  {html_table(target_records)}
  <h2>Sequential Chunk Audit</h2>
  <p>The source file has no timestamp. These chunks are a temporal-readiness diagnostic, not a claim about real chronology.</p>
  {html_table(chunk_records)}
  <h2>Next Modeling Step</h2>
  <p>Add TF-IDF logistic regression and compare it with retrieval-assisted filtering and silver labels. The acceptance bar is improvement over the majority baseline with confidence intervals and calibration diagnostics.</p>
</main>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    download_dataset()
    rows = load_rows()
    write_report(rows)
    print(f"Wrote {DOCS_PATH}")


if __name__ == "__main__":
    main()
