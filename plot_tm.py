"""Standalone plots, tables and analysis for TM and one-copy HTM.

Saved logs: python report_tm_copy1.py
Experiments: python report_tm_copy1.py --experiment-dir experiments/paired
Your supplied TM log and HTM copy-1 normal test run are embedded for the default plots.
Only NumPy and Matplotlib are required beyond the Python standard library.

Run from any directory with Python, NumPy and Matplotlib installed. Compile
the generated report.tex from its output directory, or input tables.tex and
figures.tex into a document with booktabs, graphicx and the output graphic path.
Experiment analysis writes its plots and tables to EXPERIMENT/analysis.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
# Original pasted TM log and supplied one-copy HTM normal test run.
TM_LOG = """Downloading dataset...
Producing bit representation...
Selecting features...

Accuracy over 10 epochs:

#1 Accuracy: 81.22% Training: 89.46s Testing: 3.67s
              precision    recall  f1-score   support

    negative     0.7948    0.8415    0.8175     12500
    positive     0.8316    0.7828    0.8065     12500

    accuracy                         0.8122     25000
   macro avg     0.8132    0.8122    0.8120     25000
weighted avg     0.8132    0.8122    0.8120     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        10519      1981
positive         2715      9785
#2 Accuracy: 82.20% Training: 88.35s Testing: 3.61s
              precision    recall  f1-score   support

    negative     0.7985    0.8613    0.8287     12500
    positive     0.8495    0.7827    0.8147     12500

    accuracy                         0.8220     25000
   macro avg     0.8240    0.8220    0.8217     25000
weighted avg     0.8240    0.8220    0.8217     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        10766      1734
positive         2716      9784
#3 Accuracy: 82.54% Training: 88.58s Testing: 3.61s
              precision    recall  f1-score   support

    negative     0.8152    0.8415    0.8281     12500
    positive     0.8362    0.8092    0.8225     12500

    accuracy                         0.8254     25000
   macro avg     0.8257    0.8254    0.8253     25000
weighted avg     0.8257    0.8254    0.8253     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        10519      1981
positive         2385     10115
#4 Accuracy: 83.26% Training: 87.35s Testing: 3.67s
              precision    recall  f1-score   support

    negative     0.8115    0.8665    0.8381     12500
    positive     0.8568    0.7987    0.8267     12500

    accuracy                         0.8326     25000
   macro avg     0.8341    0.8326    0.8324     25000
weighted avg     0.8341    0.8326    0.8324     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        10831      1669
positive         2516      9984
#5 Accuracy: 84.01% Training: 87.41s Testing: 3.62s
              precision    recall  f1-score   support

    negative     0.8237    0.8655    0.8441     12500
    positive     0.8583    0.8147    0.8360     12500

    accuracy                         0.8401     25000
   macro avg     0.8410    0.8401    0.8400     25000
weighted avg     0.8410    0.8401    0.8400     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        10819      1681
positive         2316     10184
#6 Accuracy: 83.79% Training: 86.88s Testing: 3.61s
              precision    recall  f1-score   support

    negative     0.8067    0.8887    0.8457     12500
    positive     0.8761    0.7870    0.8292     12500

    accuracy                         0.8379     25000
   macro avg     0.8414    0.8379    0.8375     25000
weighted avg     0.8414    0.8379    0.8375     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        11109      1391
positive         2662      9838
#7 Accuracy: 84.03% Training: 86.66s Testing: 3.67s
              precision    recall  f1-score   support

    negative     0.8030    0.9019    0.8496     12500
    positive     0.8881    0.7787    0.8298     12500

    accuracy                         0.8403     25000
   macro avg     0.8456    0.8403    0.8397     25000
weighted avg     0.8456    0.8403    0.8397     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        11274      1226
positive         2766      9734
#8 Accuracy: 84.26% Training: 86.24s Testing: 3.61s
              precision    recall  f1-score   support

    negative     0.8075    0.8998    0.8512     12500
    positive     0.8869    0.7854    0.8331     12500

    accuracy                         0.8426     25000
   macro avg     0.8472    0.8426    0.8421     25000
weighted avg     0.8472    0.8426    0.8421     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        11248      1252
positive         2682      9818
#9 Accuracy: 84.11% Training: 86.21s Testing: 3.62s
              precision    recall  f1-score   support

    negative     0.8014    0.9070    0.8509     12500
    positive     0.8929    0.7752    0.8299     12500

    accuracy                         0.8411     25000
   macro avg     0.8472    0.8411    0.8404     25000
weighted avg     0.8472    0.8411    0.8404     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        11338      1162
positive         2810      9690
#10 Accuracy: 84.80% Training: 85.91s Testing: 3.64s
              precision    recall  f1-score   support

    negative     0.8214    0.8894    0.8540     12500
    positive     0.8794    0.8066    0.8414     12500

    accuracy                         0.8480     25000
   macro avg     0.8504    0.8480    0.8477     25000
weighted avg     0.8504    0.8480    0.8477     25000

Confusion matrix (rows: actual, columns: predicted)
             negative  positive
negative        11118      1382
positive         2418     10082

"""

HTM_TRIAL_JSON = '''
{
  "mode": "normal",
  "configuration": {
    "T": 138,
    "s": 19.90672706910769,
    "literal_budget": 34,
    "number_of_alternatives": 958,
    "number_of_copies": 1,
    "append_negated": true
  },
  "epochs": [
    {
      "epoch": 1,
      "accuracy_percent": 70.52000000000001,
      "training_seconds": 43.2298641204834,
      "testing_seconds": 9.137772798538208,
      "confusion_matrix": [
        [
          12149,
          351
        ],
        [
          7019,
          5481
        ]
      ]
    },
    {
      "epoch": 2,
      "accuracy_percent": 80.796,
      "training_seconds": 41.77906084060669,
      "testing_seconds": 9.231928825378418,
      "confusion_matrix": [
        [
          11411,
          1089
        ],
        [
          3712,
          8788
        ]
      ]
    },
    {
      "epoch": 3,
      "accuracy_percent": 81.292,
      "training_seconds": 41.72615957260132,
      "testing_seconds": 9.287331581115723,
      "confusion_matrix": [
        [
          11330,
          1170
        ],
        [
          3507,
          8993
        ]
      ]
    },
    {
      "epoch": 4,
      "accuracy_percent": 83.50800000000001,
      "training_seconds": 41.3864848613739,
      "testing_seconds": 9.310671329498291,
      "confusion_matrix": [
        [
          10001,
          2499
        ],
        [
          1624,
          10876
        ]
      ]
    },
    {
      "epoch": 5,
      "accuracy_percent": 83.212,
      "training_seconds": 41.163893699645996,
      "testing_seconds": 9.362711668014526,
      "confusion_matrix": [
        [
          9651,
          2849
        ],
        [
          1348,
          11152
        ]
      ]
    },
    {
      "epoch": 6,
      "accuracy_percent": 81.584,
      "training_seconds": 40.947495460510254,
      "testing_seconds": 9.35124945640564,
      "confusion_matrix": [
        [
          8835,
          3665
        ],
        [
          939,
          11561
        ]
      ]
    },
    {
      "epoch": 7,
      "accuracy_percent": 83.43199999999999,
      "training_seconds": 40.75916337966919,
      "testing_seconds": 9.388385772705078,
      "confusion_matrix": [
        [
          9692,
          2808
        ],
        [
          1334,
          11166
        ]
      ]
    },
    {
      "epoch": 8,
      "accuracy_percent": 81.772,
      "training_seconds": 40.6835720539093,
      "testing_seconds": 9.353681564331055,
      "confusion_matrix": [
        [
          8836,
          3664
        ],
        [
          893,
          11607
        ]
      ]
    },
    {
      "epoch": 9,
      "accuracy_percent": 83.932,
      "training_seconds": 40.59340238571167,
      "testing_seconds": 9.359383821487427,
      "confusion_matrix": [
        [
          9945,
          2555
        ],
        [
          1462,
          11038
        ]
      ]
    },
    {
      "epoch": 10,
      "accuracy_percent": 83.772,
      "training_seconds": 40.45603036880493,
      "testing_seconds": 9.370776891708374,
      "confusion_matrix": [
        [
          10923,
          1577
        ],
        [
          2480,
          10020
        ]
      ]
    }
  ]
}
'''



EPOCH_LINE = re.compile(
    r"^\s*#(\d+)\s+Accuracy:\s+(\d+(?:\.\d+)?)%"
    r"\s+Training:\s+(\d+(?:\.\d+)?)s"
    r"\s+Testing:\s+(\d+(?:\.\d+)?)s",
    re.MULTILINE,
)


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    accuracy_pct: float
    training_seconds: float | None = None
    evaluation_seconds: float | None = None


def parse_run_log(text: str) -> list[EpochResult]:
    results = [
        EpochResult(int(epoch), float(accuracy), float(training), float(evaluation))
        for epoch, accuracy, training, evaluation in EPOCH_LINE.findall(text)
    ]
    if not results:
        raise ValueError("No epoch results found in the run log.")
    if [row.epoch for row in results] != list(range(1, len(results) + 1)):
        raise ValueError("Provide one run with consecutive epochs starting at 1.")
    return results


CLASSES = ("negative", "positive")
COLORS = ("#A36114", "#087F8C")
MATRIX = re.compile(
    r"^negative\s+(\d+)\s+(\d+)\s*\npositive\s+(\d+)\s+(\d+)\s*$",
    re.MULTILINE,
)


def metrics(matrix):
    matrix = np.asarray(matrix)
    if matrix.shape != (2, 2) or np.any(matrix < 0) or np.any(matrix != matrix.astype(int)):
        raise ValueError("Expected a nonnegative integer 2-by-2 confusion matrix.")
    support = matrix.sum(axis=1)
    if np.any(support == 0):
        raise ValueError("Both evaluation classes must have positive support.")
    correct = matrix.diagonal()
    predicted = matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(2), where=predicted != 0)
    recall = correct / support
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(2), where=precision + recall != 0)
    return dict(matrix=matrix, support=support, precision=precision, recall=recall,
                f1=f1, macro_f1=float(f1.mean()), accuracy=float(correct.sum() / matrix.sum()))


def load_results(tm_path=None, htm_path=None):
    text = TM_LOG if tm_path is None else tm_path.read_text(encoding="utf-8")
    epochs = parse_run_log(text)
    headers = list(EPOCH_LINE.finditer(text))
    tm = []
    for index, epoch in enumerate(epochs):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        matches = MATRIX.findall(text[headers[index].end():end])
        if len(matches) != 1:
            raise ValueError(f"Expected one TM confusion matrix at epoch {epoch.epoch}.")
        row = metrics(np.array(matches[0], dtype=int).reshape(2, 2))
        if abs(row["accuracy"] * 100 - epoch.accuracy_pct) > 0.0051:
            raise ValueError(f"TM accuracy disagrees with its matrix at epoch {epoch.epoch}.")
        row.update(epoch=epoch.epoch, training=epoch.training_seconds,
                   evaluation=epoch.evaluation_seconds)
        tm.append(row)
    trial = json.loads(HTM_TRIAL_JSON if htm_path is None else htm_path.read_text(encoding="utf-8"))
    if trial["configuration"]["number_of_copies"] != 1:
        raise ValueError("The HTM input must use one copy.")
    htm = []
    for epoch in trial["epochs"]:
        row = metrics(epoch["confusion_matrix"])
        reported_accuracy = epoch.get("accuracy_percent", epoch.get("validation_accuracy_percent"))
        if reported_accuracy is None or abs(row["accuracy"] * 100 - reported_accuracy) > 0.0051:
            raise ValueError("HTM accuracy disagrees with its confusion matrix.")
        row["epoch"] = epoch["epoch"]
        row["training"] = epoch.get("training_seconds")
        row["evaluation"] = epoch.get("testing_seconds")
        for field in ("training", "evaluation"):
            if row[field] is not None and (not np.isfinite(row[field]) or row[field] < 0):
                raise ValueError("HTM timing values must be finite and nonnegative.")
        htm.append(row)
    if [r["epoch"] for r in tm] != [r["epoch"] for r in htm]:
        raise ValueError("TM and HTM must contain the same consecutive epochs.")
    for rows in (tm, htm):
        if any(not np.array_equal(r["support"], rows[0]["support"]) for r in rows):
            raise ValueError("Evaluation class support must be constant across epochs.")
    return tm, htm, trial


def htm_split(trial):
    split = trial.get("split", {"normal": "test", "optuna": "validation"}.get(trial.get("mode"), "unconfirmed"))
    if split not in ("test", "validation", "unconfirmed"):
        raise ValueError("HTM split must be test, validation or unconfirmed.")
    return split


def save_figure(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def plots(tm, htm, output, labels):
    labels = tuple(label.removesuffix(" (test)") for label in labels)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    epochs = [r["epoch"] for r in tm]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for rows, label, color in zip((tm, htm), labels, COLORS):
        for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1")):
            ax.plot(epochs, [r[metric] * 100 for r in rows], "o-", color=color, label=label)
            ax.set(xlabel="Epoch", ylabel=f"{title} (%)", xticks=epochs)
            ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    save_figure(fig, output, "epoch_metrics")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharey=True)
    for index, ax in enumerate(axes):
        for rows, label, color in zip((tm, htm), labels, COLORS):
            ax.plot(epochs, [r["recall"][index] * 100 for r in rows], "o-", color=color, label=label)
        ax.set(title=CLASSES[index].capitalize(), xlabel="Epoch", xticks=epochs)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Recall (%)")
    axes[0].legend(frameon=False, fontsize=9)
    save_figure(fig, output, "class_recall")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for rows, label, ax in zip((tm, htm), labels, axes):
        row = rows[-1]
        fractions = row["matrix"] / row["support"][:, None]
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{row["matrix"][i, j]:,}\n{fractions[i, j]:.2%}',
                        ha="center", va="center", color="white" if fractions[i, j] > 0.55 else "black")
        ax.set(title=label, xlabel="Predicted class", ylabel="Actual class",
               xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES)
    fig.colorbar(im, ax=axes, label="Fraction of actual class", shrink=0.8)
    save_figure(fig, output, "confusion_matrices")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for data, label, color in zip((tm, htm), labels, COLORS):
        for ax, field, title in zip(axes[:2], ("training", "evaluation"), ("Training", "Evaluation")):
            if all(row[field] is not None for row in data):
                ax.plot(epochs, [r[field] for r in data], "o-", color=color, label=label)
            ax.set(title=title, xlabel="Epoch", ylabel="Time (s)", xticks=epochs)
        if all(row["training"] is not None for row in data):
            axes[2].plot(np.cumsum([r["training"] for r in data]),
                         [r["accuracy"] * 100 for r in data], "o-", color=color, label=label)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set(xlabel="Cumulative training time (s)", ylabel="Accuracy (%)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    save_figure(fig, output, "tm_runtime")


def table(headers, rows, caption, label, alignment):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             rf"\begin{{tabular}}{{{alignment}}}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def latex(tm, htm, trial, output, labels):
    final_epoch = tm[-1]["epoch"]
    context = (f"TM uses the {labels[0].split('(')[1].rstrip(')')} split "
               f"({int(tm[-1]['support'].sum()):,} reviews). "
               f"One-copy HTM uses the {labels[1].split('(')[1].rstrip(')')} split "
               f"({int(htm[-1]['support'].sum()):,} reviews). "
               "Results describe the supplied runs on their respective evaluation sets.")
    rows = []
    for a, b in zip(tm, htm):
        rows.append([a["epoch"], f'{100*a["accuracy"]:.2f}', f'{100*b["accuracy"]:.2f}',
                     f'{100*a["macro_f1"]:.2f}', f'{100*b["macro_f1"]:.2f}'])
    tables = table(["Epoch", "TM accuracy", "HTM accuracy", "TM macro F1", "HTM macro F1"],
                   rows, "Epoch metrics in percent. " + context, "tm-copy1-epochs", "rrrrr")
    rows = []
    for model, data in zip(labels, (tm, htm)):
        for i, name in enumerate(CLASSES):
            row = data[-1]
            rows.append([model, name, *[f'{100*row[k][i]:.2f}' for k in ("precision", "recall", "f1")],
                         str(int(row["support"][i]))])
    tables += table(["Model / split", "Class", "Precision", "Recall", "F1", "Support"], rows,
                    f"Classification metrics at epoch {final_epoch}. Scores are percentages, "
                    "computed from the saved confusion matrices. " + context,
                    "tm-copy1-classes", "llrrrr")
    rows = []
    for model, data in zip(labels, (tm, htm)):
        for i, name in enumerate(CLASSES):
            rows.append([model, name, *data[-1]["matrix"][i].tolist()])
    tables += table(["Model / split", "Actual class", "Predicted negative", "Predicted positive"], rows,
                    f"Confusion-matrix counts at epoch {final_epoch}. " + context,
                    "tm-copy1-confusion", "llrr")
    timing_columns = [[row[field] for row in data]
                      for field in ("training", "evaluation") for data in (tm, htm)]
    rows = [[str(epoch)] + ["---" if value is None else f"{value:.2f}" for value in values]
            for epoch, values in zip([row["epoch"] for row in tm], zip(*timing_columns))]
    for label, aggregate in (("Total", sum), ("Mean", np.mean)):
        rows.append([label] + ["---" if None in values else f"{aggregate(values):.2f}"
                               for values in timing_columns])
    runtime_caption = ("Recorded training and evaluation times in seconds. Missing timings are shown as dashes. "
                       "Preprocessing time is excluded. TM and HTM use CPU and CUDA implementations, respectively. "
                       "Hardware equivalence has not been verified.")
    tables += table(["Epoch", "TM train", "HTM train", "TM eval", "HTM eval"], rows,
                    runtime_caption, "tm-copy1-runtime", "lrrrr")
    (output / "tables.tex").write_text(tables, encoding="utf-8")
    figures = []
    for name, caption in (
        ("epoch_metrics", "Accuracy and macro F1 across training epochs. " + context),
        ("class_recall", "Class recall across training epochs. " + context),
        ("confusion_matrices", f"Confusion matrices at epoch {final_epoch}. Cells show counts and row percentages. " + context),
        ("tm_runtime", "Epoch timings and accuracy against cumulative training time. "
         "Cumulative time includes training only. " + runtime_caption),
    ):
        figures.append("\n".join([r"\begin{figure}[htbp]", r"\centering",
                                    rf"\includegraphics[width=\linewidth]{{{name}.pdf}}",
                                    rf"\caption{{{caption}}}", rf"\label{{fig:tm-copy1-{name.replace('_', '-')}}}",
                                    r"\end{figure}"]))
    (output / "figures.tex").write_text("\n\n".join(figures) + "\n", encoding="utf-8")
    document = r"""\documentclass[a4paper,11pt]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{booktabs,graphicx}
\begin{document}
\section*{TM and one-copy HTM results}
""" + context + r"""

The HTM configuration uses $T=""" + str(trial["configuration"]["T"]) + r"""$, $s=""" + str(trial["configuration"]["s"]) + r"""$,
a literal budget of """ + str(trial["configuration"]["literal_budget"]) + " and " + str(trial["configuration"]["number_of_alternatives"]) + r""" OR alternatives.
Metrics are recomputed from confusion-matrix counts to retain precision.
The available data contain one run per model. Repeated-run uncertainty,
paired prediction tests and model-size comparisons require additional measurements.
\input{tables.tex}
\clearpage
\input{figures.tex}
\end{document}
"""
    (output / "report.tex").write_text(document, encoding="utf-8")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


OUTCOMES = ("Both correct", "Only TM correct", "Only HTM correct", "Both wrong")
NEGATION_WORDS = {"no", "not", "never", "neither", "nor", "nothing", "nobody", "nowhere"}


def disagreement(y, tm, htm, *, bootstrap_samples=5000):
    y, tm, htm = (np.asarray(values) for values in (y, tm, htm))
    if y.ndim != 1 or not len(y) or tm.shape != y.shape or htm.shape != y.shape:
        raise ValueError("Predictions and labels must be nonempty aligned vectors.")
    if any(not np.isin(values, [0, 1]).all() for values in (y, tm, htm)):
        raise ValueError("Expected binary labels and predictions.")
    a, b = tm == y, htm == y
    masks = (a & b, a & ~b, ~a & b, ~a & ~b)
    counts = [int(mask.sum()) for mask in masks]
    discordant = counts[1] + counts[2]
    if discordant:
        lower = min(counts[1], counts[2])
        terms = [math.lgamma(discordant + 1) - math.lgamma(k + 1)
                 - math.lgamma(discordant - k + 1) - discordant * math.log(2)
                 for k in range(lower + 1)]
        largest = max(terms)
        p_value = min(1.0, 2 * math.exp(largest) * sum(math.exp(t - largest) for t in terms))
    else:
        p_value = 1.0
    # Resampling paired correctness categories is equivalent to resampling rows.
    draws = np.random.default_rng(42).multinomial(len(y), np.array(counts) / len(y), size=bootstrap_samples)
    bootstrap_gap = 100 * (draws[:, 1] - draws[:, 2]) / len(y)
    return dict(counts=counts, tm_accuracy=float(a.mean()), htm_accuracy=float(b.mean()),
                gap_percentage_points=float(100 * (a.mean() - b.mean())),
                bootstrap_ci95=np.quantile(bootstrap_gap, [0.025, 0.975]).tolist(),
                mcnemar_exact_p=p_value), masks


def load_experiment(directory):
    dataset = json.loads((directory / "dataset.json").read_text())
    experiment = json.loads((directory / "experiment.json").read_text())
    fingerprint = dataset["fingerprint"]
    if fingerprint != experiment["dataset_fingerprint"]:
        raise ValueError("Experiment and dataset fingerprints differ.")
    ids = [review["id"] for review in dataset["reviews"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate review IDs.")
    results = []
    seen = set()
    for path in sorted(directory.glob("*_repeat*.json")):
        run = json.loads(path.read_text())
        if run["dataset_fingerprint"] != fingerprint or run["review_ids"] != ids:
            raise ValueError(f"Evaluation examples or their order differ in {path.name}.")
        predictions = np.asarray(run["predictions"])
        if predictions.shape != (len(ids),) or not np.isin(predictions, [0, 1]).all():
            raise ValueError(f"Invalid predictions in {path.name}.")
        if run["configuration"] not in experiment["configurations"]:
            raise ValueError(f"Unexpected configuration in {path.name}.")
        key = (run["configuration"]["family"], run["configuration"]["size"], run["repeat"])
        if key in seen or run["repeat"] not in range(1, experiment["repeats"] + 1):
            raise ValueError(f"Duplicate or invalid run in {path.name}.")
        seen.add(key)
        if len(run["epochs"]) != experiment["epochs"]:
            raise ValueError(f"Incomplete epochs in {path.name}.")
        labels = np.array([review["label"] for review in dataset["reviews"]])
        if not np.isclose(np.mean(predictions == labels), run["epochs"][-1]["accuracy"]):
            raise ValueError(f"Final accuracy disagrees with predictions in {path.name}.")
        results.append(run)
    if not results:
        raise ValueError("No completed training runs found.")
    return dataset, experiment, results


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def analyze(directory):
    directory = Path(directory)
    dataset, experiment, results = load_experiment(directory)
    output = directory / "analysis"
    output.mkdir(exist_ok=True)
    reviews = dataset["reviews"]
    y = np.array([review["label"] for review in reviews])
    lengths = np.array([review["length"] for review in reviews])
    median_length = float(np.median(lengths))
    has_negation = np.array([
        any(token in NEGATION_WORDS or token.endswith("n't") for token in review["text"].lower().split())
        for review in reviews
    ])
    subsets = {"All reviews": np.ones(len(y), dtype=bool),
               "Negative": y == 0, "Positive": y == 1,
               "Length at or below median": lengths <= median_length,
               "Length above median": lengths > median_length,
               "Negation cue present": has_negation, "No negation cue": ~has_negation}
    groups = defaultdict(dict)
    for run in results:
        groups[(run["configuration"]["size"], run["repeat"])][run["configuration"]["family"]] = run
    paired_summary, disagreement_rows, subset_rows, review_rows = [], [], [], []
    for (size, repeat), pair in sorted(groups.items()):
        if set(pair) != {"tm", "htm"}:
            continue
        tm, htm = np.array(pair["tm"]["predictions"]), np.array(pair["htm"]["predictions"])
        summary, masks = disagreement(y, tm, htm)
        summary.update(size=size, repeat=repeat)
        paired_summary.append(summary)
        low, high = summary["bootstrap_ci95"]
        disagreement_rows.append([size, repeat, *summary["counts"],
                                  f'{summary["gap_percentage_points"]:.2f}',
                                  f'[{low:.2f}, {high:.2f}]', f'{summary["mcnemar_exact_p"]:.4g}'])
        pair_subgroups = []
        for name, mask in subsets.items():
            if mask.any():
                row = [size, repeat, name, int(mask.sum()),
                       f'{100*np.mean(tm[mask] == y[mask]):.2f}',
                       f'{100*np.mean(htm[mask] == y[mask]):.2f}']
                subset_rows.append(row)
                pair_subgroups.append(row)
        for i, review in enumerate(reviews):
            group = next(name for name, mask in zip(OUTCOMES, masks) if mask[i])
            review_rows.append([size, repeat, review["id"], int(y[i]), int(tm[i]), int(htm[i]),
                                group, review["length"], bool(has_negation[i]), review["text"], "", ""])
        fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
        bars = ax.bar(OUTCOMES, summary["counts"], color=["#879BA8", "#A36114", "#087F8C", "#B65757"])
        ax.bar_label(bars, padding=3)
        ax.set(ylabel="Reviews", title=f'{dataset["split"].capitalize()} · size setting {size} · repeat {repeat}')
        ax.margins(y=0.15)
        save_figure(fig, output, f"disagreements_{size}_repeat{repeat}")
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        positions = np.arange(len(pair_subgroups))
        ax.barh(positions - 0.18, [float(row[4]) for row in pair_subgroups],
                height=0.35, label="TM", color="#A36114")
        ax.barh(positions + 0.18, [float(row[5]) for row in pair_subgroups],
                height=0.35, label="HTM copy 1", color="#087F8C")
        ax.set(yticks=positions, yticklabels=[f"{row[2]} (n={row[3]})" for row in pair_subgroups],
               xlabel="Accuracy (%)", xlim=(0, 100),
               title=f'{dataset["split"].capitalize()} · size setting {size} · repeat {repeat}')
        ax.invert_yaxis()
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        save_figure(fig, output, f"subgroups_{size}_repeat{repeat}")

    write_json(output / "paired_statistics.json", paired_summary)
    write_csv(output / "subgroup_accuracy.csv", ["size", "repeat", "subgroup", "reviews", "tm_accuracy_pct", "htm_accuracy_pct"], subset_rows)
    headers = ["size", "repeat", "review_id", "true_label", "tm_prediction", "htm_prediction",
               "outcome", "token_length", "negation_cue", "decoded_review", "mixed_sentiment", "notes"]
    write_csv(output / "review_predictions.csv", headers, review_rows)
    # Deterministic review sample for manual coding of mixed sentiment and errors.
    sample_groups = defaultdict(list)
    for row in review_rows:
        if row[6] in ("Only TM correct", "Only HTM correct"):
            sample_groups[(row[0], row[1], row[6])].append(row)
    rng = np.random.default_rng(42)
    samples = []
    for rows in sample_groups.values():
        samples.extend(rows[i] for i in rng.choice(len(rows), min(10, len(rows)), replace=False))
    write_csv(output / "review_samples.csv", headers, samples)

    capacity = defaultdict(list)
    for run in results:
        config = run["configuration"]
        capacity[(config["family"], config["size"])].append(run)
    capacity_rows = []
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for family, color in (("tm", "#A36114"), ("htm", "#087F8C")):
        x, means, deviations = [], [], []
        for (model, size), runs in sorted(capacity.items()):
            if model != family:
                continue
            state_sizes = {run["automaton_state_bytes"] for run in runs}
            if len(state_sizes) != 1 or min(state_sizes) <= 0:
                raise ValueError("State size must be positive and constant for a configuration.")
            mib = state_sizes.pop() / 2**20
            accuracy = [100 * run["epochs"][-1]["accuracy"] for run in runs]
            mean = float(np.mean(accuracy))
            std = float(np.std(accuracy, ddof=1)) if len(runs) > 1 else 0.0
            capacity_rows.append([family.upper(), size, len(runs), f"{mib:.3f}", f"{mean:.2f}",
                                  f"{std:.2f}" if len(runs) > 1 else "---"])
            x.append(mib)
            means.append(mean)
            deviations.append(std)
        ax.errorbar(x, means, yerr=deviations, fmt="o-", capsize=4, color=color, label=family.upper())
    ax.set(xlabel="Packed automaton state (MiB)", ylabel="Final-epoch accuracy (%)",
           title=f'{dataset["split"].capitalize()} accuracy and automaton storage')
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save_figure(fig, output, "capacity_accuracy")
    write_csv(output / "capacity.csv", ["model", "size_setting", "runs", "automaton_MiB", "accuracy_mean_pct", "accuracy_sd_pp"], capacity_rows)
    tables = table(["Model", "Size", "Runs", "TA state (MiB)", "Accuracy", "SD"], capacity_rows,
                   "Final-epoch accuracy in percent and standard deviation across completed runs. "
                   "Size is clauses per class for TM and OR alternatives for one-copy HTM. "
                   "TA storage includes packed state padding and excludes weights and runtime buffers.",
                   "matched-capacity", "lrrrrr")
    # Two compact tables keep the LaTeX within a normal page width.
    if disagreement_rows:
        tables += table(["Size", "Run", "Both correct", "TM only", "HTM only", "Both wrong"],
                        [row[:6] for row in disagreement_rows],
                        "Paired correctness counts on identical evaluation reviews.",
                        "matched-disagreements", "rrrrrr")
        tables += table(["Size", "Run", "TM minus HTM (pp)", "95\\% CI (pp)", "$p$"],
                        [row[:2] + row[6:] for row in disagreement_rows],
                        "Paired bootstrap confidence intervals conditional on each fitted model pair. "
                        "Exact two-sided McNemar tests are exploratory and unadjusted for multiple comparisons.",
                        "matched-statistics", "rrrrr")
    (output / "tables.tex").write_text(tables, encoding="utf-8")
    expected = experiment["repeats"] * len(experiment["configurations"])
    write_json(output / "analysis_status.json", dict(
        completed_runs=len(results), expected_runs=expected, paired_comparisons=len(paired_summary),
        complete=len(results) == expected, length_threshold=median_length,
        interpretation="Capacity mode holds T, s and literal limits fixed. Backend and feedback differences remain.",
        reviews="Decoded IMDB vocabulary-limited text. Negation is a lexical cue. Mixed sentiment requires manual annotation.",
    ))
    print(f"Analysed {len(results)}/{expected} runs; saved plots, tables and review samples to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tm-log", type=Path, help="Override the embedded TM log with a file")
    parser.add_argument("--htm-json", type=Path, help="Override the embedded HTM normal test run with a file")
    parser.add_argument("--htm-split", choices=("test", "validation", "unconfirmed"),
                        help="Override the split inferred from the HTM run mode")
    parser.add_argument("--tm-split", choices=("test", "validation", "unconfirmed"), default="test",
                        help="Default test follows the supplied TM script and 25,000-review log")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "plots/tm_copy1_report")
    parser.add_argument("--experiment-dir", type=Path,
                        help="Generate disagreement and capacity plots from completed experiment runs")
    args = parser.parse_args(argv)
    if args.experiment_dir is not None:
        analyze(args.experiment_dir)
        return
    try:
        tm, htm, trial = load_results(args.tm_log, args.htm_json)
        split = args.htm_split or htm_split(trial)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = (f"TM ({args.tm_split})", f"HTM copy 1 ({split})")
    plots(tm, htm, args.output_dir, labels)
    latex(tm, htm, trial, args.output_dir, labels)
    print(f"Saved four PDF/PNG figures and three LaTeX files to {args.output_dir.resolve()}")
    print(f"Final accuracy: TM {tm[-1]['accuracy']:.4%}, HTM {htm[-1]['accuracy']:.4%}")


if __name__ == "__main__":
    main()
