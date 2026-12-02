"""Compare epoch results for the standard TM and a one-copy HTM."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


COPY1_TRIAL = (
    Path(__file__).resolve().parent
    / "classification_metrics"
    / "copy1_alt_v2"
    / "optuna_trial_0014.json"
)

TM_RESULTS = """\
#1 Accuracy: 82.20% Training: 219.56s Testing: 5.14s
#2 Accuracy: 83.48% Training: 199.93s Testing: 5.06s
#3 Accuracy: 84.51% Training: 194.07s Testing: 5.24s
#4 Accuracy: 84.71% Training: 191.01s Testing: 4.93s
#5 Accuracy: 85.25% Training: 187.46s Testing: 5.02s
#6 Accuracy: 85.64% Training: 187.11s Testing: 4.94s
#7 Accuracy: 85.94% Training: 177.90s Testing: 5.36s
#8 Accuracy: 86.27% Training: 179.38s Testing: 5.06s
#9 Accuracy: 85.45% Training: 177.23s Testing: 4.88s
#10 Accuracy: 86.81% Training: 176.77s Testing: 5.10s
"""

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


def load_copy1_trial() -> list[EpochResult]:
    trial = json.loads(COPY1_TRIAL.read_text(encoding="utf-8"))
    return [
        EpochResult(row["epoch"], row["validation_accuracy_percent"])
        for row in trial["epochs"]
    ]


def summarize(results: list[EpochResult]) -> tuple[str, ...]:
    scores = [row.accuracy_pct for row in results]
    times = []
    for field in ("training_seconds", "evaluation_seconds"):
        values = [getattr(row, field) for row in results]
        times.append("Unavailable" if None in values else f"{mean(values):.2f} s")
    return (
        f"{scores[-1]:.2f}%",
        f"{mean(scores):.2f}%",
        f"{max(scores):.2f}%",
        *times,
    )

def plot_accuracy(
    path: Path,
    htm: list[EpochResult],
    tm: list[EpochResult],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    for label, results, color, marker in (
        (f"One-copy HTM", htm, "#087F8C", "o"),
        (f"Standard TM", tm, "#A36114", "s"),
    ):
        ax.plot(
            [row.epoch for row in results],
            [row.accuracy_pct for row in results],
            label=label,
            color=color,
            marker=marker,
            linewidth=1.8,
        )

    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title="One-copy HTM and standard TM")
    ax.set_xticks([row.epoch for row in htm])
    ax.grid(axis="y", color="#DDE4EA")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_timing(
    path: Path,
    tm: list[EpochResult],
    htm: list[EpochResult] | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 2, figsize=(8.5, 3.7), layout="constrained", sharex=True
    )
    fig.suptitle("Runtime per epoch" if htm else "Standard TM runtime per epoch")
    series = [("Standard TM", tm, "#A36114", "s")]
    if htm:
        series.append(("One-copy HTM", htm, "#087F8C", "o"))

    panels = (
        ("Training", "training_seconds"),
        ("Evaluation", "evaluation_seconds"),
    )
    for axis, (title, field) in zip(axes, panels):
        for label, results, color, marker in series:
            axis.plot(
                [row.epoch for row in results],
                [getattr(row, field) for row in results],
                label=label,
                color=color,
                marker=marker,
                linewidth=1.8,
            )
        axis.set(xlabel="Epoch", ylabel="Time (s)", title=title)
        axis.set_xticks([row.epoch for row in tm])
        axis.grid(axis="y", color="#DDE4EA")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    if htm:
        axes[0].legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tm-log", type=Path, help="Use a TM run log instead of the supplied results"
    )
    parser.add_argument(
        "--tm-split", choices=("validation", "test"), help="Evaluation split of the TM run"
    )
    parser.add_argument(
        "--htm-log", type=Path, help="Use a one-copy HTM run log instead of trial 14"
    )
    parser.add_argument(
        "--htm-split", choices=("validation", "test"), help="Evaluation split of --htm-log"
    )
    parser.add_argument(
        "--plot", type=Path, metavar="PATH", help="Save an epoch accuracy figure"
    )
    parser.add_argument(
        "--timing-plot", type=Path, metavar="PATH",
        help="Save training and evaluation time by epoch",
    )
    args = parser.parse_args(argv)

    if bool(args.htm_log) != bool(args.htm_split):
        parser.error("--htm-log and --htm-split must be supplied together")

    try:
        tm_text = args.tm_log.read_text(encoding="utf-8") if args.tm_log else TM_RESULTS
        tm = parse_run_log(tm_text)
        htm = (
            parse_run_log(args.htm_log.read_text(encoding="utf-8"))
            if args.htm_log
            else load_copy1_trial()
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if [row.epoch for row in htm] != [row.epoch for row in tm]:
        parser.error("The two runs must have the same epochs.")

    print(f"One-copy HTM vs. standard TM")

    print(f"\n{'Epoch':>5}  {'HTM accuracy':>12}  {'TM accuracy':>12}")
    for htm_epoch, tm_epoch in zip(htm, tm):
        print(
            f"{htm_epoch.epoch:>5}  {htm_epoch.accuracy_pct:>11.2f}%  "
            f"{tm_epoch.accuracy_pct:>11.2f}%"
        )

    print(f"\n{'Metric':<23}  {'One-copy HTM':>13}  {'Standard TM':>13}")
    metrics = (
        "Final-epoch accuracy",
        "Mean epoch accuracy",
        "Peak epoch accuracy",
        "Mean training time",
        "Mean evaluation time",
    )
    for metric, htm_value, tm_value in zip(metrics, summarize(htm), summarize(tm)):
        print(f"{metric:<23}  {htm_value:>13}  {tm_value:>13}")

    if args.plot:
        plot_accuracy(args.plot, htm, tm)
        print(f"\nSaved {args.plot.resolve()}")
    if args.timing_plot:
        plot_timing(args.timing_plot, tm, htm if args.htm_log else None)
        print(f"\nSaved {args.timing_plot.resolve()}")


if __name__ == "__main__":
    main()