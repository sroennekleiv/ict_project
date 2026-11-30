"""Plot the Copy 2 single-parameter refinement results."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter


ROOT = Path(__file__).resolve().parent

TRIAL_PATTERN = re.compile(
    r"Trial (?P<trial>\d+) finished with value: (?P<accuracy>\S+) "
    r"and parameters: (?P<parameters>\{[^\n]*?\})\."
)

SEARCHES = (
    {
        "parameter": "T",
        "label": r"Voting threshold $T$",
        "scale": "log",
        "color": "#087F8C",
        "log": "optuna_copy1_T.log",
    },
    {
        "parameter": "s",
        "label": r"Specificity $s$",
        "scale": "log",
        "color": "#8055A2",
        "log": "optuna_copy1_s.log",
    },
    {
        "parameter": "literal_budget",
        "label": "Literal budget",
        "scale": "linear",
        "color": "#A36114",
        "log": "optuna_copy1_literalbudget.log",
    },
    {
        "parameter": "number_of_alternatives",
        "label": "OR alternatives",
        "scale": "log",
        "color": "#AC4E63",
        "log": "optuna_copy1_alt.log",
    },
)


def read_single_parameter_trials(
    log_path: Path,
    parameter: str,
) -> list[dict]:
    """Read one dedicated single-parameter Optuna experiment."""

    text = log_path.read_text(encoding="utf-8")
    trials = []

    for match in TRIAL_PATTERN.finditer(text):
        parameters = ast.literal_eval(match["parameters"])

        if parameter not in parameters:
            raise ValueError(
                f"Trial {match['trial']} in {log_path.name} "
                f"does not contain {parameter!r}."
            )

        trials.append(
            {
                "trial": int(match["trial"]),
                "value": parameters[parameter],
                "accuracy": round(float(match["accuracy"]), 2),
            }
        )

    if not trials:
        raise ValueError(
            f"No completed trials found in {log_path}"
        )

    trials.sort(key=lambda trial: trial["trial"])
    return trials


def style_axis(axis) -> None:
    axis.set_axisbelow(True)
    axis.grid(color="#DDE4EA", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9BA9B5")


def plot_single_parameter_results(
    log_dir: Path,
    output_dir: Path,
) -> None:
    """Plot only the dedicated single-parameter experiments."""

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(8.8, 6.2),
        sharey=True,
        layout="constrained",
    )

    figure.suptitle(
        "number-of-copies=1: Single-Parameter Refinement",
        fontweight="semibold",
    )
    figure.supylabel(
        "Final-epoch validation accuracy (%)"
    )

    for axis, search in zip(axes.flat, SEARCHES):
        trials = read_single_parameter_trials(
            log_dir / search["log"],
            search["parameter"],
        )

        values = [
            trial["value"]
            for trial in trials
        ]
        accuracies = [
            trial["accuracy"]
            for trial in trials
        ]

        best_trial = max(
            trials,
            key=lambda trial: trial["accuracy"],
        )

        axis.scatter(
            values,
            accuracies,
            color=search["color"],
            alpha=0.68,
            edgecolor="white",
            linewidth=0.5,
            s=42,
        )

        axis.scatter(
            best_trial["value"],
            best_trial["accuracy"],
            marker="D",
            color=search["color"],
            edgecolor="white",
            linewidth=0.8,
            s=75,
            zorder=3,
        )

        if search["scale"] == "log":
            axis.set_xscale("log")
            axis.xaxis.set_major_locator(
                LogLocator(subs=(1, 2, 5))
            )
            axis.xaxis.set_major_formatter(
                ScalarFormatter()
            )
            axis.xaxis.set_minor_locator(
                NullLocator()
            )

        best_value = best_trial["value"]
        displayed_value = (
            f"{best_value:.2f}"
            if isinstance(best_value, float)
            else str(best_value)
        )

        axis.text(
            0.02,
            0.96,
            (
                f"Best: {displayed_value}"
                f" · {best_trial['accuracy']:.2f}%"
            ),
            transform=axis.transAxes,
            va="top",
            color=search["color"],
            fontsize=9,
        )

        axis.set_title(
            search["label"],
            loc="left",
        )
        axis.set_ylim(48, 88)
        axis.set_yticks([50, 60, 70, 80])
        axis.margins(x=0.09)
        style_axis(axis)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_dir / "copy1_single_parameter_results.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> None:
    log_dir = (
        ROOT
        / "performance_logs"
        / "copies_1"
        / "v2"
    )
    output_dir = (
        ROOT
        / "plots"
        / "hyperparameter_optimization"
        / "copy_single_parameter"
    )

    plot_single_parameter_results(
        log_dir,
        output_dir,
    )

    print(
        f"Figures saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()