"""Plot HTM joint searches and single-parameter refinements."""

from __future__ import annotations

import argparse
import ast
from itertools import accumulate
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator, ScalarFormatter


ROOT = Path(__file__).resolve().parent
JOINT_LOGS = {
    1: Path("copies_1/v2/optuna_copy1_v2.log"),
    3: Path("copies_3/v2/optuna_copy3.log"),
}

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
        "log_suffix": "T",
    },
    {
        "parameter": "s",
        "label": r"Specificity $s$",
        "scale": "log",
        "color": "#8055A2",
        "log_suffix": "s",
    },
    {
        "parameter": "literal_budget",
        "label": "Literal budget",
        "scale": "linear",
        "color": "#A36114",
        "log_suffix": "literalbudget",
    },
    {
        "parameter": "number_of_alternatives",
        "label": "OR alternatives",
        "scale": "log",
        "color": "#AC4E63",
        "log_suffix": "alt",
    },
)


def read_completed_trials(log_path: Path) -> list[dict]:
    """Read the final validation score and sampled parameters of each trial."""
    text = log_path.read_text(encoding="utf-8")
    trials = [
        {
            "trial": int(match["trial"]),
            "parameters": ast.literal_eval(match["parameters"]),
            "accuracy": float(match["accuracy"]),
        }
        for match in TRIAL_PATTERN.finditer(text)
    ]
    if not trials:
        raise ValueError(f"No completed trials found in {log_path}")
    return sorted(trials, key=lambda trial: trial["trial"])


def read_single_parameter_trials(log_path: Path, parameter: str) -> list[dict]:
    """Read one dedicated single-parameter Optuna experiment."""
    trials = []
    for trial in read_completed_trials(log_path):
        if parameter not in trial["parameters"]:
            raise ValueError(
                f"Trial {trial['trial']} in {log_path.name} does not contain {parameter!r}."
            )
        trials.append({
            "trial": trial["trial"],
            "value": trial["parameters"][parameter],
            "accuracy": round(trial["accuracy"], 2),
        })
    return trials


def style_axis(axis) -> None:
    axis.set_axisbelow(True)
    axis.grid(color="#DDE4EA", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9BA9B5")


def plot_joint_search_history(log_path: Path, output_dir: Path, copies: int) -> None:
    """Plot final validation accuracy and the running best for the joint search."""
    trials = read_completed_trials(log_path)
    numbers = [trial["trial"] for trial in trials]
    accuracies = [trial["accuracy"] for trial in trials]
    best = max(trials, key=lambda trial: trial["accuracy"])

    figure, axis = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    axis.set_title(f"number-of-copies=3 Hyperparameter Search", fontweight="semibold")
    axis.set_xlabel("Optuna trial")
    axis.set_ylabel("Final-epoch validation accuracy (%)")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.margins(y=0.13)
    style_axis(axis)

    axis.scatter(numbers, accuracies, label="Completed trial", color="#4D8DA3",
                 edgecolor="white", linewidth=0.6, s=44, zorder=3)
    axis.step(numbers, list(accumulate(accuracies, max)), where="post",
              label="Best so far", color="#173A54", linewidth=1.8)
    axis.scatter(best["trial"], best["accuracy"], marker="D", color="#B84730",
                 edgecolor="white", linewidth=0.8, s=80, zorder=4)
    axis.text(0.02, 0.96, f"Best trial {best['trial']} · {best['accuracy']:.2f}%",
              transform=axis.transAxes, va="top", color="#B84730")
    axis.legend(loc="lower right", frameon=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"copy{copies}_joint_search_history.png",
                   dpi=300, facecolor="white")
    plt.close(figure)


def plot_single_parameter_results(
    log_dir: Path,
    output_dir: Path,
    copies: int,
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
        f"Single-parameter refinement (copies = {copies})",
        fontweight="semibold",
    )
    figure.supylabel(
        "Final-epoch validation accuracy (%)"
    )

    for axis, search in zip(axes.flat, SEARCHES):
        trials = read_single_parameter_trials(
            log_dir / f"optuna_copy{copies}_{search['log_suffix']}.log",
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
        axis.set_ylim(48, 92)
        axis.set_yticks([50, 60, 70, 80, 90])
        axis.margins(x=0.09)
        style_axis(axis)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_dir / f"copy{copies}_single_parameter_results.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, choices=JOINT_LOGS, default=3,
                        help="Number of HTM copies (default: 3)")
    copies = parser.parse_args(argv).copies
    joint_log = ROOT / "performance_logs" / JOINT_LOGS[copies]
    output_dir = ROOT / "plots" / "hyperparameter_optimization"
    plot_single_parameter_results(joint_log.parent, output_dir / "copy_single_parameter", copies)
    plot_joint_search_history(joint_log, output_dir / f"copy{copies}_joint", copies)
    print(f"Figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
