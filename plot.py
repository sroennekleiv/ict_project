"""
Create Copy 2 plots and LaTeX tables.

The joint-search data includes only Copy 2 trials with negated literals.
Trials from clause_output/without_negation are excluded.

Only PNG plot files are saved.
"""

from pathlib import Path
import statistics

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# COPY 2 JOINT SEARCH
#
# Each row contains:
# trial, accuracy, T, s, literal budget, OR alternatives
#
# Copy 2 trials with negated literals are trials 50–90.
# Trial 65 was incomplete and is absent.
# ----------------------------------------------------------------------

JOINT_RESULTS = [
    (50, 79.20, 157, 25.176902, 35, 223),
    (51, 82.32, 175, 21.938598, 41, 92),
    (52, 77.22, 105, 19.411022, 33, 225),
    (53, 81.80, 140, 29.387621, 32, 80),
    (54, 84.02, 116, 28.582644, 45, 178),
    (55, 85.64, 139, 27.415148, 44, 229),
    (56, 84.26, 161, 26.479234, 46, 159),
    (57, 61.88, 127, 22.441859, 41, 295),
    (58, 75.26, 123, 26.684149, 44, 185),
    (59, 85.68, 159, 29.153516, 45, 237),
    (60, 80.24, 169, 27.579160, 47, 242),
    (61, 82.34, 170, 29.554113, 44, 108),
    (62, 84.90, 101, 19.134342, 45, 184),
    (63, 79.70, 157, 22.356621, 43, 190),
    (64, 75.40, 106, 25.276353, 48, 243),
    (66, 80.92, 104, 21.466436, 45, 111),
    (67, 82.16, 192, 24.132015, 46, 142),
    (68, 53.68, 175, 19.594844, 39, 252),
    (69, 81.78, 122, 17.605907, 41, 165),
    (70, 83.60, 247, 26.153205, 44, 207),
    (71, 78.40, 145, 29.153200, 39, 215),
    (72, 78.80, 103, 28.888733, 43, 134),
    (73, 82.14, 123, 28.914770, 38, 350),
    (74, 78.18, 163, 26.769166, 44, 333),
    (75, 71.82, 223, 26.432319, 42, 349),
    (76, 83.82, 108, 18.141396, 46, 264),
    (77, 57.60, 118, 18.245889, 50, 151),
    (78, 78.70, 150, 22.585876, 48, 120),
    (79, 80.94, 120, 29.880304, 50, 167),
    (80, 84.88, 110, 22.183845, 39, 207),
    (81, 76.18, 131, 29.873951, 45, 312),
    (82, 66.52, 212, 23.481635, 43, 267),
    (83, 76.58, 130, 23.712323, 46, 228),
    (84, 74.42, 136, 28.930625, 47, 130),
    (85, 81.90, 100, 22.943189, 41, 183),
    (86, 73.88, 112, 29.757333, 41, 237),
    (87, 61.88, 102, 21.601988, 38, 280),
    (88, 55.48, 123, 20.456592, 38, 205),
    (89, 81.94, 130, 21.010351, 38, 135),
    (90, 84.94, 135, 28.317097, 47, 226),
]


# ----------------------------------------------------------------------
# COPY 2 THRESHOLD EXPERIMENTS
#
# Each row contains:
# T, accuracy
# ----------------------------------------------------------------------

THRESHOLD_RESULTS = [
    (1914, 80.90),
    (784, 82.74),
    (193, 74.92),
    (3115, 80.86),
    (225, 81.68),
    (189, 75.02),
    (256, 85.02),
    (228, 82.50),
    (380, 84.68),
    (404, 84.44),
    (468, 82.40),
    (359, 85.12),
    (294, 85.30),
    (388, 79.80),
    (278, 80.48),
    (321, 82.76),
    (383, 83.04),
    (350, 68.90),
    (448, 74.22),
    (335, 77.34),
    (499, 84.52),
    (263, 85.46),
    (626, 83.46),
    (280, 73.82),
    (241, 79.06),
    (397, 70.80),
    (3335, 80.58),
    (1486, 81.74),
    (908, 82.86),
    (177, 83.42),
    (177, 82.46),
    (123, 82.62),
    (2440, 80.30),
    (917, 81.18),
    (1361, 81.70),
    (314, 81.48),
    (536, 80.78),
    (214, 85.58),
    (220, 77.98),
    (105, 77.66),
    (215, 85.80),
    (302, 83.44),
    (561, 83.96),
    (244, 83.46),
    (158, 84.02),
    (398, 83.98),
    (155, 85.40),
    (131, 79.68),
    (246, 79.16),
    (168, 85.16),
]


# ----------------------------------------------------------------------
# COPY 2 SPECIFICITY EXPERIMENTS
#
# Each row contains:
# s, accuracy
# ----------------------------------------------------------------------

SPECIFICITY_RESULTS = [
    (14.247292, 65.54),
    (2.786885, 50.00),
    (16.775108, 76.02),
    (12.261829, 54.72),
    (15.963656, 69.24),
    (4.513585, 50.00),
    (3.994430, 50.00),
    (13.360570, 54.32),
    (24.397554, 83.58),
    (2.072655, 50.00),
    (18.752549, 65.54),
    (20.431528, 77.68),
    (16.539275, 81.22),
    (24.596218, 81.36),
    (21.627567, 62.80),
    (23.912796, 69.52),
    (28.044723, 71.04),
    (18.746217, 67.44),
    (15.195315, 50.42),
    (17.295874, 82.52),
    (23.957635, 85.34),
    (23.850046, 84.36),
    (24.343541, 84.94),
    (21.201706, 77.74),
    (23.781131, 76.00),
    (5.514719, 50.00),
    (26.251661, 85.58),
    (14.518497, 50.28),
    (10.118287, 50.02),
    (3.051562, 50.00),
    (3.051362, 50.00),
    (2.340678, 50.00),
    (20.880082, 74.06),
    (10.185823, 50.22),
    (13.607801, 75.30),
    (27.683819, 72.72),
    (17.889039, 62.14),
    (28.346304, 86.20),
    (27.841742, 83.38),
    (29.203828, 82.98),
    (20.203125, 68.10),
    (8.803734, 50.00),
    (5.514719, 50.00),
    (26.251661, 85.64),
    (14.518497, 54.66),
    (10.118287, 50.34),
    (3.051562, 50.00),
    (3.051362, 50.00),
    (2.340678, 50.00),
    (20.880082, 80.94),
    (10.185823, 50.64),
    (13.607801, 50.26),
    (27.683819, 80.62),
    (26.834753, 80.48),
    (18.238911, 54.90),
    (21.125644, 74.18),
    (29.203828, 85.10),
    (25.363333, 73.30),
    (15.862329, 71.86),
    (9.715883, 50.02),
    (28.547306, 81.54),
    (7.497566, 50.02),
    (20.474157, 67.90),
    (27.975108, 78.56),
    (28.317878, 84.06),
    (21.869983, 83.04),
    (16.400661, 57.88),
]


# ----------------------------------------------------------------------
# COPY 2 LITERAL-BUDGET EXPERIMENT
#
# Each row contains:
# literal budget, accuracy
# ----------------------------------------------------------------------

LITERAL_BUDGET_RESULTS = [
    (33, 83.18),
    (26, 72.60),
    (36, 85.36),
    (37, 76.94),
    (28, 83.26),
    (20, 74.42),
    (35, 86.20),
    (5, 64.44),
    (37, 84.58),
    (36, 85.84),
    (36, 73.28),
    (34, 66.44),
    (35, 83.26),
    (37, 56.22),
    (36, 85.16),
    (36, 85.06),
    (36, 82.54),
    (34, 83.86),
    (37, 73.60),
    (38, 66.34),
    (35, 74.92),
    (33, 85.84),
    (36, 76.96),
    (39, 69.14),
    (36, 71.32),
]


# ----------------------------------------------------------------------
# COPY 2 OR-ALTERNATIVES EXPERIMENT
#
# Each row contains:
# OR alternatives, accuracy
# ----------------------------------------------------------------------

ALTERNATIVES_RESULTS = [
    (79, 82.48),
    (61, 80.30),
    (87, 80.32),
    (429, 60.28),
    (11, 72.10),
    (31, 77.72),
    (408, 60.48),
    (377, 51.62),
    (137, 84.28),
    (140, 80.44),
    (139, 84.04),
    (140, 81.24),
    (262, 77.84),
    (115, 82.62),
    (135, 84.06),
    (95, 81.66),
    (153, 68.22),
    (113, 80.18),
    (133, 72.32),
    (132, 81.68),
    (214, 84.92),
    (209, 84.34),
    (216, 80.98),
    (265, 86.72),
    (258, 81.40),
]


def save_png(filename):
    """Save the current plot as a PNG file."""

    plt.tight_layout()
    plt.savefig(
        f"results/{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_joint_search():
    """Plot trial number against accuracy for the Copy 2 joint search."""

    results = sorted(
        JOINT_RESULTS,
        key=lambda row: row[0],
    )

    trials = [row[0] for row in results]
    accuracies = [row[1] for row in results]

    plt.figure(figsize=(9, 5))

    plt.plot(
        trials,
        accuracies,
        marker="o",
        markersize=4,
        linewidth=1,
        color="steelblue",
    )

    plt.xlabel("Trial")
    plt.ylabel("Validation accuracy (%)")
    plt.grid(True, alpha=0.3)

    save_png("copy2_joint_search_accuracy")


def plot_parameter_results(
    results,
    parameter_name,
    filename,
):
    """Plot one Copy 2 hyperparameter against validation accuracy."""

    parameter_values = [
        value for value, _ in results
    ]

    accuracies = [
        accuracy for _, accuracy in results
    ]

    plt.figure(figsize=(8, 5))

    plt.scatter(
        parameter_values,
        accuracies,
        color="steelblue",
        s=45,
    )

    plt.xlabel(parameter_name)
    plt.ylabel("Validation accuracy (%)")
    plt.grid(True, alpha=0.3)

    save_png(filename)


def create_latex_tables():
    """Create LaTeX tables for the Copy 2 results."""

    top_joint_results = sorted(
        JOINT_RESULTS,
        key=lambda row: row[1],
        reverse=True,
    )[:10]

    joint_rows = "\n".join(
        f"{trial} & {threshold} & {specificity:.2f} & "
        f"{literal_budget} & {alternatives} & "
        f"{accuracy:.2f} \\\\"
        for (
            trial,
            accuracy,
            threshold,
            specificity,
            literal_budget,
            alternatives,
        ) in top_joint_results
    )

    experiments = [
        (
            "Threshold $T$",
            THRESHOLD_RESULTS,
        ),
        (
            "Specificity $s$",
            SPECIFICITY_RESULTS,
        ),
        (
            "Literal budget",
            LITERAL_BUDGET_RESULTS,
        ),
        (
            "OR alternatives",
            ALTERNATIVES_RESULTS,
        ),
    ]

    summary_rows = []

    for experiment_name, results in experiments:
        accuracies = [
            accuracy for _, accuracy in results
        ]

        best_parameter, best_accuracy = max(
            results,
            key=lambda row: row[1],
        )

        summary_rows.append(
            f"{experiment_name} & "
            f"{len(results)} & "
            f"{statistics.median(accuracies):.2f} & "
            f"{best_parameter:.4g} & "
            f"{best_accuracy:.2f} \\\\"
        )

    latex = (
        r"""
% Requires:
% \usepackage{booktabs}

\begin{table}[htbp]
    \centering
    \caption{Highest-scoring Copy 2 joint-search configurations
    with negated literals.}
    \label{tab:copy2-joint-results}
    \small
    \begin{tabular}{rrrrrr}
        \toprule
        Trial & $T$ & $s$ & Literal budget &
        OR alternatives & Accuracy (\%) \\
        \midrule
"""
        + joint_rows
        + r"""
        \bottomrule
    \end{tabular}
\end{table}

\begin{table}[htbp]
    \centering
    \caption{Summary of the separate Copy 2 hyperparameter
    experiments.}
    \label{tab:copy2-separate-results}
    \small
    \begin{tabular}{lrrrr}
        \toprule
        Experiment & Trials & Median accuracy &
        Best value & Best accuracy \\
        \midrule
"""
        + "\n".join(summary_rows)
        + r"""
        \bottomrule
    \end{tabular}
\end{table}
"""
    )

    Path("copy2_hyperparameter_tables.tex").write_text(
        latex,
        encoding="utf-8",
    )


def main():
    plot_joint_search()

    plot_parameter_results(
        THRESHOLD_RESULTS,
        "voting threshold T",
        "copy2_threshold_accuracy",
    )

    plot_parameter_results(
        SPECIFICITY_RESULTS,
        "specificity s",
        "copy2_specificity_accuracy",
    )

    plot_parameter_results(
        LITERAL_BUDGET_RESULTS,
        "literal budget",
        "copy2_literal_budget_accuracy",
    )

    plot_parameter_results(
        ALTERNATIVES_RESULTS,
        "number of OR alternatives",
        "copy2_or_alternatives_accuracy",
    )

    create_latex_tables()

    print("Created Copy 2 files:")
    print("  copy2_joint_search_accuracy.png")
    print("  copy2_threshold_accuracy.png")
    print("  copy2_specificity_accuracy.png")
    print("  copy2_literal_budget_accuracy.png")
    print("  copy2_or_alternatives_accuracy.png")
    print("  copy2_hyperparameter_tables.tex")


if __name__ == "__main__":
    main()