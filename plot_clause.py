"""Plot how many leaves contain each concept in two IMDB hierarchies."""

from collections import Counter
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

LOG_DIR = Path(__file__).resolve().parent / "clause_output_hierarchy"
RUNS = (
    ("1 copy", "optuna_copy1_worst.log", "#3166A1"),
    ("3 copies", "optuna_copy3_litbud_best_clause.log", "#087E71"),
)
CLAUSE = re.compile(r"CLAUSE #(\d+) \(-?\d+\):\s*(.+)")


def parse(text):
    """Recursive descent for printed AND/OR hierarchy, preserving empty nodes."""
    tokens = re.findall(r'[^()∧∨]+|[()∧∨]', text)
    tokens = [t.strip() for t in tokens if t.strip()]
    pos = 0

    def group():
        nonlocal pos
        children, operators = [], []
        expecting = True
        while pos < len(tokens) and tokens[pos] != ')':
            t = tokens[pos]
            pos += 1
            if t in ('∧', '∨'):
                if expecting:
                    children.append('')
                operators.append(t)
                expecting = True
            else:
                children.append(group() if t == '(' else t)
                expecting = False
        if expecting:
            children.append('')
        if pos < len(tokens) and tokens[pos] == ')':
            pos += 1
        assert len(set(operators)) <= 1, 'Mixed operators at same hierarchy level'
        if not operators:
            assert len(children) == 1
            return children[0]
        assert len(children) == len(operators) + 1
        return (operators[0], children)

    result = group()
    assert pos == len(tokens)
    return result


def literals(node):
    if isinstance(node, str):
        return [node] if node else []
    return [literal for child in node[1] for literal in literals(child)]


def alternatives(node):
    if isinstance(node, str):
        return []
    if node[0] == '∨':
        return node[1]
    return [alt for child in node[1] for alt in alternatives(child)]


def read_leaves(path):
    leaves_by_clause = {}
    class_id = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"CLASS (\d+)", line.strip()):
            class_id = int(match[1])
        elif match := CLAUSE.fullmatch(line.strip()):
            key = (class_id, int(match[1]))
            rule = match[2]
            if key in leaves_by_clause or rule.count("(") != rule.count(")"):
                raise ValueError(f"Incomplete or duplicate clause {key} in {path.name}")
            leaves_by_clause[key] = [literals(leaf) for leaf in alternatives(parse(rule))]

    expected = {(0, 0), (0, 1), (1, 0), (1, 1)}
    if leaves_by_clause.keys() != expected or not all(leaves_by_clause.values()):
        raise ValueError(f"Expected leaf alternatives for all four clauses in {path.name}")
    return leaves_by_clause


TOP_CONCEPTS = 15


def main():
    counts_by_run = []
    for _, filename, _ in RUNS:
        clauses = read_leaves(LOG_DIR / filename)
        counts = Counter()
        for clause in clauses.values():
            for leaf in clause:
                counts.update(set(leaf))
        counts_by_run.append(counts)

    combined = counts_by_run[0] + counts_by_run[1]
    concepts = sorted(combined, key=lambda concept: (-combined[concept], concept))[:TOP_CONCEPTS]
    bar_height = 0.38

    with plt.rc_context({"text.color": "#17283B"}):
        fig, axis = plt.subplots(figsize=(10, 7), layout="constrained")
        for offset, (name, _, color), counts in zip(
            (-bar_height / 2, bar_height / 2), RUNS, counts_by_run
        ):
            bars = axis.barh(
                [position + offset for position in range(len(concepts))],
                [counts[concept] for concept in concepts],
                height=bar_height, color=color, label=name,
            )
            axis.bar_label(
                bars, labels=[str(counts[concept]) if counts[concept] else "" for concept in concepts],
                padding=4, fontsize=9,
            )

        axis.set_yticks(range(len(concepts)), concepts)
        axis.invert_yaxis()
        axis.set(
            title="Number of leaves containing each concept",
            xlabel="Leaves containing the concept",
        )
        axis.set_xlim(0, max(counts[concept] for counts in counts_by_run for concept in concepts) * 1.12)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="x", color="#E0E7EF")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
        fig.savefig(LOG_DIR / "leaf_concept_counts.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
