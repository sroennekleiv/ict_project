"""Summarize stored IMDB Optuna validation results without retraining."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from statistics import mean, median, stdev


METRICS = {
    "precision": "precision",
    "recall": "recall",
    "f1_score": "f1-score",
    "support": "support",
}
REPORT_GROUPS = {
    "negative": "negative",
    "positive": "positive",
    "macro_avg": "macro avg",
    "weighted_avg": "weighted avg",
}
CONFUSION_COLUMNS = ("tn", "fp", "fn", "tp")
CSV_COLUMNS = [
    "database", "study", "trial", "state", "rank_in_study",
    "validation_accuracy_pct", "number_of_copies", "append_negated",
    *(f"{group}_{metric}" for group in REPORT_GROUPS for metric in METRICS),
    *CONFUSION_COLUMNS,
]


def decode_parameter(value, distribution_json):
    distribution = json.loads(distribution_json)
    name = distribution["name"]
    if name == "CategoricalDistribution":
        return distribution["attributes"]["choices"][int(value)]
    if name.startswith("Int"):
        return int(value)
    return value


def load_studies(database, study_name):
    suffix = re.search(r"_([1-9][0-9]*)$", database.stem)
    database_copies = int(suffix[1]) if suffix else None
    uri = database.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        studies = connection.execute(
            """
            SELECT s.study_id, s.study_name, d.direction, d.objective, a.value_json
            FROM studies AS s
            JOIN study_directions AS d USING (study_id)
            LEFT JOIN study_user_attributes AS a
                ON a.study_id = s.study_id AND a.key = 'search_config'
            WHERE (? IS NULL OR s.study_name = ?)
            ORDER BY s.study_name, d.objective
            """,
            (study_name, study_name),
        ).fetchall()
        if any(study["objective"] != 0 for study in studies):
            raise ValueError("only single-objective studies are supported")

        for study in studies:
            study_id = (study["study_id"],)
            config = json.loads(study["value_json"] or "{}")
            trials = {
                row["trial_id"]: {
                    "trial": row["number"],
                    "state": row["state"],
                    "validation_accuracy_pct": row["value"],
                    "params": {},
                    "attrs": {},
                }
                for row in connection.execute(
                    """
                    SELECT t.trial_id, t.number, t.state, v.value
                    FROM trials AS t
                    LEFT JOIN trial_values AS v ON v.trial_id = t.trial_id
                        AND v.objective = 0 AND v.value_type = 'FINITE'
                    WHERE t.study_id = ?
                    ORDER BY t.number
                    """,
                    study_id,
                )
            }
            for row in connection.execute(
                """
                SELECT p.trial_id, p.param_name, p.param_value, p.distribution_json
                FROM trial_params AS p JOIN trials AS t USING (trial_id)
                WHERE t.study_id = ?
                ORDER BY p.param_name
                """,
                study_id,
            ):
                trials[row["trial_id"]]["params"][row["param_name"]] = decode_parameter(
                    row["param_value"], row["distribution_json"]
                )
            for row in connection.execute(
                """
                SELECT a.trial_id, a.key, a.value_json
                FROM trial_user_attributes AS a JOIN trials AS t USING (trial_id)
                WHERE t.study_id = ?
                    AND a.key IN ('number_of_copies', 'append_negated',
                                  'classification_report', 'confusion_matrix')
                """,
                study_id,
            ):
                trials[row["trial_id"]]["attrs"][row["key"]] = json.loads(row["value_json"])
            for trial in trials.values():
                for key in ("number_of_copies", "append_negated"):
                    trial[key] = trial["attrs"].get(key, config.get(key))
                if database_copies is not None:
                    trial["number_of_copies"] = database_copies

            yield study["study_name"], study["direction"], list(trials.values())


def rank_trials(trials, direction):
    score_key = "validation_accuracy_pct"
    ranked = [
        trial for trial in trials
        if trial["state"] == "COMPLETE" and trial[score_key] is not None
        and isfinite(trial[score_key])
    ]
    sign = -1 if direction == "MAXIMIZE" else 1
    return sorted(ranked, key=lambda trial: (sign * trial[score_key], trial["trial"]))


def print_table(headers, rows):
    printable = [headers, *rows]
    widths = [max(len(str(cell)) for cell in column) for column in zip(*printable)]
    for row in printable:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)).rstrip())


def print_best_performance(results):
    score_key = "validation_accuracy_pct"
    winners = {}
    for database, studies in results.items():
        for name, _, ranked in studies:
            for trial in ranked:
                copies = trial["number_of_copies"]
                group = copies if copies is not None else database
                previous = winners.get(group)
                if previous is None or trial[score_key] > previous[2][score_key]:
                    winners[group] = (database, name, trial)

    print("Best final validation accuracy by number of copies")
    if not winners:
        print("No completed trials with a finite validation score.")
        return

    ordered = sorted(winners.values(), key=lambda winner: -winner[2][score_key])
    rows = [
        ("Best overall" if index == 0 else "", trial["number_of_copies"] or "Unknown",
         f"{trial[score_key]:.2f}%", database.name, name, trial["trial"],
         ", ".join(f"{key}={value}" for key, value in trial["params"].items()) or "-")
        for index, (database, name, trial) in enumerate(ordered)
    ]
    print_table(("", "Copies", "Accuracy", "Database", "Study", "Trial", "Tuned parameters"), rows)


def study_summary(name, trials, ranked):
    scores = [trial["validation_accuracy_pct"] for trial in ranked]
    counts = Counter(trial["state"] for trial in trials)
    states = ", ".join(f"{state}={count}" for state, count in sorted(counts.items()))
    copies = sorted({trial["number_of_copies"] for trial in trials
                     if trial["number_of_copies"] is not None})
    return (
        name, ", ".join(map(str, copies)) or "-", states or "-", len(scores),
        f"{mean(scores):.2f}" if scores else "-",
        f"{median(scores):.2f}" if scores else "-",
        f"{stdev(scores):.2f}" if len(scores) > 1 else "-",
        f"{ranked[0]['validation_accuracy_pct']:.2f}" if scores else "-",
    )


def csv_row(database, name, trial, rank):
    row = {
        "database": str(database),
        "study": name,
        "trial": trial["trial"],
        "state": trial["state"],
        "rank_in_study": rank,
        "validation_accuracy_pct": trial["validation_accuracy_pct"],
        "number_of_copies": trial["number_of_copies"],
        "append_negated": trial["append_negated"],
    }
    report = trial["attrs"].get("classification_report") or {}
    for prefix, label in REPORT_GROUPS.items():
        group = report.get(label) or {}
        for column, metric in METRICS.items():
            row[f"{prefix}_{column}"] = group.get(metric)
    matrix = trial["attrs"].get("confusion_matrix")
    if matrix:
        (row["tn"], row["fp"]), (row["fn"], row["tp"]) = matrix
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("databases", type=Path, nargs="*", metavar="DB",
                        help="SQLite files (default: all .db files next to this script). "
                             "A suffix such as _3.db sets the number of copies.")
    parser.add_argument("--study", help="Include only the exact Optuna study name")
    parser.add_argument("--top", type=int, default=3, metavar="N",
                        help="Show this many ranked trials per study (default: 3, 0 hides rankings)")
    parser.add_argument("--best-only", action="store_true",
                        help="Show only the best result for each copy count")
    parser.add_argument("--csv", type=Path, metavar="PATH",
                        help="Export all matching trials with class metrics on a 0–1 scale")
    args = parser.parse_args(argv)
    if args.top < 0:
        parser.error("--top must be non-negative")
    databases = args.databases or sorted(Path(__file__).resolve().parent.glob("*.db"))
    databases = list(dict.fromkeys(path.resolve() for path in databases))
    if not databases:
        parser.error("no .db files found")
    if args.csv and (args.csv.suffix.lower() != ".csv" or args.csv.resolve() in databases):
        parser.error("--csv must specify a separate .csv file")
    if args.csv and args.csv.exists() and any(
        database.exists() and args.csv.samefile(database) for database in databases
    ):
        parser.error("--csv points to an input database")

    results = {}
    for database in databases:
        try:
            results[database] = [
                (name, trials, rank_trials(trials, direction))
                for name, direction, trials in load_studies(database, args.study)
            ]
        except (sqlite3.Error, OSError, ValueError) as exc:
            parser.error(f"cannot read {database}: {exc}")
    if not any(results.values()):
        parser.error(f"no studies matched {args.study!r}" if args.study else "no studies found")

    csv_rows = []
    parameters = set()
    print_best_performance(results)
    if not args.best_only:
        print("\nStudy statistics for final validation accuracy (%)")
    for database, studies in results.items():
        if not studies:
            continue
        if not args.best_only:
            print(f"\n{database}")
            print_table(
                ("Study", "Copies", "Trial states", "Scored", "Mean", "Median", "SD", "Best"),
                [study_summary(name, trials, ranked) for name, trials, ranked in studies],
            )
        if not args.best_only and args.top:
            rows = [
                (name, rank, trial["trial"], f"{trial['validation_accuracy_pct']:.2f}",
                 json.dumps(trial["params"], ensure_ascii=False))
                for name, _, ranked in studies
                for rank, trial in enumerate(ranked[:args.top], 1)
            ]
            if rows:
                print()
                print_table(("Study", "Rank", "Trial", "Accuracy (%)", "Tuned parameters"), rows)
        if args.csv:
            for name, trials, ranked in studies:
                ranks = {trial["trial"]: rank for rank, trial in enumerate(ranked, 1)}
                for trial in trials:
                    row = csv_row(database, name, trial, ranks.get(trial["trial"]))
                    tuned = {f"param_{key}": value for key, value in trial["params"].items()}
                    parameters.update(tuned)
                    csv_rows.append({**row, **tuned})

    if args.csv:
        try:
            with args.csv.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS + sorted(parameters))
                writer.writeheader()
                writer.writerows(csv_rows)
        except OSError as exc:
            parser.error(f"cannot write {args.csv}: {exc}")
        print(f"\nWrote {len(csv_rows)} trials to {args.csv.resolve()}")


if __name__ == "__main__":
    main()
