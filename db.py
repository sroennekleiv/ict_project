"""Print saved IMDb Optuna results by database, study, and hyperparameter sweep."""

import argparse
from collections import defaultdict
from pathlib import Path


COPY_NUMBERS = {
    "imdb_htm_optimization_copy1.db": 1,
    "imdb_htm_optimization.db": 2,
    "imdb_htm_optimization_s.db": 2,
    "imdb_htm_optimization_T.db": 2,
    "imdb_htm_optimization_copy3.db": 3,
    "imdb_htm_optimization_copy4.db": 4,
}


def print_study(study, optuna):
    trials = study.get_trials(deepcopy=False)
    print(f"\nStudy: {study.study_name}")
    print(f"Direction: {study.direction.name.lower()}")
    print(f"Total trials: {len(trials)}")

    sweeps = defaultdict(list)
    for trial in trials:
        sweeps[tuple(sorted(trial.params))].append(trial)

    choose_best = (
        max if study.direction == optuna.study.StudyDirection.MAXIMIZE else min
    )

    for parameters, sweep_trials in sweeps.items():
        label = ", ".join(parameters) or "no recorded parameters"
        completed = [
            trial
            for trial in sweep_trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
        ]

        print(f"\nHyperparameters: {label}")
        print(f"Completed trials: {len(completed)}/{len(sweep_trials)}")
        if completed:
            best = choose_best(completed, key=lambda trial: trial.value)
            print(f"Best trial: #{best.number}, value={best.value!r}, params={best.params!r}")
        else:
            print("No completed trial with an objective value.")

        for trial in sweep_trials:
            print(
                f"  #{trial.number} {trial.state.name} "
                f"value={trial.value!r} params={trial.params!r}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "databases",
        nargs="*",
        type=Path,
        metavar="DATABASE",
        help="SQLite files to report (default: all .db files beside this script)",
    )
    args = parser.parse_args()

    databases = args.databases or sorted(
        Path(__file__).resolve().parent.glob("*.db"),
        key=lambda path: (COPY_NUMBERS.get(path.name, float("inf")), path.name),
    )
    if not databases:
        parser.error("No database files found beside the script.")

    for database in databases:
        if not database.expanduser().is_file():
            parser.error(f"Database file not found: {database}")

    try:
        import optuna
    except ModuleNotFoundError as error:
        if error.name != "optuna":
            raise
        parser.exit(1, "Optuna is required. Run: python3 -m pip install optuna\n")

    for database in databases:
        path = database.expanduser().resolve()
        copy_number = COPY_NUMBERS.get(database.name)
        label = f"Copy {copy_number} | {database.name}" if copy_number else database.name
        print(f"\n=== {label} ===")

        storage = optuna.storages.RDBStorage(
            url=f"sqlite:///{path.as_uri()}?mode=ro&uri=true",
            skip_table_creation=True,
        )
        study_names = optuna.get_all_study_names(storage)
        if not study_names:
            print("No studies found.")

        for study_name in study_names:
            study = optuna.load_study(study_name=study_name, storage=storage)
            print_study(study, optuna)


if __name__ == "__main__":
    main()