import numpy as np
from time import time
from datetime import datetime
import json
from pathlib import Path

from contextlib import redirect_stdout
from io import StringIO

import keras
import optuna

from opt_einsum import parser
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2
from keras.datasets import imdb

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from PyHierarchicalTsetlinMachineCUDA.tm import MultiClassTsetlinMachine
import PyHierarchicalTsetlinMachineCUDA.tm as htm

import argparse

def default_args(**kwargs):
        parser = argparse.ArgumentParser()
        parser.add_argument("--epochs", default=10, type=int)
        parser.add_argument("--number-of-clauses", default=2, type=int)
        parser.add_argument("--number-of-examples", default=10000, type=int) # Number of training and testing examples
        parser.add_argument("--T", default=2275, type=int)
        parser.add_argument("--s", default=29.026, type=float)
        parser.add_argument("--literal-budget", default=220, type=int) # Number of literals in the first layer of the hierarchy
        parser.add_argument("--number-of-alternatives", default=236, type=int) # Number of alternatives in the second layer of the hierarchy
        parser.add_argument("--number-of-elements", default=2500, type=int) # Number of unique integers
        parser.add_argument("--number_of_copies", default=3, type=int) # Synonym grupper
        parser.add_argument("--noise", default=0.0, type=float)
        parser.add_argument("--optuna-search", action="store_true")
        parser.add_argument("--trials", default=25, type=int)
        parser.add_argument(
                "--metrics-dir",
                type=Path,
                default=Path("classification_metrics"),
                help="Directory for classification reports and confusion matrices",
        )

        args = parser.parse_args()
        if args.epochs < 1:
                parser.error("--epochs must be at least 1")
        for key, value in kwargs.items():
                if key in args.__dict__:
                        setattr(args, key, value)
        return args

args = default_args()

CLASS_LABELS = [0, 1]
CLASS_NAMES = ["negative", "positive"]


def calculate_classification_metrics(labels, predictions):
        report = classification_report(
                labels,
                predictions,
                labels=CLASS_LABELS,
                target_names=CLASS_NAMES,
                digits=4,
                output_dict=True,
                zero_division=0,
        )
        matrix = confusion_matrix(
                labels,
                predictions,
                labels=CLASS_LABELS,
        )
        return report, matrix.tolist()


def print_classification_metrics(labels, predictions):
        print(
                classification_report(
                        labels,
                        predictions,
                        labels=CLASS_LABELS,
                        target_names=CLASS_NAMES,
                        digits=4,
                        zero_division=0,
                )
        )
        matrix = confusion_matrix(labels, predictions, labels=CLASS_LABELS)
        print("Confusion matrix (rows: actual, columns: predicted)")
        print("             negative  positive")
        print(f"negative     {matrix[0, 0]:8d}  {matrix[0, 1]:8d}")
        print(f"positive     {matrix[1, 0]:8d}  {matrix[1, 1]:8d}")


def save_metrics(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output_file:
                json.dump(payload, output_file, indent=2)

MAX_NGRAM = 2

NUM_WORDS=5000
INDEX_FROM=2 

FEATURES = args.number_of_elements*2 # Features are double the number of elements

print("Downloading dataset...")

train,test = keras.datasets.imdb.load_data(num_words=NUM_WORDS, index_from=INDEX_FROM)

train_x,train_y = train
test_x,test_y = test

if args.optuna_search:
    train_x, test_x, train_y, test_y = train_test_split(
        train_x,
        train_y,
        test_size=0.2,
        random_state=42,
        stratify=train_y,
    )

word_to_id = keras.datasets.imdb.get_word_index()
word_to_id = {k:(v+INDEX_FROM) for k,v in word_to_id.items()}
word_to_id["<PAD>"] = 0
word_to_id["<START>"] = 1
word_to_id["<UNK>"] = 2

print("Producing bit representation...")

# Produce N-grams

id_to_word = {value:key for key,value in word_to_id.items()}

vocabulary = {}
for i in range(train_y.shape[0]):
        terms = []
        for word_id in train_x[i]:
                terms.append(id_to_word[word_id])
        
        for N in range(1,MAX_NGRAM+1):
                grams = [terms[j:j+N] for j in range(len(terms)-N+1)]
                for gram in grams:
                        phrase = " ".join(gram)
                        
                        if phrase in vocabulary:
                                vocabulary[phrase] += 1
                        else:
                                vocabulary[phrase] = 1

# Assign a bit position to each N-gram (minimum frequency 10) 
phrase_bit_nr = {}
bit_nr_phrase = {}
bit_nr = 0
for phrase in vocabulary.keys():
        if vocabulary[phrase] < 10:
                continue

        phrase_bit_nr[phrase] = bit_nr
        bit_nr_phrase[bit_nr] = phrase
        bit_nr += 1

# Create bit representation
X_train = np.zeros((train_y.shape[0], len(phrase_bit_nr)), dtype=np.uint32)
Y_train = np.zeros(train_y.shape[0], dtype=np.uint32)
for i in range(train_y.shape[0]):
        terms = []
        for word_id in train_x[i]:
                terms.append(id_to_word[word_id])

        for N in range(1,MAX_NGRAM+1):
                grams = [terms[j:j+N] for j in range(len(terms)-N+1)]
                for gram in grams:
                        phrase = " ".join(gram)
                        if phrase in phrase_bit_nr:
                                X_train[i,phrase_bit_nr[phrase]] = 1

        Y_train[i] = train_y[i]

X_test = np.zeros((test_y.shape[0], len(phrase_bit_nr)), dtype=np.uint32)
Y_test = np.zeros(test_y.shape[0], dtype=np.uint32)

for i in range(test_y.shape[0]):
        terms = []
        for word_id in test_x[i]:
                terms.append(id_to_word[word_id])

        for N in range(1,MAX_NGRAM+1):
                grams = [terms[j:j+N] for j in range(len(terms)-N+1)]
                for gram in grams:
                        phrase = " ".join(gram)
                        if phrase in phrase_bit_nr:
                                X_test[i,phrase_bit_nr[phrase]] = 1                             

        Y_test[i] = test_y[i]

print("Selecting features...")

SKB = SelectKBest(chi2, k=FEATURES)
SKB.fit(X_train, Y_train)

selected_features = SKB.get_support(indices=True)

selected_phrases = [bit_nr_phrase[int(original_bit)] for original_bit in selected_features]

#print("Selected words ngrams used by the Tsetlin Machine:")
#for tm_feature_nr, phrase in enumerate(selected_phrases):
 #   print("%3d -> %s" % (tm_feature_nr, phrase))

X_train = SKB.transform(X_train)
X_test = SKB.transform(X_test)

if args.optuna_search:
        def objective(trial):
                #Best parameters: {'T': 2275, 's': 29.02678263015862, 'literal_budget': 92, 'number_of_alternatives': 313}
                #T=2275
                s=29.026
                alternatives=313
                literal_budget=92
                T = trial.suggest_int("T", 100, 4000, log=True)
                #s = trial.suggest_float("s", 2.0, 30.0, log=True)
                #literal_budget = trial.suggest_int("literal_budget", 2, 300)
                #alternatives = trial.suggest_int("number_of_alternatives", 10, 1000, log=True)

                model = MultiClassTsetlinMachine(
                        args.number_of_clauses,
                        T,
                        s,
                        number_of_state_bits=8,
                        literal_budget=literal_budget,
                        boost_true_positive_feedback=0,
                        hierarchy_structure=(
                                (htm.AND_GROUP, FEATURES),
                                (htm.OR_ALTERNATIVES, alternatives),
                                (htm.AND_ALTERNATIVES, args.number_of_copies),
                        ), append_negated=True,
                )

                validation_accuracy = 0.0
                epoch_metrics = []
                predictions = None
                try: # For each epoch in the trial
                        for epoch in range(args.epochs):
                                model.fit(X_train, Y_train)
                                predictions = model.predict(X_test)
                                validation_accuracy = float(100 * (predictions == Y_test).mean())

                                # Compute the classification report and confusion matric
                                report, matrix = calculate_classification_metrics(
                                        Y_test,
                                        predictions,
                                )

                                # Store the metrics for the epoch
                                epoch_metrics.append({
                                        "epoch": epoch + 1,
                                        "validation_accuracy_percent": validation_accuracy,
                                        "classification_report": report,
                                        "confusion_matrix": matrix,
                                })

                                print(f"Trial {trial.number}, epoch {epoch + 1}: validation accuracy = {validation_accuracy:.2f}%")

                finally:
                        del model # Clear the model

                if predictions is None:
                        raise RuntimeError("Optuna trial completed without predictions")

                final_metrics = epoch_metrics[-1]
                trial.set_user_attr(
                        "classification_report",
                        final_metrics["classification_report"],
                )
                trial.set_user_attr(
                        "confusion_matrix",
                        final_metrics["confusion_matrix"],
                )
                trial.set_user_attr("append_negated", True)
                trial.set_user_attr("number_of_copies", args.number_of_copies)

                trial_output = args.metrics_dir / f"optuna_trial_{trial.number:04d}.json"
                save_metrics(
                        trial_output,
                        {
                                "mode": "optuna",
                                "trial": trial.number,
                                "configuration": {
                                        "T": T,
                                        "s": s,
                                        "literal_budget": literal_budget,
                                        "number_of_alternatives": alternatives,
                                        "number_of_copies": args.number_of_copies,
                                        "append_negated": True,
                                },
                                "epochs": epoch_metrics,
                        },
                )
                print(f"\nFinal classification metrics for trial {trial.number}")
                print_classification_metrics(Y_test, predictions)
                print(f"Stored trial metrics in {trial_output}\n")
                return validation_accuracy

        study = optuna.create_study(
                study_name="imdb_htm_optimization_T",
                storage=f"sqlite:///imdb_htm_optimization_{args.number_of_copies}.db",
                load_if_exists=True,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=args.trials, n_jobs=1)

        print("Best validation accuracy:", study.best_value)
        print("Best parameters:", study.best_params)

else:
        tm = MultiClassTsetlinMachine(
                args.number_of_clauses, # Number of class labels
                args.T,
                args.s,
                number_of_state_bits=8,
                literal_budget=args.literal_budget,
                boost_true_positive_feedback=0,
                hierarchy_structure=(
                        (htm.AND_GROUP, FEATURES), # The first layer is an AND group that takes the input features
                        (htm.OR_ALTERNATIVES, args.number_of_alternatives), # The second layer is an OR group that takes the output of the first layer
                        (htm.AND_ALTERNATIVES, args.number_of_copies) # The third layer is an AND group that takes the output of the second layer and creates copies
                ),
                append_negated=True
        )

        # Store results (including the rules of the clauses) for each epoch
        results = []
        best_accuracy = float("-inf")
        best_epoch = None
        best_hierarchy = ""

        print(f"\nAccuracy over {args.epochs} epochs:\n")
        for e in range(args.epochs):
                start_training = time()
                tm.fit(X_train, Y_train)
                stop_training = time()

                start_testing = time()
                predictions = tm.predict(X_test)
                result = float(100 * (predictions == Y_test).mean())
                stop_testing = time()

                report, matrix = calculate_classification_metrics(
                        Y_test,
                        predictions,
                )
                results.append({
                        "epoch": e + 1,
                        "accuracy_percent": result,
                        "training_seconds": stop_training - start_training,
                        "testing_seconds": stop_testing - start_testing,
                        "classification_report": report,
                        "confusion_matrix": matrix,
                })

                print("#%d Accuracy: %.2f%% Training: %.2fs Testing: %.2fs" % (e+1, result, stop_training-start_training, stop_testing-start_testing))
                print_classification_metrics(Y_test, predictions)

                # Print hierarchy structure with the names of the selected phrases
                if result > best_accuracy:
                        best_accuracy = result
                        best_epoch = e + 1
                        with redirect_stdout(StringIO()) as output:
                                tm.print_hierarchy(feature_names=selected_phrases)
                        best_hierarchy = output.getvalue()

        print(f"\nBeste epoch: {best_epoch} ({best_accuracy:.2f}% accuracy)")
        print(best_hierarchy, end="")

        #run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        #normal_output = args.metrics_dir / f"normal_run_{run_timestamp}.json"
        
        #save_metrics(
        #        normal_output,
        #        {
        #               "mode": "normal",
        #                "configuration": {
        #                        "T": args.T,
        #                        "s": args.s,
        #                        "literal_budget": args.literal_budget,
        #                        "number_of_alternatives": args.number_of_alternatives,
        #                        "number_of_copies": args.number_of_copies,
        #                        "append_negated": True,
        #                },
        #                "epochs": results,
        #        },
        #)
        #print(f"Stored run metrics in {normal_output}")
        print("----------------------------------------------------------------------------------------------")
