# sklearn-based logistic regression cross-validation with hyperparameter search (C grid).
# Used as a baseline comparison for the neural network models.
import os
import argparse
import pandas as pd
import random
import numpy as np

from data_sim import load_data
from utils import get_device

# Detect and set the compute device (CPU/GPU)
device = get_device()

import logging

# Configure logging to show only the message (no timestamp or level prefix)
# logging.basicConfig(format='%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s', level=logging.INFO)
logging.basicConfig(format="%(message)s", level=logging.INFO)
# Suppress verbose matplotlib logs
logging.getLogger("matplotlib").setLevel(logging.WARNING)

from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.pipeline import make_pipeline


def cv_loop_bc(data, splits, val_ratio=0.2, C_grid=(0.0)):
    # def cv_loop_bc(data, splits, val_ratio=0.2, C_grid=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """
    Cross-validation loop with inner validation for hyperparameter C selection.

    For each fold:
      - Splits the training set into inner train / validation subsets.
      - Selects the best regularization parameter C on the validation set.
      - Retrains on train+val with the best C and evaluates on the test set.

    Returns a dict with:
      - 'folds': list of per-fold metric dicts
      - 'mean_metrics': averaged metrics across all folds
      - 'best_model': the fold model with highest test accuracy
      - 'best_model_score': that model's test accuracy
    """
    fold_results = []

    best_global_model = None
    best_global_score = -np.inf

    for train_idx, test_idx in splits:
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)

        # Split the training fold into inner-train and validation subsets
        n_train = len(train_idx)
        n_train_sub = int(round(n_train * (1.0 - val_ratio)))

        inner_train_idx = train_idx[:n_train_sub]
        val_idx = train_idx[n_train_sub:]

        # Run the fold: C search + retrain + test evaluation
        fold_metrics = run_fold(
            data=data,
            train_idx=inner_train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            C_grid=C_grid,
        )
        fold_results.append(fold_metrics)

        # Track the best model across all folds based on test accuracy
        if fold_metrics["test_accuracy"] > best_global_score:
            best_global_score = fold_metrics["test_accuracy"]
            best_global_model = fold_metrics["model"]

    # ---- Aggregate metrics (mean over folds) ----
    val_accs = [fr["val_accuracy"] for fr in fold_results]
    test_accs = [fr["test_accuracy"] for fr in fold_results]
    precisions = [fr["precision"] for fr in fold_results]
    recalls = [fr["recall"] for fr in fold_results]
    f1s = [fr["f1"] for fr in fold_results]

    # Sum confusion matrices across folds to get overall counts
    cms = [fr["cm"] for fr in fold_results]
    cm_sum = np.sum(cms, axis=0)

    mean_metrics = {
        "val_accuracy_mean": float(np.mean(val_accs)),
        "test_accuracy_mean": float(np.mean(test_accs)),
        "precision_mean": float(np.mean(precisions)),
        "recall_mean": float(np.mean(recalls)),
        "f1_mean": float(np.mean(f1s)),
        "cm_sum": cm_sum,
    }

    return {
        "folds": fold_results,
        "mean_metrics": mean_metrics,
        "best_model": best_global_model,
        "best_model_score": best_global_score,
    }


def run_fold(data, train_idx, val_idx, test_idx, C_grid):
    """
    Executes a single cross-validation fold:
      1) Grid search over C values using the validation set.
      2) Retrains on train+val using the best C found.
      3) Evaluates the final model on the test set.

    Returns a dict with: best_C, val_accuracy, test_accuracy,
    precision, recall, f1, confusion matrix, and the trained model.
    """
    X = np.asarray(data["x"])
    y = np.asarray(data["y"])  # keep original shape here

    # Slice features and labels by fold indices
    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # Flatten to 1D arrays as required by sklearn classifiers
    y_train = np.ravel(y_train)
    y_val = np.ravel(y_val)
    y_test = np.ravel(y_test)

    # ---- Grid search: find the C value with best validation accuracy ----
    best_C = None
    best_val_score = -np.inf

    for C in C_grid:
        clf = make_pipeline(
            # StandardScaler(),  # scaling disabled for C search
            LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000),
        )
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)

        if val_acc > best_val_score:
            best_val_score = val_acc
            best_C = C

    # ---- Retrain on the full train+val set with the best C ----
    train_val_idx = np.concatenate([train_idx, val_idx])
    X_train_val = X[train_val_idx]
    y_train_val = y[train_val_idx]

    best_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best_C, penalty="l2", solver="lbfgs", max_iter=1000),
    )
    best_model.fit(X_train_val, y_train_val)

    # ---- Evaluate on the held-out test set ----
    y_test_pred = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_test_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_test_pred)

    fold_metrics = {
        "best_C": best_C,
        "val_accuracy": best_val_score,
        "test_accuracy": test_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": cm,
        "model": best_model,
    }

    return fold_metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Description of your program")
    # parser.add_argument('-i', '--input_dir', default="./input_new_m", help='Input_directory')
    parser.add_argument(
        "-i", "--input_dir", default="./data/sim2", help="Input_directory"
    )
    parser.add_argument(
        "-o", "--output_dir", default="./output/sim2", help="Output_directory"
    )
    parser.add_argument("-c", "--combination", default=0, help="Selection of variables")
    parser.add_argument("-f", "--n_folds", default=5, help="Number of cv folders")
    args = parser.parse_args()

    # Fix random seeds for reproducibility
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    n_folds = args.n_folds

    # Case 1: baseline feature set
    comb_0 = ["X1", "X2", "X3", "X4", "X5"]
    # Case 2: extended feature set
    comb_1 = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10"]

    # Choose which feature combination to use
    selected_combination = comb_0

    dfi = pd.DataFrame()
    dfo = pd.DataFrame()

    # Collect all files in the input directory
    onlyfiles = [
        f
        for f in os.listdir(args.input_dir)
        if os.path.isfile(os.path.join(args.input_dir, f))
    ]

    for f in onlyfiles:
        file = os.path.join(args.input_dir, f)
        logging.info("Running conformal inference for file {}".format(file))

        # Load and preprocess data from file
        data = load_data(file, selected_combination)

        data = load_data(file, selected_combination)

        # Set up K-Fold cross-validation
        k_fold = KFold(n_splits=n_folds, random_state=42, shuffle=True)
        indexes = sorted(range(len(data["y"]) - 1))
        splits = k_fold.split(indexes)

        # Run cross-validation loop
        m_list = cv_loop_bc(data, splits)

        # Collect and print per-fold results
        acc_list = []
        for m in m_list:
            acc_list.append(m["accuracy"])
            print("Accuracy: {}".format(m["accuracy"]))
            print("Confusion matrix: {}".format(m["cm"]))
            print("Classification: {}".format(m["cr"]))
            print("-----")
        acc_mean = np.mean(acc_list)
        print("Mean accuracy: {}".format(acc_mean))
