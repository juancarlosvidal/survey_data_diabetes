# Cross-validation script for a weighted logistic regression baseline on simulated data.
# Uses sklearn LogisticRegression with no penalty (pure MLE) and evaluates with custom metrics.
import os
import argparse
import pandas as pd
import random
import numpy as np

import torch

# torch.use_deterministic_algorithms(True)
from metrics import classification_mean_metrics

from data_sim import load_data
from metrics import compute_metrics, compute_mean_metrics
from utils import get_device

import logging

# logging.basicConfig(format='%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s', level=logging.INFO)
logging.basicConfig(format="%(message)s", level=logging.INFO)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

from sklearn.model_selection import KFold

import statsmodels.api as sm

device = get_device()


def cv_loop_bc(data, splits):
    """
    Run K-fold cross-validation for a logistic regression model (no regularization).

    Keeps the fold model with the lowest negative log-likelihood on the training set.

    Returns:
    --------
    tuple: (best_model, mean_classification_metrics_dict)
    """
    model = None
    min_loss = np.inf
    metrics_list = []
    for train_split, test_split in splits:
        # Select the 20% of the train size as the validation set
        train_size = round(len(train_split) * 0.8)
        train_index, val_index, test_index = (
            train_split[:train_size],
            train_split[train_size:],
            test_split,
        )

        fold_model, fold_loss, fold_test_metrics = run_fold(
            data=data,
            train_split=train_index,
            val_split=val_index,
            test_split=test_index,
        )

        metrics_list.append(fold_test_metrics)

        # Keep the fold with the lowest training loss
        if fold_loss < min_loss:
            model = fold_model
            min_loss = fold_loss

    return model, classification_mean_metrics(metrics_list)


def run_fold(data, train_split, val_split, test_split):
    """
    Train a single-fold logistic regression model and evaluate it on the test split.

    Returns:
    --------
    tuple: (fitted_classifier, train_neg_log_likelihood, test_metrics_dict)
    """
    min_loss = np.inf
    best_model = None

    input, target, weight = data["x"], data["y"], data["w"]
    train_x = input[train_split]
    val_x = input[val_split]
    test_x = input[test_split]

    train_input, train_target, train_weight = (
        train_x,
        target[train_split],
        weight[train_split],
    )
    val_input, val_target, val_weight = val_x, target[val_split], weight[val_split]
    test_input, test_target, test_weight = (
        test_x,
        target[test_split],
        weight[test_split],
    )

    # Train a Logit using sklearn (more robust than statsmodels)
    from sklearn.linear_model import LogisticRegression

    # Use LogisticRegression without penalty for pure logistic regression
    clf = LogisticRegression(penalty=None, max_iter=1000, solver='lbfgs')
    clf.fit(train_input, np.ravel(train_target), sample_weight=np.ravel(train_weight))

    # Make predictions on the test set
    y_pred = clf.predict_proba(test_input)[:, 1]
    y_pred_bin = (y_pred >= 0.5).astype(int)

    # Calculate log-likelihood for train_loss (used to select the best fold)
    train_pred = clf.predict_proba(train_input)[:, 1]
    eps = 1e-12
    train_pred = np.clip(train_pred, eps, 1 - eps)
    train_target_flat = np.ravel(train_target)
    train_weight_flat = np.ravel(train_weight)
    log_likelihood = np.sum(
        (train_target_flat * np.log(train_pred) + (1 - train_target_flat) * np.log(1 - train_pred)) * train_weight_flat
    )
    train_loss = -log_likelihood  # Negative log-likelihood (lower is better)

    metrics = compute_metrics(test_weight, y_pred, test_target)

    return clf, train_loss, metrics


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

    # Selected variables
    selected_combination = comb_0

    df = pd.DataFrame()
    # Collect all files in the input directory
    onlyfiles = [
        f
        for f in os.listdir(args.input_dir)
        if os.path.isfile(os.path.join(args.input_dir, f))
    ]
    for f in onlyfiles:
        file = os.path.join(args.input_dir, f)
        logging.info("Running conformal inference for file {}".format(file))

        data = load_data(file, selected_combination)

        # Set up K-Fold cross-validation
        k_fold = KFold(n_splits=n_folds, random_state=42, shuffle=True)
        indexes = sorted(range(len(data["y"]) - 1))
        splits = k_fold.split(indexes)

        model, metrics = cv_loop_bc(data, splits)

        # Append per-file results to the output DataFrame
        result = {os.path.basename(f): metrics}
        output_df = pd.DataFrame.from_dict(result, orient="index")
        df = pd.concat([df, output_df])

    # Save aggregated results to CSV
    output_file = os.path.join(args.output_dir, "out_bc_logit.csv")
    df.to_csv(output_file)
