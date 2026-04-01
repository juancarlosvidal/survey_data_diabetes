import os
import argparse
import pandas as pd
import random
import numpy as np

from data_sim import load_data
from utils import get_device

device = get_device()

import logging

# logging.basicConfig(format='%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s', level=logging.INFO)
logging.basicConfig(format="%(message)s", level=logging.INFO)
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
    Validación cruzada con validación interna para seleccionar C.
    Devuelve:
      - lista de métricas por fold
      - métricas medias
      - mejor modelo (según test_accuracy)
    """
    fold_results = []

    best_global_model = None
    best_global_score = -np.inf

    for train_idx, test_idx in splits:
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)

        n_train = len(train_idx)
        n_train_sub = int(round(n_train * (1.0 - val_ratio)))

        inner_train_idx = train_idx[:n_train_sub]
        val_idx = train_idx[n_train_sub:]

        fold_metrics = run_fold(
            data=data,
            train_idx=inner_train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            C_grid=C_grid,
        )
        fold_results.append(fold_metrics)

        # Actualizar mejor modelo global según test_accuracy
        if fold_metrics["test_accuracy"] > best_global_score:
            best_global_score = fold_metrics["test_accuracy"]
            best_global_model = fold_metrics["model"]

    # ---- Agregación de métricas (media sobre folds) ----
    val_accs = [fr["val_accuracy"] for fr in fold_results]
    test_accs = [fr["test_accuracy"] for fr in fold_results]
    precisions = [fr["precision"] for fr in fold_results]
    recalls = [fr["recall"] for fr in fold_results]
    f1s = [fr["f1"] for fr in fold_results]

    # Confusion matrices agregadas (suma de conteos)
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
    Ejecuta un fold con:
      1) Búsqueda de C en validación.
      2) Reentrenamiento con train+valid usando el mejor C.
      3) Evaluación en test.
    """
    X = np.asarray(data["x"])
    y = np.asarray(data["y"])  # keep original shape here

    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # FORZAR 1D antes de usar sklearn
    y_train = np.ravel(y_train)
    y_val = np.ravel(y_val)
    y_test = np.ravel(y_test)

    # ---- Búsqueda de C usando el conjunto de validación ----
    best_C = None
    best_val_score = -np.inf

    for C in C_grid:
        clf = make_pipeline(
            # StandardScaler(),
            LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000),
        )
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)

        if val_acc > best_val_score:
            best_val_score = val_acc
            best_C = C

    # ---- Reentrenar con train + val usando el mejor C ----
    train_val_idx = np.concatenate([train_idx, val_idx])
    X_train_val = X[train_val_idx]
    y_train_val = y[train_val_idx]

    best_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best_C, penalty="l2", solver="lbfgs", max_iter=1000),
    )
    best_model.fit(X_train_val, y_train_val)

    # ---- Evaluación en test ----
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

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    n_folds = args.n_folds

    # Case 1
    comb_0 = ["X1", "X2", "X3", "X4", "X5"]
    # Case 1
    comb_1 = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10"]

    # Selected variables
    selected_combination = comb_0

    dfi = pd.DataFrame()
    dfo = pd.DataFrame()
    onlyfiles = [
        f
        for f in os.listdir(args.input_dir)
        if os.path.isfile(os.path.join(args.input_dir, f))
    ]
    for f in onlyfiles:
        file = os.path.join(args.input_dir, f)
        logging.info("Running conformal inference for file {}".format(file))

        data = load_data(file, selected_combination)

        data = load_data(file, selected_combination)

        k_fold = KFold(n_splits=n_folds, random_state=42, shuffle=True)
        indexes = sorted(range(len(data["y"]) - 1))
        splits = k_fold.split(indexes)

        m_list = cv_loop_bc(data, splits)

        acc_list = []
        for m in m_list:
            acc_list.append(m["accuracy"])
            print("Accuracy: {}".format(m["accuracy"]))
            print("Confusion matrix: {}".format(m["cm"]))
            print("Classification: {}".format(m["cr"]))
            print("-----")
        acc_mean = np.mean(acc_list)
        print("Mean accuracy: {}".format(acc_mean))
