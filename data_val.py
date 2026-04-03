# Data loader for validation datasets (reduced NHANES variable set, uniform weights).
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.utils import compute_class_weight

from data import normalize_column, num_to_onehot


def load_data(file, variables, output_var):
    """
    Load a validation CSV file with a reduced NHANES variable set and uniform sample weights.

    Continuous variables are min-max normalized; categorical variables are one-hot encoded.
    Unlike data_real.py, all sample weights are set to 1 (no survey weighting).

    Parameters:
    -----------
    file : str
        Path to the CSV file.
    variables : list of str
        Subset of supported variable codes to use as features.
    output_var : str
        Name of the target column.

    Returns:
    --------
    dict with keys: 'seqn', 'x', 'x_norm', 'y', 'w', 'z', 'sigma', 'colnames'
    """
    # Load csv
    df = pd.read_csv(file, index_col=0)

    L = []       # Raw (unnormalized) features
    L_norm = []  # Normalized features
    colnames = []

    # Supported continuous variables (subset used for validation)
    int_variables = [
        "RIDAGEYR.x",
        "BMXHT",
        "BMXWT",
        "BMXBMI",
        "BMXWAIST",
        "BPXDI1",
        "BPXSY1",
        "BPXPLS",
        "LBDSCHSI_43",
        "LBXSTR_43",
        "LBXSGL_43",
        "LBXGH_39",
    ]

    # Supported categorical variables
    cat_variables = [
        "RIAGENDR",
    ]

    all_variables = int_variables + cat_variables

    for i, c in enumerate(variables):
        assert c in all_variables, "Variable {} not included".format(c)

        if c in int_variables:
            feature_vector = df[c].values
            L.extend([np.expand_dims(feature_vector, 1)])
            # Normalize to 0-1 range
            feature_vector = normalize_column(df[c])
            L_norm.extend([np.expand_dims(feature_vector, 1)])
            colnames.extend([c])

        elif c in cat_variables:
            # One-hot encoding for categorical variables
            feature_vector = num_to_onehot(df[c].to_numpy())
            L.extend([feature_vector])
            L_norm.extend([feature_vector])
            for j in range(feature_vector.shape[1]):
                colnames.extend([c + "_" + str(j)])

    seqn = df["SEQN"].to_numpy()
    x = np.hstack(L).astype("float32")
    x_norm = np.hstack(L_norm).astype("float32")
    y = df[output_var].values.astype("float32").reshape(-1, 1)  # nn.BCELoss()
    # Use uniform weights (no survey weighting for validation)
    # w = 1 / df["wtmec4yr_adj_norm"].values.astype("float32").reshape(-1, 1)
    w = np.ones((len(df), 1), dtype="float32")

    # Random noise term for conformal inference
    # z = np.random.uniform(0, 1, len(y)).reshape(-1, 1)
    z = np.random.standard_normal(len(y)).reshape(-1, 1)
    sigma = 0.01  # Noise scale

    # scaler = StandardScaler()
    # x = scaler.fit_transform(x)

    data = {
        "seqn": seqn,
        "x": x,
        "x_norm": x_norm,
        "y": y,
        "w": w,
        "z": z,
        "sigma": sigma,
        "colnames": colnames,
    }

    return data
