import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.utils import compute_class_weight


class CustomDataset(Dataset):
    def __init__(self, x, y, w):
        self.x = x
        self.y = y
        self.w = w

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        xt = torch.from_numpy(self.x[idx, :])
        yt = torch.from_numpy(self.y[idx])
        wt = torch.from_numpy(self.w[idx])
        return xt, yt, wt


def num_to_onehot(sample):
    # Get unique values
    if len(sample.shape) > 1:
        sample = np.squeeze(sample)
    categories = np.sort(np.unique(sample))
    new_array = np.zeros((sample.shape[0], len(categories)))
    for s in range(len(categories)):
        index = sample == categories[s]
        new_array[index, s] = 1
    return new_array


def normalize_column(column):
    min_c = column.min()
    max_c = column.max()
    eps = np.finfo(float).eps
    feature_vector = (column.values - min_c) / (max_c - min_c + eps)
    return feature_vector


def normalize_value(value, column):
    """
    Normaliza un valor individual usando los parámetros de una columna.

    Parameters:
    -----------
    value : float
        Valor original a normalizar
    column : pd.Series o np.array
        Columna de referencia para obtener min/max

    Returns:
    --------
    float : valor normalizado (0-1)
    """
    min_c = column.min()
    max_c = column.max()
    eps = np.finfo(float).eps
    normalized = (value - min_c) / (max_c - min_c + eps)
    return normalized


def denormalize_value(normalized_value, column):
    """
    Desnormaliza un valor (revierte la normalización).

    Parameters:
    -----------
    normalized_value : float
        Valor normalizado (0-1)
    column : pd.Series o np.array
        Columna de referencia para obtener min/max

    Returns:
    --------
    float : valor original
    """
    min_c = column.min()
    max_c = column.max()
    eps = np.finfo(float).eps
    original = normalized_value * (max_c - min_c + eps) + min_c
    return original
