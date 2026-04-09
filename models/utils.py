"""
models.utils
============
Shared utilities for the ML model modules:
one-hot encoding, train/test splitting, normalisation, and evaluation helpers.
All implemented with NumPy only — no scikit-learn or external ML libraries.
"""

import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _check_array(arr: np.ndarray, name: str, ndim: int = None) -> None:
    """Raise informative errors for invalid array inputs."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be np.ndarray, got {type(arr).__name__!r}.")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}.")


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def one_hot_encode(y: np.ndarray, num_classes: int = None) -> np.ndarray:
    """
    Convert an integer label vector into a one-hot encoded matrix.

    Parameters
    ----------
    y : np.ndarray
        1-D integer array of class labels, shape ``(N,)``.
        Labels must be non-negative integers starting from 0.
    num_classes : int or None, optional
        Total number of classes ``C``.  When ``None`` (default),
        ``C = max(y) + 1`` is inferred automatically.

    Returns
    -------
    np.ndarray
        Boolean / float64 matrix of shape ``(N, C)`` where
        ``out[i, y[i]] = 1`` and all other entries are 0.

    Raises
    ------
    TypeError
        If ``y`` is not a np.ndarray.
    ValueError
        If ``y`` is not 1-D, contains negative values, or ``num_classes``
        is less than ``max(y) + 1``.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([0, 2, 1, 2])
    >>> one_hot_encode(y, num_classes=3)
    array([[1., 0., 0.],
           [0., 0., 1.],
           [0., 1., 0.],
           [0., 0., 1.]])
    """
    _check_array(y, "y", ndim=1)
    if y.min() < 0:
        raise ValueError("Labels must be non-negative integers.")

    C = int(y.max()) + 1 if num_classes is None else int(num_classes)
    if C < int(y.max()) + 1:
        raise ValueError(
            f"num_classes={C} is less than max(y)+1={int(y.max())+1}."
        )

    N = y.shape[0]
    out = np.zeros((N, C), dtype=np.float64)
    out[np.arange(N), y.astype(int)] = 1.0
    return out


def decode_one_hot(Y: np.ndarray) -> np.ndarray:
    """
    Convert a one-hot matrix back to an integer label vector.

    Parameters
    ----------
    Y : np.ndarray
        2-D array of shape ``(N, C)``.

    Returns
    -------
    np.ndarray
        1-D int64 array of shape ``(N,)``.

    Raises
    ------
    TypeError / ValueError
        If ``Y`` is not a 2-D np.ndarray.
    """
    _check_array(Y, "Y", ndim=2)
    return np.argmax(Y, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.2,
    shuffle: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split feature matrix and label vector into train and test subsets.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    y : np.ndarray
        Label vector, shape ``(N,)``.
    test_ratio : float, optional
        Fraction of samples reserved for the test set. Must be in ``(0, 1)``.
        Default is ``0.2``.
    shuffle : bool, optional
        Whether to shuffle before splitting. Default is ``True``.
    seed : int, optional
        Random seed for reproducibility. Default is ``42``.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Four arrays with the training and test portions.

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray.
    ValueError
        If shapes are incompatible or ``test_ratio`` is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(20).reshape(10, 2).astype(float)
    >>> y = np.arange(10)
    >>> Xtr, Xte, ytr, yte = train_test_split(X, y, test_ratio=0.3)
    >>> Xtr.shape, Xte.shape
    ((7, 2), (3, 2))
    """
    _check_array(X, "X", ndim=2)
    _check_array(y, "y", ndim=1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must share first dimension: {X.shape[0]} ≠ {y.shape[0]}."
        )
    if not isinstance(test_ratio, float) or not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be float in (0, 1), got {test_ratio!r}.")

    N = X.shape[0]
    idx = np.arange(N)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)

    split = int(N * (1.0 - test_ratio))
    tr, te = idx[:split], idx[split:]
    return X[tr], X[te], y[tr], y[te]


# ---------------------------------------------------------------------------
# Normalisation (train-fit, test-apply pattern)
# ---------------------------------------------------------------------------

def fit_normalizer(X: np.ndarray, method: str = "minmax") -> dict:
    """
    Compute normalisation parameters from a training set.

    Parameters
    ----------
    X : np.ndarray
        Training feature matrix, shape ``(N, D)``.
    method : str, optional
        ``"minmax"``  — scale each feature to ``[0, 1]``.
        ``"zscore"``  — zero mean, unit variance per feature.
        Default is ``"minmax"``.

    Returns
    -------
    dict
        Parameter dictionary to pass to :func:`apply_normalizer`.

    Raises
    ------
    TypeError / ValueError
        For invalid inputs.
    """
    _check_array(X, "X", ndim=2)
    if method not in ("minmax", "zscore"):
        raise ValueError(f"method must be 'minmax' or 'zscore', got {method!r}.")

    params: dict = {"method": method}
    Xf = X.astype(np.float64)

    if method == "minmax":
        params["min"] = Xf.min(axis=0)
        params["max"] = Xf.max(axis=0)
        params["range"] = np.where(
            params["max"] - params["min"] == 0, 1.0,
            params["max"] - params["min"]
        )
    else:  # zscore
        params["mean"] = Xf.mean(axis=0)
        params["std"]  = np.where(Xf.std(axis=0) == 0, 1.0, Xf.std(axis=0))

    return params


def apply_normalizer(X: np.ndarray, params: dict) -> np.ndarray:
    """
    Apply pre-fitted normalisation parameters to any split.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    params : dict
        Dictionary returned by :func:`fit_normalizer`.

    Returns
    -------
    np.ndarray
        Normalised ``float64`` array, same shape as ``X``.

    Raises
    ------
    TypeError / ValueError
        For invalid inputs.
    """
    _check_array(X, "X", ndim=2)
    if not isinstance(params, dict) or "method" not in params:
        raise ValueError("params must be a dict returned by fit_normalizer().")

    Xf = X.astype(np.float64)
    if params["method"] == "minmax":
        return (Xf - params["min"]) / params["range"]
    else:
        return (Xf - params["mean"]) / params["std"]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute classification accuracy.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth integer labels, shape ``(N,)``.
    y_pred : np.ndarray
        Predicted integer labels, shape ``(N,)``.

    Returns
    -------
    float
        Fraction of correctly classified samples in ``[0, 1]``.

    Raises
    ------
    TypeError / ValueError
        If inputs are not 1-D arrays of equal length.
    """
    _check_array(y_true, "y_true", ndim=1)
    _check_array(y_pred, "y_pred", ndim=1)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape: "
            f"{y_true.shape} ≠ {y_pred.shape}."
        )
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = None) -> np.ndarray:
    """
    Compute a ``C × C`` confusion matrix.

    ``matrix[i, j]`` = number of samples whose true label is ``i``
    and whose predicted label is ``j``.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels, shape ``(N,)``.
    y_pred : np.ndarray
        Predicted labels, shape ``(N,)``.
    num_classes : int or None, optional
        Number of classes. Inferred from data when ``None``.

    Returns
    -------
    np.ndarray
        Integer matrix of shape ``(C, C)``.

    Raises
    ------
    TypeError / ValueError
        For incompatible inputs.
    """
    _check_array(y_true, "y_true", ndim=1)
    _check_array(y_pred, "y_pred", ndim=1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    C = num_classes if num_classes is not None else int(max(y_true.max(), y_pred.max())) + 1
    matrix = np.zeros((C, C), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        matrix[t, p] += 1
    return matrix


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list = None,
) -> str:
    """
    Build a text classification report with per-class precision, recall, F1.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels, shape ``(N,)``.
    y_pred : np.ndarray
        Predicted labels, shape ``(N,)``.
    class_names : list of str or None, optional
        Human-readable names for each class index.

    Returns
    -------
    str
        Formatted report string (print-ready).

    Raises
    ------
    TypeError / ValueError
        For incompatible inputs.
    """
    _check_array(y_true, "y_true", ndim=1)
    _check_array(y_pred, "y_pred", ndim=1)

    C = int(max(y_true.max(), y_pred.max())) + 1
    cm = confusion_matrix(y_true, y_pred, num_classes=C)

    if class_names is None:
        class_names = [str(i) for i in range(C)]

    col_w = max(max(len(n) for n in class_names), 10)
    header = f"{'Class':<{col_w}}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}  {'Support':>8}"
    lines = [header, "-" * len(header)]

    precisions, recalls, f1s, supports = [], [], [], []
    for i in range(C):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec); recalls.append(rec)
        f1s.append(f1);          supports.append(support)

        name = class_names[i] if i < len(class_names) else str(i)
        lines.append(
            f"{name:<{col_w}}  {prec:>10.4f}  {rec:>10.4f}  {f1:>10.4f}  {support:>8d}"
        )

    total = sum(supports)
    macro_p = float(np.mean(precisions))
    macro_r = float(np.mean(recalls))
    macro_f = float(np.mean(f1s))
    acc      = accuracy_score(y_true, y_pred)

    lines += [
        "-" * len(header),
        f"{'Macro avg':<{col_w}}  {macro_p:>10.4f}  {macro_r:>10.4f}  {macro_f:>10.4f}  {total:>8d}",
        "",
        f"Accuracy: {acc:.4f}  ({int(np.sum(y_true == y_pred))}/{total})",
    ]
    return "\n".join(lines)