"""
models.knn
==========
K-Nearest Neighbours classifier implemented from scratch with NumPy.

Public API
----------
compute_distance   — pairwise distance matrix between two point sets.
knn_predict        — predict labels for a test set given a training set.
knn_accuracy       — classification accuracy shorthand.
cross_validate_knn — k-fold cross-validation to tune ``k``.
"""

import numpy as np
from .utils import _check_array, accuracy_score


# ---------------------------------------------------------------------------
# Distance computation
# ---------------------------------------------------------------------------

def compute_distance(
    X1: np.ndarray,
    X2: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute a pairwise distance matrix between two sets of vectors.

    Uses fully vectorised NumPy broadcasting — no Python loops.

    Parameters
    ----------
    X1 : np.ndarray
        First point set, shape ``(N1, D)``.
    X2 : np.ndarray
        Second point set, shape ``(N2, D)``.
    metric : str, optional
        Distance function.  Supported values:

        ``"euclidean"``
            L2 norm: ``√Σ(a_i − b_i)²``.  Implemented via the
            expansion ``|a−b|² = |a|² + |b|² − 2·aᵀb`` for speed.
        ``"manhattan"``
            L1 norm: ``Σ|a_i − b_i|``.
        ``"cosine"``
            ``1 − (a·b)/(|a|·|b|)``.  Clipped to ``[0, 2]``.

        Default is ``"euclidean"``.

    Returns
    -------
    np.ndarray
        Distance matrix of shape ``(N1, N2)`` where entry ``[i, j]`` is
        the distance from ``X1[i]`` to ``X2[j]``.

    Raises
    ------
    TypeError
        If ``X1`` or ``X2`` are not np.ndarray.
    ValueError
        If arrays are not 2-D, feature dimensions disagree, or ``metric``
        is not recognised.

    Examples
    --------
    >>> import numpy as np
    >>> X1 = np.array([[0., 0.], [1., 0.]])
    >>> X2 = np.array([[1., 0.], [0., 1.]])
    >>> compute_distance(X1, X2, metric="euclidean")
    array([[1.        , 1.        ],
           [0.        , 1.41421356]])
    """
    _check_array(X1, "X1", ndim=2)
    _check_array(X2, "X2", ndim=2)
    if X1.shape[1] != X2.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X1 has D={X1.shape[1]}, "
            f"X2 has D={X2.shape[1]}."
        )
    _METRICS = ("euclidean", "manhattan", "cosine")
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}.")

    A = X1.astype(np.float64)
    B = X2.astype(np.float64)

    if metric == "euclidean":
        # Numerically stable: clip small negatives from floating-point errors
        sq_A = (A * A).sum(axis=1, keepdims=True)   # (N1, 1)
        sq_B = (B * B).sum(axis=1, keepdims=True).T  # (1, N2)
        dist_sq = sq_A + sq_B - 2.0 * (A @ B.T)
        return np.sqrt(np.clip(dist_sq, 0.0, None))

    elif metric == "manhattan":
        # Memory-efficient: iterate over test points in chunks
        N1, N2 = A.shape[0], B.shape[0]
        dist = np.empty((N1, N2), dtype=np.float64)
        chunk = max(1, 512 * 1024 * 1024 // (N2 * A.shape[1] * 8))  # ~512 MB cap
        for start in range(0, N1, chunk):
            end = min(start + chunk, N1)
            # (chunk, 1, D) - (1, N2, D) → (chunk, N2, D) → sum → (chunk, N2)
            dist[start:end] = np.abs(
                A[start:end, np.newaxis, :] - B[np.newaxis, :, :]
            ).sum(axis=2)
        return dist

    else:  # cosine
        norm_A = np.linalg.norm(A, axis=1, keepdims=True)
        norm_B = np.linalg.norm(B, axis=1, keepdims=True)
        # Avoid division by zero for zero vectors
        norm_A = np.where(norm_A == 0, 1.0, norm_A)
        norm_B = np.where(norm_B == 0, 1.0, norm_B)
        cos_sim = (A / norm_A) @ (B / norm_B).T
        return np.clip(1.0 - cos_sim, 0.0, 2.0)


# ---------------------------------------------------------------------------
# Core predictor
# ---------------------------------------------------------------------------

def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 3,
    metric: str = "euclidean",
    weights: str = "uniform",
) -> np.ndarray:
    """
    Predict class labels for ``X_test`` using K-Nearest Neighbours.

    Algorithm
    ---------
    For each test sample:

    1. Compute distances to all training samples via :func:`compute_distance`.
    2. Select the ``k`` nearest neighbours.
    3. **Uniform weighting** — majority vote (ties broken by smallest label).
       **Distance weighting** — votes weighted by ``1 / (dist + ε)``.

    Parameters
    ----------
    X_train : np.ndarray
        Training features, shape ``(N_train, D)``.
    y_train : np.ndarray
        Training labels, shape ``(N_train,)``.  Must be non-negative integers.
    X_test : np.ndarray
        Test features, shape ``(N_test, D)``.
    k : int, optional
        Number of neighbours. Must satisfy ``1 ≤ k ≤ N_train``.
        Default is ``3``.
    metric : str, optional
        Distance metric passed to :func:`compute_distance`.
        Default is ``"euclidean"``.
    weights : str, optional
        ``"uniform"``  — one vote per neighbour.
        ``"distance"`` — weight each vote by ``1 / (dist + 1e-8)``.
        Default is ``"uniform"``.

    Returns
    -------
    np.ndarray
        Predicted class labels, shape ``(N_test,)``, dtype ``int64``.

    Raises
    ------
    TypeError
        If any array argument is not np.ndarray, or ``k`` is not int.
    ValueError
        If shapes are incompatible, ``k`` is out of range, or ``metric``
        / ``weights`` values are not recognised.

    Examples
    --------
    >>> import numpy as np
    >>> X_train = np.array([[0.,0.],[1.,0.],[0.,1.],[2.,2.]])
    >>> y_train = np.array([0, 0, 0, 1])
    >>> X_test  = np.array([[0.1, 0.1], [1.9, 1.9]])
    >>> knn_predict(X_train, y_train, X_test, k=3)
    array([0, 1])
    """
    _check_array(X_train, "X_train", ndim=2)
    _check_array(y_train, "y_train", ndim=1)
    _check_array(X_test,  "X_test",  ndim=2)

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"X_train ({X_train.shape[0]}) and y_train ({y_train.shape[0]}) "
            "must have the same number of rows."
        )
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_train D={X_train.shape[1]}, "
            f"X_test D={X_test.shape[1]}."
        )
    if not isinstance(k, int) or not (1 <= k <= X_train.shape[0]):
        raise ValueError(
            f"k must be an int in [1, {X_train.shape[0]}], got {k!r}."
        )
    if weights not in ("uniform", "distance"):
        raise ValueError(
            f"weights must be 'uniform' or 'distance', got {weights!r}."
        )

    num_classes = int(y_train.max()) + 1
    y_int = y_train.astype(np.int64)

    # Full distance matrix  (N_test, N_train)
    dist_matrix = compute_distance(X_test, X_train, metric=metric)

    # Indices of k nearest neighbours — shape (N_test, k)
    knn_indices = np.argpartition(dist_matrix, kth=k, axis=1)[:, :k]

    N_test = X_test.shape[0]
    predictions = np.empty(N_test, dtype=np.int64)

    for i in range(N_test):
        nn_labels = y_int[knn_indices[i]]            # (k,)

        if weights == "uniform":
            # Vectorised histogram vote
            vote_counts = np.bincount(nn_labels, minlength=num_classes)
            predictions[i] = np.argmax(vote_counts)

        else:  # distance weighting
            nn_dists = dist_matrix[i, knn_indices[i]]        # (k,)
            nn_weights = 1.0 / (nn_dists + 1e-8)
            vote_counts = np.zeros(num_classes, dtype=np.float64)
            np.add.at(vote_counts, nn_labels, nn_weights)
            predictions[i] = np.argmax(vote_counts)

    return predictions


# ---------------------------------------------------------------------------
# Accuracy shorthand
# ---------------------------------------------------------------------------

def knn_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute classification accuracy for a KNN prediction.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth integer labels, shape ``(N,)``.
    y_pred : np.ndarray
        Predicted integer labels, shape ``(N,)``.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Raises
    ------
    TypeError / ValueError
        If inputs are not 1-D arrays of equal length.

    Examples
    --------
    >>> import numpy as np
    >>> knn_accuracy(np.array([0,1,2,1]), np.array([0,1,1,1]))
    0.75
    """
    return accuracy_score(y_true, y_pred)


# ---------------------------------------------------------------------------
# Cross-validation helper
# ---------------------------------------------------------------------------

def cross_validate_knn(
    X: np.ndarray,
    y: np.ndarray,
    k_values: list,
    n_folds: int = 5,
    metric: str = "euclidean",
    weights: str = "uniform",
    seed: int = 42,
) -> dict:
    """
    K-fold cross-validation to select the best ``k`` for KNN.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    y : np.ndarray
        Label vector, shape ``(N,)``.
    k_values : list of int
        Candidate values of ``k`` to evaluate.
    n_folds : int, optional
        Number of cross-validation folds. Default is ``5``.
    metric : str, optional
        Distance metric. Default is ``"euclidean"``.
    weights : str, optional
        Voting scheme. Default is ``"uniform"``.
    seed : int, optional
        Shuffle seed. Default is ``42``.

    Returns
    -------
    dict with keys:
        ``"best_k"``       : int — the ``k`` with highest mean CV accuracy.
        ``"best_acc"``     : float — mean accuracy for the best ``k``.
        ``"all_results"``  : dict mapping each ``k`` → list of fold accuracies.

    Raises
    ------
    TypeError / ValueError
        For invalid inputs.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((60, 4))
    >>> y = (X[:, 0] > 0).astype(int)
    >>> result = cross_validate_knn(X, y, k_values=[1, 3, 5], n_folds=3)
    >>> result["best_k"] in [1, 3, 5]
    True
    """
    _check_array(X, "X", ndim=2)
    _check_array(y, "y", ndim=1)
    if not isinstance(k_values, list) or len(k_values) == 0:
        raise ValueError("k_values must be a non-empty list of ints.")
    if not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"n_folds must be an int ≥ 2, got {n_folds!r}.")

    N = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)

    all_results: dict = {k: [] for k in k_values}

    for fold_i in range(n_folds):
        val_idx   = folds[fold_i]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fold_i])

        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        for k in k_values:
            k_eff = min(k, X_tr.shape[0])
            preds = knn_predict(X_tr, y_tr, X_va, k=k_eff, metric=metric, weights=weights)
            all_results[k].append(accuracy_score(y_va, preds))

    mean_accs = {k: float(np.mean(v)) for k, v in all_results.items()}
    best_k    = max(mean_accs, key=mean_accs.__getitem__)

    return {
        "best_k":      best_k,
        "best_acc":    mean_accs[best_k],
        "mean_acc":    mean_accs,
        "all_results": all_results,
    }