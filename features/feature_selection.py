"""
features.feature_selection
===========================
Feature selection utilities for high-dimensional image descriptors.

The primary algorithm is a **pure-NumPy MRMR approximation** (Maximum
Relevance – Minimum Redundancy) that requires no external ML libraries.

Algorithm summary
-----------------
1. **Relevance** of feature *j* w.r.t. target *y* is measured as the
   absolute Pearson correlation  |ρ(Xⱼ, y)|.
2. **Redundancy** of a candidate feature *j* given an already-selected
   set *S* is the mean |ρ(Xⱼ, Xₛ)| over all *s ∈ S*.
3. At each step the feature with the highest  *relevance − redundancy*
   score is greedily added to *S*.

The implementation also exposes:

* :func:`select_features_variance`   — remove near-zero-variance features.
* :func:`select_features_correlation` — remove pairwise-redundant features.
* :func:`rank_features_relevance`    — simple relevance ranking (no
  redundancy removal); useful for fast baseline selection.
* :func:`apply_selection`            — apply a saved index list to new data.
"""

import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_Xy(X: np.ndarray, y: np.ndarray) -> None:
    """Shared guard for (X, y) pairs."""
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be np.ndarray, got {type(X).__name__!r}.")
    if not isinstance(y, np.ndarray):
        raise TypeError(f"y must be np.ndarray, got {type(y).__name__!r}.")
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (N, D), got shape {X.shape}.")
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (N,), got shape {y.shape}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must share the first dimension: "
            f"{X.shape[0]} ≠ {y.shape[0]}."
        )


def _pearson_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Compute the absolute Pearson correlation matrix between columns of A and B.

    Parameters
    ----------
    A : np.ndarray
        Shape ``(N, Da)``.
    B : np.ndarray
        Shape ``(N, Db)``.

    Returns
    -------
    np.ndarray
        Shape ``(Da, Db)`` — ``|ρ(A[:, i], B[:, j])|`` for all ``(i, j)``.
    """
    # Z-score each column
    def _zscore(M: np.ndarray) -> np.ndarray:
        std = M.std(axis=0, keepdims=True)
        std = np.where(std == 0, 1.0, std)          # avoid div-by-zero
        return (M - M.mean(axis=0, keepdims=True)) / std

    N = A.shape[0]
    Za = _zscore(A.astype(np.float64))
    Zb = _zscore(B.astype(np.float64))
    return np.abs((Za.T @ Zb) / N)                 # (Da, Db)


def _pearson_with_target(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Return ``|ρ(X[:, j], y)|`` for every feature column j.

    Parameters
    ----------
    X : np.ndarray  shape (N, D)
    y : np.ndarray  shape (N,)

    Returns
    -------
    np.ndarray  shape (D,)
    """
    relevance = _pearson_matrix(X, y.reshape(-1, 1))   # (D, 1)
    return relevance.ravel()


# ---------------------------------------------------------------------------
# 1. MRMR feature selection
# ---------------------------------------------------------------------------

def select_features_mrmr(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select the top-``k`` features using a greedy MRMR approximation.

    At each step the algorithm picks the candidate feature *j* that
    maximises::

        score(j) = relevance(j) − redundancy(j)

    where

    * ``relevance(j) = |ρ(X[:, j], y)|``  (Pearson with the target),
    * ``redundancy(j) = mean |ρ(X[:, j], X[:, s])|`` over already
      selected features *s* (0 on the first step).

    This is an *O(N · D · k)* greedy approximation of the exact MRMR
    criterion, which is NP-hard in general.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.  Should be pre-processed
        (normalised / standardised) for best results.
    y : np.ndarray
        Integer or float target array, shape ``(N,)``.
    k : int
        Number of features to select.  Must satisfy ``1 ≤ k ≤ D``.

    Returns
    -------
    selected_indices : np.ndarray
        1-D int64 array of length ``k`` containing the column indices of
        the selected features **in the order they were selected**
        (most relevant first).
    X_selected : np.ndarray
        Reduced feature matrix, shape ``(N, k)``, dtype ``float64``.

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray, or ``k`` is not int.
    ValueError
        If ``X`` is not 2-D, ``y`` is not 1-D, their first dimensions
        disagree, or ``k`` is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((100, 20))
    >>> y = (X[:, 0] + X[:, 3] + rng.standard_normal(100) * 0.1).astype(int)
    >>> idx, Xs = select_features_mrmr(X, y, k=5)
    >>> idx.shape, Xs.shape
    ((5,), (100, 5))
    """
    _validate_Xy(X, y)
    if not isinstance(k, int):
        raise TypeError(f"k must be int, got {type(k).__name__!r}.")
    N, D = X.shape
    if not (1 <= k <= D):
        raise ValueError(f"k must be in [1, {D}], got {k}.")

    X_f = X.astype(np.float64)
    y_f = y.astype(np.float64)

    # Pre-compute relevance for all features  (D,)
    relevance = _pearson_with_target(X_f, y_f)

    # Pre-compute full inter-feature correlation matrix  (D, D)
    inter_corr = _pearson_matrix(X_f, X_f)             # (D, D)

    selected: list[int] = []
    remaining = list(range(D))

    for step in range(k):
        if not selected:
            # First feature: pick highest relevance unconditionally
            best = int(np.argmax(relevance))
        else:
            # Redundancy = mean correlation with already-selected features
            sel_arr = np.array(selected, dtype=int)
            # inter_corr[candidate, selected] → mean over selected axis
            redundancy = inter_corr[np.ix_(remaining, sel_arr)].mean(axis=1)
            rel_remaining = relevance[remaining]
            scores = rel_remaining - redundancy
            best_local = int(np.argmax(scores))
            best = remaining[best_local]

        selected.append(best)
        remaining = [r for r in remaining if r != best]

    selected_indices = np.array(selected, dtype=np.int64)
    X_selected = X_f[:, selected_indices]

    return selected_indices, X_selected


# ---------------------------------------------------------------------------
# 2. Variance-based filter
# ---------------------------------------------------------------------------

def select_features_variance(
    X: np.ndarray,
    threshold: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove features whose variance falls below ``threshold``.

    Near-zero-variance features carry little discriminative information
    and can harm distance-based models (e.g. k-NN) or cause numerical
    instability in gradient methods.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    threshold : float, optional
        Minimum required variance. Features with ``var < threshold`` are
        dropped. Default is ``0.01``.

    Returns
    -------
    selected_indices : np.ndarray
        1-D int64 array of kept column indices.
    X_selected : np.ndarray
        Filtered feature matrix ``(N, len(selected_indices))``.

    Raises
    ------
    TypeError
        If ``X`` is not np.ndarray or ``threshold`` is not numeric.
    ValueError
        If ``X`` is not 2-D, ``threshold`` is negative, or all features
        are removed.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.hstack([np.ones((50, 5)), np.random.randn(50, 5)])
    >>> idx, Xs = select_features_variance(X, threshold=0.01)
    >>> idx          # first 5 constant features removed
    array([5, 6, 7, 8, 9])
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X must be a 2-D np.ndarray.")
    if not isinstance(threshold, (int, float)) or threshold < 0:
        raise ValueError(f"threshold must be a non-negative number, got {threshold!r}.")

    variances = X.astype(np.float64).var(axis=0)
    mask = variances >= threshold
    selected_indices = np.where(mask)[0].astype(np.int64)

    if len(selected_indices) == 0:
        raise ValueError(
            f"All {X.shape[1]} features were removed at threshold={threshold}. "
            "Lower the threshold."
        )

    return selected_indices, X[:, selected_indices].astype(np.float64)


# ---------------------------------------------------------------------------
# 3. Correlation-based redundancy filter
# ---------------------------------------------------------------------------

def select_features_correlation(
    X: np.ndarray,
    threshold: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove redundant features whose pairwise Pearson correlation exceeds
    ``threshold``.

    Features are evaluated in order; for each pair ``(i, j)`` with
    ``|ρ| ≥ threshold``, the feature with the *lower* index is kept and
    the higher-index duplicate is dropped.  (The ordering assumes features
    have already been sorted by relevance, e.g. via
    :func:`rank_features_relevance`.)

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    threshold : float, optional
        Correlation coefficient above which two features are considered
        redundant. Must be in ``(0, 1]``. Default is ``0.95``.

    Returns
    -------
    selected_indices : np.ndarray
        1-D int64 array of kept column indices.
    X_selected : np.ndarray
        De-correlated feature matrix ``(N, len(selected_indices))``.

    Raises
    ------
    TypeError
        If ``X`` is not np.ndarray.
    ValueError
        If ``X`` is not 2-D, or ``threshold`` is not in ``(0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> base = rng.standard_normal((100, 1))
    >>> X = np.hstack([base, base + 1e-6 * rng.standard_normal((100, 1)),
    ...                rng.standard_normal((100, 5))])
    >>> idx, Xs = select_features_correlation(X, threshold=0.99)
    >>> 1 not in idx          # second (near-duplicate) column removed
    True
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X must be a 2-D np.ndarray.")
    if not isinstance(threshold, float) or not (0.0 < threshold <= 1.0):
        raise ValueError(
            f"threshold must be a float in (0, 1], got {threshold!r}."
        )

    D = X.shape[1]
    corr = _pearson_matrix(X, X)            # (D, D) — absolute values

    dropped = set()
    for i in range(D):
        if i in dropped:
            continue
        for j in range(i + 1, D):
            if j in dropped:
                continue
            if corr[i, j] >= threshold:
                dropped.add(j)

    selected_indices = np.array(
        [i for i in range(D) if i not in dropped], dtype=np.int64
    )
    return selected_indices, X[:, selected_indices].astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Simple relevance ranking (no redundancy penalty)
# ---------------------------------------------------------------------------

def rank_features_relevance(
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rank all features by their absolute Pearson correlation with ``y``.

    This is equivalent to the MRMR first step repeated for all features
    without any redundancy penalty.  It is faster than full MRMR
    (``O(N · D)`` vs ``O(N · D · k)``) and useful as a cheap baseline or
    as a pre-filter before MRMR.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    y : np.ndarray
        Target array, shape ``(N,)``.

    Returns
    -------
    ranked_indices : np.ndarray
        Column indices sorted by descending relevance (most relevant first).
        Shape ``(D,)``, dtype ``int64``.
    relevance_scores : np.ndarray
        Absolute Pearson correlations ``|ρ(X[:, j], y)|`` in the same
        sorted order. Shape ``(D,)``, dtype ``float64``.

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray.
    ValueError
        If array shapes are incompatible.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((80, 10))
    >>> y = X[:, 7] + 0.1 * rng.standard_normal(80)
    >>> idx, scores = rank_features_relevance(X, y)
    >>> idx[0]          # feature 7 should rank first
    7
    """
    _validate_Xy(X, y)
    relevance = _pearson_with_target(
        X.astype(np.float64), y.astype(np.float64)
    )
    order = np.argsort(relevance)[::-1].astype(np.int64)
    return order, relevance[order]


# ---------------------------------------------------------------------------
# 5. Convenience: apply a saved index list to new data
# ---------------------------------------------------------------------------

def apply_selection(
    X: np.ndarray,
    selected_indices: np.ndarray,
) -> np.ndarray:
    """
    Project a feature matrix onto a previously determined index set.

    Use this to apply the indices returned by any ``select_features_*``
    function to a *held-out* validation or test set, ensuring train/test
    consistency.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    selected_indices : np.ndarray
        1-D integer array of column indices, as returned by any selector
        in this module.

    Returns
    -------
    np.ndarray
        Projected matrix, shape ``(N, len(selected_indices))``,
        dtype ``float64``.

    Raises
    ------
    TypeError
        If ``X`` or ``selected_indices`` are not np.ndarray.
    ValueError
        If ``X`` is not 2-D, ``selected_indices`` is not 1-D, or any
        index is out of range for ``X``.

    Examples
    --------
    >>> import numpy as np
    >>> X_train = np.random.randn(80, 50)
    >>> X_test  = np.random.randn(20, 50)
    >>> y_train = np.random.randint(0, 3, 80)
    >>> idx, _ = select_features_mrmr(X_train, y_train, k=10)
    >>> X_test_sel = apply_selection(X_test, idx)
    >>> X_test_sel.shape
    (20, 10)
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X must be a 2-D np.ndarray.")
    if not isinstance(selected_indices, np.ndarray) or selected_indices.ndim != 1:
        raise ValueError("selected_indices must be a 1-D np.ndarray.")

    D = X.shape[1]
    if selected_indices.max() >= D or selected_indices.min() < 0:
        raise ValueError(
            f"selected_indices values must be in [0, {D - 1}], "
            f"got range [{selected_indices.min()}, {selected_indices.max()}]."
        )

    return X[:, selected_indices].astype(np.float64)


# ---------------------------------------------------------------------------
# 6. Combined pipeline
# ---------------------------------------------------------------------------

def feature_selection_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k_mrmr: int,
    variance_threshold: float = 0.001,
    correlation_threshold: float = 0.97,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full three-stage feature selection pipeline:

    1. **Variance filter** — drop near-constant features.
    2. **Correlation filter** — drop pairwise-redundant features.
    3. **MRMR selection** — greedily pick the top-``k_mrmr`` features.

    The same column indices derived from ``X_train`` are applied to
    ``X_test`` to prevent data leakage.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix, shape ``(N_train, D)``.
    y_train : np.ndarray
        Training labels, shape ``(N_train,)``.
    X_test : np.ndarray
        Test feature matrix, shape ``(N_test, D)``.  Must have the same
        number of columns as ``X_train``.
    k_mrmr : int
        Final number of features to retain after MRMR.
    variance_threshold : float, optional
        Passed to :func:`select_features_variance`. Default is ``0.001``.
    correlation_threshold : float, optional
        Passed to :func:`select_features_correlation`. Default is ``0.97``.
    verbose : bool, optional
        Print progress and dimensionality at each stage. Default is ``True``.

    Returns
    -------
    X_train_sel : np.ndarray
        Selected training features, shape ``(N_train, k_mrmr)``.
    X_test_sel : np.ndarray
        Selected test features, shape ``(N_test, k_mrmr)``.
    final_indices : np.ndarray
        Column indices in the **original** space corresponding to the
        ``k_mrmr`` retained features.

    Raises
    ------
    TypeError / ValueError
        Propagated from the individual selection functions.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(7)
    >>> X_tr = rng.standard_normal((120, 40))
    >>> y_tr = rng.integers(0, 3, 120)
    >>> X_te = rng.standard_normal((30, 40))
    >>> tr, te, idx = feature_selection_pipeline(X_tr, y_tr, X_te,
    ...                                          k_mrmr=10, verbose=False)
    >>> tr.shape, te.shape, idx.shape
    ((120, 10), (30, 10), (10,))
    """
    D_orig = X_train.shape[1]
    if verbose:
        print(f"[selection] Starting with D={D_orig} features.")

    # Stage 1 — variance filter
    var_idx, X_tr_v = select_features_variance(X_train, threshold=variance_threshold)
    X_te_v = apply_selection(X_test, var_idx)
    if verbose:
        print(f"[selection] After variance filter:    D={len(var_idx)}")

    # Stage 2 — correlation filter (applied on variance-filtered data)
    corr_idx_local, X_tr_c = select_features_correlation(
        X_tr_v, threshold=correlation_threshold
    )
    X_te_c = apply_selection(X_te_v, corr_idx_local)
    corr_idx_global = var_idx[corr_idx_local]   # map back to original space
    if verbose:
        print(f"[selection] After correlation filter: D={len(corr_idx_local)}")

    # Clamp k_mrmr to remaining feature count
    k_effective = min(k_mrmr, X_tr_c.shape[1])
    if k_effective < k_mrmr and verbose:
        print(
            f"[selection] WARNING: only {X_tr_c.shape[1]} features remain; "
            f"clamping k_mrmr from {k_mrmr} to {k_effective}."
        )

    # Stage 3 — MRMR
    mrmr_idx_local, X_tr_sel = select_features_mrmr(X_tr_c, y_train, k=k_effective)
    X_te_sel = apply_selection(X_te_c, mrmr_idx_local)
    final_indices = corr_idx_global[mrmr_idx_local]

    if verbose:
        print(
            f"[selection] After MRMR:                D={k_effective} "
            f"(original indices: {final_indices.tolist()})"
        )

    return X_tr_sel, X_te_sel, final_indices