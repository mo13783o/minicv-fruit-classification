"""
models.softmax
==============
Multiclass Softmax Regression (multinomial logistic regression) trained
via mini-batch gradient descent with optional L2 regularisation.

All operations use NumPy only — no scikit-learn, no PyTorch.

Public API
----------
softmax               — numerically stable softmax.
cross_entropy_loss    — mean cross-entropy with optional L2 term.
train_softmax         — full training loop; returns weights + history.
predict_softmax       — argmax prediction from raw features.
predict_proba_softmax — class probability matrix.
"""

import numpy as np
from .utils import _check_array, one_hot_encode, accuracy_score


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def softmax(z: np.ndarray) -> np.ndarray:
    """
    Compute the numerically stable row-wise softmax of a 2-D score matrix.

    The standard formula ``exp(z) / Σ exp(z)`` overflows for large ``z``.
    Stability is achieved by subtracting the row maximum before exponentiation:
    ``exp(z − max(z)) / Σ exp(z − max(z))``.

    Parameters
    ----------
    z : np.ndarray
        Logit matrix, shape ``(N, C)`` where N is batch size and C is the
        number of classes.

    Returns
    -------
    np.ndarray
        Probability matrix, shape ``(N, C)``.  Rows sum to 1.

    Raises
    ------
    TypeError
        If ``z`` is not np.ndarray.
    ValueError
        If ``z`` is not 2-D.

    Examples
    --------
    >>> import numpy as np
    >>> z = np.array([[1., 2., 3.], [1000., 1001., 1002.]])
    >>> p = softmax(z)
    >>> np.allclose(p.sum(axis=1), 1.0)
    True
    """
    _check_array(z, "z", ndim=2)
    z = z.astype(np.float64)
    # Subtract row-max for numerical stability (result unchanged mathematically)
    shifted = z - z.max(axis=1, keepdims=True)
    exp_z   = np.exp(shifted)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def cross_entropy_loss(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    W: np.ndarray = None,
    lambda_reg: float = 0.0,
    eps: float = 1e-12,
) -> float:
    """
    Compute the mean cross-entropy loss with optional L2 weight regularisation.

    .. math::
        \\mathcal{L} = -\\frac{1}{N} \\sum_{i=1}^{N}
                       \\sum_{c=1}^{C} y_{ic} \\log(\\hat{p}_{ic})
                     + \\frac{\\lambda}{2N} \\|W\\|_F^2

    Parameters
    ----------
    y_true : np.ndarray
        One-hot encoded ground-truth matrix, shape ``(N, C)``.
    y_pred_proba : np.ndarray
        Predicted probability matrix from :func:`softmax`, shape ``(N, C)``.
    W : np.ndarray or None, optional
        Weight matrix for L2 regularisation, shape ``(D, C)``.
        When ``None`` no regularisation term is added.
    lambda_reg : float, optional
        L2 regularisation strength. Default is ``0.0`` (no regularisation).
    eps : float, optional
        Small value clipped into ``y_pred_proba`` to prevent ``log(0)``.
        Default is ``1e-12``.

    Returns
    -------
    float
        Scalar loss value ≥ 0.

    Raises
    ------
    TypeError
        If ``y_true`` or ``y_pred_proba`` are not np.ndarray.
    ValueError
        If shapes are incompatible.

    Examples
    --------
    >>> import numpy as np
    >>> y_oh  = np.array([[1., 0.], [0., 1.]])
    >>> proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    >>> round(cross_entropy_loss(y_oh, proba), 4)
    0.1643
    """
    _check_array(y_true,      "y_true",      ndim=2)
    _check_array(y_pred_proba, "y_pred_proba", ndim=2)
    if y_true.shape != y_pred_proba.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred_proba {y_pred_proba.shape} "
            "must have the same shape."
        )

    N = y_true.shape[0]
    proba_clipped = np.clip(y_pred_proba, eps, 1.0 - eps)
    ce = -np.sum(y_true * np.log(proba_clipped)) / N

    if W is not None and lambda_reg > 0.0:
        ce += (lambda_reg / (2.0 * N)) * np.sum(W * W)

    return float(ce)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_softmax(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.01,
    epochs: int = 100,
    lambda_reg: float = 0.0,
    batch_size: int = None,
    seed: int = 42,
    verbose: bool = True,
    verbose_every: int = 10,
    patience: int = None,
    min_delta: float = 1e-6,
) -> dict:
    """
    Train a Softmax Regression model via mini-batch gradient descent.

    Model
    -----
    * Logits:        ``Z = X @ W + b``   (shape ``N × C``)
    * Probabilities: ``P = softmax(Z)``
    * Gradient (w.r.t. W): ``Xᵀ(P − Y) / N  +  λW/N``
    * Gradient (w.r.t. b): ``mean(P − Y, axis=0)``

    Parameters
    ----------
    X : np.ndarray
        Training feature matrix, shape ``(N, D)``.
    y : np.ndarray
        Integer label vector, shape ``(N,)``.
    lr : float, optional
        Learning rate (step size). Default is ``0.01``.
    epochs : int, optional
        Number of full passes over the training data. Default is ``100``.
    lambda_reg : float, optional
        L2 regularisation coefficient (≥ 0). Default is ``0.0``.
    batch_size : int or None, optional
        Mini-batch size.  ``None`` → full-batch gradient descent.
        Default is ``None``.
    seed : int, optional
        Random seed for weight initialisation and batch shuffling.
        Default is ``42``.
    verbose : bool, optional
        Print loss and accuracy every ``verbose_every`` epochs.
        Default is ``True``.
    verbose_every : int, optional
        Print frequency when ``verbose=True``. Default is ``10``.
    patience : int or None, optional
        Early-stopping patience (number of epochs without improvement).
        ``None`` disables early stopping. Default is ``None``.
    min_delta : float, optional
        Minimum loss improvement to reset early-stopping counter.
        Default is ``1e-6``.

    Returns
    -------
    dict with keys:
        ``"W"``           : np.ndarray ``(D, C)`` — trained weight matrix.
        ``"b"``           : np.ndarray ``(C,)``   — trained bias vector.
        ``"loss_history"`` : list of float — loss recorded each epoch.
        ``"acc_history"``  : list of float — training accuracy each epoch.
        ``"epochs_run"``   : int — actual epochs completed (early stopping).

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray, or hyperparameters have wrong
        types.
    ValueError
        If shapes are incompatible or hyperparameters are out of range.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 10))
    >>> y = rng.integers(0, 3, 200)
    >>> result = train_softmax(X, y, lr=0.1, epochs=50, verbose=False)
    >>> result["W"].shape
    (10, 3)
    >>> result["b"].shape
    (3,)
    """
    # ── Input validation ────────────────────────────────────────────────────
    _check_array(X, "X", ndim=2)
    _check_array(y, "y", ndim=1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X ({X.shape[0]}) and y ({y.shape[0]}) must have the same N."
        )
    for name, val in [("lr", lr), ("lambda_reg", lambda_reg)]:
        if not isinstance(val, (int, float)) or val < 0:
            raise ValueError(f"{name} must be a non-negative number, got {val!r}.")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive int, got {epochs!r}.")

    N, D   = X.shape
    C      = int(y.max()) + 1
    X_f    = X.astype(np.float64)
    Y_oh   = one_hot_encode(y, num_classes=C)          # (N, C)

    bs = N if batch_size is None else int(batch_size)
    if bs < 1 or bs > N:
        raise ValueError(f"batch_size must be in [1, {N}], got {bs}.")

    # ── Weight initialisation (Xavier / Glorot) ──────────────────────────────
    rng  = np.random.default_rng(seed)
    std  = np.sqrt(2.0 / (D + C))
    W    = rng.normal(0.0, std, size=(D, C))           # (D, C)
    b    = np.zeros(C, dtype=np.float64)               # (C,)

    loss_history: list[float] = []
    acc_history:  list[float] = []
    best_loss     = np.inf
    patience_ctr  = 0

    for epoch in range(epochs):
        # Shuffle for mini-batch SGD
        perm = rng.permutation(N)
        X_sh, Y_sh = X_f[perm], Y_oh[perm]

        epoch_loss_sum = 0.0
        n_batches = 0

        for start in range(0, N, bs):
            end   = min(start + bs, N)
            Xb    = X_sh[start:end]                    # (bs, D)
            Yb    = Y_sh[start:end]                    # (bs, C)
            nb    = end - start

            # ── Forward pass ────────────────────────────────────────────────
            Z  = Xb @ W + b                            # (bs, C)
            P  = softmax(Z)                            # (bs, C)

            loss = cross_entropy_loss(Yb, P, W=W, lambda_reg=lambda_reg)
            epoch_loss_sum += loss
            n_batches += 1

            # ── Gradients ───────────────────────────────────────────────────
            dZ = (P - Yb) / nb                         # (bs, C)  delta
            dW = Xb.T @ dZ                             # (D, C)
            db = dZ.sum(axis=0)                        # (C,)

            if lambda_reg > 0.0:
                dW += (lambda_reg / nb) * W

            # ── Parameter update ─────────────────────────────────────────────
            W -= lr * dW
            b -= lr * db

        # ── Epoch metrics ────────────────────────────────────────────────────
        epoch_loss = epoch_loss_sum / n_batches
        preds      = predict_softmax(X_f, W, b)
        epoch_acc  = accuracy_score(y, preds)

        loss_history.append(epoch_loss)
        acc_history.append(epoch_acc)

        if verbose and (epoch + 1) % verbose_every == 0:
            print(
                f"[softmax] Epoch {epoch+1:>{len(str(epochs))}}/{epochs}  "
                f"loss={epoch_loss:.6f}  acc={epoch_acc:.4f}"
            )

        # ── Early stopping ───────────────────────────────────────────────────
        if patience is not None:
            if best_loss - epoch_loss > min_delta:
                best_loss    = epoch_loss
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    if verbose:
                        print(
                            f"[softmax] Early stopping at epoch {epoch+1} "
                            f"(no improvement for {patience} epochs)."
                        )
                    break

    return {
        "W":            W,
        "b":            b,
        "loss_history": loss_history,
        "acc_history":  acc_history,
        "epochs_run":   len(loss_history),
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_proba_softmax(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray = None,
) -> np.ndarray:
    """
    Compute class probability distributions for each sample in ``X``.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    W : np.ndarray
        Weight matrix, shape ``(D, C)``.
    b : np.ndarray or None, optional
        Bias vector, shape ``(C,)``.  Defaults to zeros when ``None``.

    Returns
    -------
    np.ndarray
        Probability matrix, shape ``(N, C)``.  Rows sum to 1.

    Raises
    ------
    TypeError / ValueError
        For invalid or shape-mismatched inputs.

    Examples
    --------
    >>> import numpy as np
    >>> W = np.eye(3, 3)
    >>> X = np.array([[1., 0., 0.]])
    >>> predict_proba_softmax(X, W).round(3)
    array([[0.576, 0.212, 0.212]])
    """
    _check_array(X, "X", ndim=2)
    _check_array(W, "W", ndim=2)
    if X.shape[1] != W.shape[0]:
        raise ValueError(
            f"X D={X.shape[1]} does not match W rows={W.shape[0]}."
        )

    X_f = X.astype(np.float64)
    Z   = X_f @ W
    if b is not None:
        _check_array(b, "b", ndim=1)
        if b.shape[0] != W.shape[1]:
            raise ValueError(
                f"b length {b.shape[0]} does not match W cols {W.shape[1]}."
            )
        Z = Z + b.astype(np.float64)

    return softmax(Z)


def predict_softmax(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray = None,
) -> np.ndarray:
    """
    Predict class labels for each sample in ``X``.

    Wraps :func:`predict_proba_softmax` and returns the argmax class.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    W : np.ndarray
        Weight matrix, shape ``(D, C)`` as returned by :func:`train_softmax`.
    b : np.ndarray or None, optional
        Bias vector, shape ``(C,)``.

    Returns
    -------
    np.ndarray
        Predicted class indices, shape ``(N,)``, dtype ``int64``.

    Raises
    ------
    TypeError / ValueError
        For invalid or shape-mismatched inputs.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> X = rng.standard_normal((5, 4))
    >>> W = rng.standard_normal((4, 3))
    >>> preds = predict_softmax(X, W)
    >>> preds.shape
    (5,)
    >>> ((preds >= 0) & (preds < 3)).all()
    True
    """
    proba = predict_proba_softmax(X, W, b)
    return np.argmax(proba, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Convenience: evaluate a trained model
# ---------------------------------------------------------------------------

def evaluate_softmax(
    X: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    b: np.ndarray = None,
) -> dict:
    """
    Evaluate a trained softmax model on a labelled dataset.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape ``(N, D)``.
    y : np.ndarray
        True labels, shape ``(N,)``.
    W : np.ndarray
        Trained weights, shape ``(D, C)``.
    b : np.ndarray or None, optional
        Bias vector, shape ``(C,)``.

    Returns
    -------
    dict with keys:
        ``"accuracy"`` : float.
        ``"loss"``     : float — cross-entropy on this split.
        ``"preds"``    : np.ndarray ``(N,)`` — predicted labels.
        ``"proba"``    : np.ndarray ``(N, C)`` — class probabilities.

    Raises
    ------
    TypeError / ValueError
        For invalid inputs.
    """
    _check_array(y, "y", ndim=1)
    proba  = predict_proba_softmax(X, W, b)
    preds  = np.argmax(proba, axis=1).astype(np.int64)
    C      = W.shape[1]
    Y_oh   = one_hot_encode(y, num_classes=C)
    loss   = cross_entropy_loss(Y_oh, proba, W=W)
    acc    = accuracy_score(y, preds)

    return {
        "accuracy": acc,
        "loss":     loss,
        "preds":    preds,
        "proba":    proba,
    }