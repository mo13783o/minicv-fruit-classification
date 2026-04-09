"""
data.preprocessing
==================
Image pre-processing utilities designed to sit between the raw dataset
loader and a downstream feature extractor or ML model.

All functions operate on batched NumPy arrays with shape ``(N, H, W)``
(grayscale) or ``(N, H, W, 3)`` (RGB) and return ``float32`` arrays so
that they are immediately compatible with numerical pipelines.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Core normalisation functions
# ---------------------------------------------------------------------------

def normalize_images(X):
    """
    Scale pixel values to the range ``[0, 1]`` using global min–max scaling.

    The minimum and maximum are computed **across the entire batch** so that
    the relative brightness between samples is preserved.  If all pixels in
    the batch share the same value the array is returned as all-zeros to
    avoid division by zero.

    Parameters
    ----------
    X : np.ndarray
        Batch of images with shape ``(N, H, W)`` or ``(N, H, W, C)``.
        Any numeric dtype is accepted.

    Returns
    -------
    np.ndarray
        ``float32`` array with the same shape as ``X``, values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    ValueError
        If ``X`` has fewer than 3 dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[[0, 128], [255, 64]]], dtype=np.uint8)
    >>> normalize_images(X).dtype
    dtype('float32')
    """
    _validate_batch(X, name="X")

    X_f = X.astype(np.float32)
    x_min = X_f.min()
    x_max = X_f.max()

    if x_max == x_min:
        return np.zeros_like(X_f)

    return (X_f - x_min) / (x_max - x_min)


def normalize_images_per_sample(X):
    """
    Scale each image individually to ``[0, 1]`` using per-sample min–max.

    Unlike :func:`normalize_images` this preserves each sample's internal
    contrast independently of the rest of the batch. Useful when images come
    from very different exposure conditions.

    Parameters
    ----------
    X : np.ndarray
        Batch of images, shape ``(N, H, W)`` or ``(N, H, W, C)``.

    Returns
    -------
    np.ndarray
        ``float32`` array, same shape as ``X``, each sample in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    ValueError
        If ``X`` has fewer than 3 dimensions.
    """
    _validate_batch(X, name="X")

    X_f = X.astype(np.float32)
    # Flatten spatial (and channel) dims for per-sample min/max
    N = X_f.shape[0]
    flat = X_f.reshape(N, -1)               # (N, H*W[*C])
    s_min = flat.min(axis=1)                # (N,)
    s_max = flat.max(axis=1)                # (N,)
    rng = s_max - s_min                     # (N,)

    # Avoid division by zero for constant images
    safe_rng = np.where(rng == 0, 1.0, rng)

    # Broadcast back to original shape
    extra_dims = X_f.ndim - 1              # number of dims after N
    shape = (N,) + (1,) * extra_dims
    X_norm = (X_f - s_min.reshape(shape)) / safe_rng.reshape(shape)

    # Constant images become 0 after division — correct the values
    X_norm[rng == 0] = 0.0
    return X_norm


def standardize_images(X):
    """
    Apply z-score standardisation (zero mean, unit variance) across the batch.

    The mean and standard deviation are computed **globally** (over all pixels
    in the entire batch). If the standard deviation is zero (all pixels are
    identical) the result is a zero array to avoid ``NaN`` values.

    Parameters
    ----------
    X : np.ndarray
        Batch of images, shape ``(N, H, W)`` or ``(N, H, W, C)``.
        Any numeric dtype is accepted.

    Returns
    -------
    np.ndarray
        ``float32`` array with the same shape as ``X``.
        Mean ≈ 0, std ≈ 1 across all elements.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    ValueError
        If ``X`` has fewer than 3 dimensions.
    """
    _validate_batch(X, name="X")

    X_f = X.astype(np.float32)
    mean = X_f.mean()
    std  = X_f.std()

    if std == 0.0:
        return np.zeros_like(X_f)

    return (X_f - mean) / std


def standardize_images_per_channel(X):
    """
    Z-score standardise an RGB batch independently per colour channel.

    For each of the C channels the mean and std are computed over all
    ``N × H × W`` pixels in that channel.  Grayscale batches ``(N, H, W)``
    are treated as a single channel.

    Parameters
    ----------
    X : np.ndarray
        Batch of images, shape ``(N, H, W)`` or ``(N, H, W, C)``.

    Returns
    -------
    np.ndarray
        ``float32`` array, same shape as ``X``, standardised per channel.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    ValueError
        If ``X`` has fewer than 3 dimensions or more than 4.
    """
    _validate_batch(X, name="X")

    X_f = X.astype(np.float32)

    if X_f.ndim == 3:
        # Treat as single channel
        return standardize_images(X_f)

    # X_f shape: (N, H, W, C)
    C = X_f.shape[3]
    out = np.empty_like(X_f)
    for c in range(C):
        channel = X_f[:, :, :, c]
        mean = channel.mean()
        std  = channel.std()
        out[:, :, :, c] = (channel - mean) / std if std > 0 else np.zeros_like(channel)

    return out


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def preprocess_pipeline(X, standardize=False, per_sample=False):
    """
    Canonical pre-processing pipeline for image batches.

    Applies steps in order:

    1. **Normalisation** — scale to ``[0, 1]`` (global or per-sample).
    2. **Standardisation** *(optional)* — zero mean / unit variance.

    The pipeline is intentionally simple and easy to extend: add further
    stages (e.g. PCA whitening) by inserting them after step 2.

    Parameters
    ----------
    X : np.ndarray
        Raw image batch, shape ``(N, H, W)`` or ``(N, H, W, C)``.
        Any numeric dtype; ``uint8`` with values ``[0, 255]`` is the
        most common input.
    standardize : bool, optional
        Whether to apply z-score standardisation after normalisation.
        Default is ``False``.
    per_sample : bool, optional
        When ``True``, normalisation is computed per image rather than
        globally across the batch. Default is ``False``.

    Returns
    -------
    np.ndarray
        Pre-processed ``float32`` array with the same shape as ``X``.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``, or boolean flags are not bool.
    ValueError
        If ``X`` has fewer than 3 dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randint(0, 256, (100, 64, 64), dtype=np.uint8)
    >>> X_ready = preprocess_pipeline(X, standardize=False)
    >>> X_ready.dtype, X_ready.min() >= 0, X_ready.max() <= 1
    (dtype('float32'), True, True)
    """
    if not isinstance(standardize, bool):
        raise TypeError(
            f"standardize must be a bool, got {type(standardize).__name__!r}."
        )
    if not isinstance(per_sample, bool):
        raise TypeError(
            f"per_sample must be a bool, got {type(per_sample).__name__!r}."
        )

    # Step 1 — normalise to [0, 1]
    X_out = (
        normalize_images_per_sample(X) if per_sample
        else normalize_images(X)
    )

    # Step 2 — optional z-score
    if standardize:
        X_out = standardize_images(X_out)

    return X_out


# ---------------------------------------------------------------------------
# Utility / convenience
# ---------------------------------------------------------------------------

def compute_batch_stats(X):
    """
    Compute descriptive statistics for an image batch.

    Useful for inspecting a dataset before choosing normalisation parameters.

    Parameters
    ----------
    X : np.ndarray
        Image batch, shape ``(N, H, W)`` or ``(N, H, W, C)``.

    Returns
    -------
    dict
        Keys: ``"mean"``, ``"std"``, ``"min"``, ``"max"``, ``"shape"``,
        ``"dtype"``.  All numeric values are Python scalars (not arrays).

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    ValueError
        If ``X`` has fewer than 3 dimensions.
    """
    _validate_batch(X, name="X")
    X_f = X.astype(np.float64)
    return {
        "mean":  float(X_f.mean()),
        "std":   float(X_f.std()),
        "min":   float(X_f.min()),
        "max":   float(X_f.max()),
        "shape": X.shape,
        "dtype": str(X.dtype),
    }


def to_float32(X):
    """
    Cast an image batch to ``float32`` without any rescaling.

    Useful as a lightweight dtype-coercion step when the data is already
    in ``[0, 1]``.

    Parameters
    ----------
    X : np.ndarray
        Image batch of any numeric dtype.

    Returns
    -------
    np.ndarray
        Same array cast to ``float32``.

    Raises
    ------
    TypeError
        If ``X`` is not a ``np.ndarray``.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be np.ndarray, got {type(X).__name__!r}.")
    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_batch(X, name="X"):
    """Raise informative errors for invalid batch inputs."""
    if not isinstance(X, np.ndarray):
        raise TypeError(
            f"{name} must be a np.ndarray, got {type(X).__name__!r}."
        )
    if X.ndim < 3:
        raise ValueError(
            f"{name} must have at least 3 dimensions (N, H, W[, C]), "
            f"got shape {X.shape}."
        )