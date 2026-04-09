"""
data.augmentation
=================
Image augmentation functions for machine vision training pipelines.

Design contract
---------------
* Every single-image augmentation function:
  - Accepts a ``float32`` / ``float64`` NumPy array in ``[0, 1]``.
  - Accepts either grayscale ``(H, W)`` or RGB ``(H, W, 3)`` images.
  - Returns a **new** array (never modifies in-place) clipped to ``[0, 1]``.
  - Validates inputs and raises ``TypeError`` / ``ValueError`` on misuse.

* :func:`apply_augmentations` is the batch-level entry point.  It stacks
  augmented copies on top of the original dataset so the caller always
  gets at least as many samples as it started with.

Only ``numpy`` and the Python standard library are used.
"""

import random
import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_image(img, name="img"):
    """Shared guard: must be a 2-D or 3-D float ndarray in [0, 1]."""
    if not isinstance(img, np.ndarray):
        raise TypeError(
            f"{name} must be a np.ndarray, got {type(img).__name__!r}."
        )
    if img.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D (H, W) or 3-D (H, W, C), "
            f"got shape {img.shape}."
        )
    if not np.issubdtype(img.dtype, np.floating):
        raise TypeError(
            f"{name} must be a floating-point array (float32/float64); "
            f"got dtype '{img.dtype}'. "
            "Convert with img.astype(np.float32) / 255.0 first."
        )


def _clip(img):
    """Return a new array clipped to [0, 1]."""
    return np.clip(img, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Single-image augmentation primitives
# ---------------------------------------------------------------------------

def flip_horizontal(img):
    """
    Mirror an image left-to-right (flip along the vertical axis).

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.

    Returns
    -------
    np.ndarray
        Horizontally flipped image, same shape and dtype as ``img``.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)
    >>> flip_horizontal(img)
    array([[0.9, 0.5, 0.1]], dtype=float32)
    """
    _validate_image(img)
    # axis=1 → column axis (left↔right)
    return np.flip(img, axis=1).copy()


def flip_vertical(img):
    """
    Mirror an image top-to-bottom (flip along the horizontal axis).

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.

    Returns
    -------
    np.ndarray
        Vertically flipped image, same shape and dtype as ``img``.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.
    """
    _validate_image(img)
    # axis=0 → row axis (top↔bottom)
    return np.flip(img, axis=0).copy()


def rotate_90(img, k=1):
    """
    Rotate an image by multiples of 90 degrees counter-clockwise.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    k : int, optional
        Number of 90-degree rotations to apply.
        ``1`` → 90°, ``2`` → 180°, ``3`` → 270°. Default is ``1``.

    Returns
    -------
    np.ndarray
        Rotated image.  For ``k`` odd the spatial dimensions are transposed
        ``(H, W) → (W, H)``; for ``k`` even the shape is preserved.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray, or ``k`` is not int.
    ValueError
        If ``img`` is not 2-D or 3-D.
    """
    _validate_image(img)
    if not isinstance(k, int):
        raise TypeError(f"k must be int, got {type(k).__name__!r}.")
    # np.rot90 rotates in the plane defined by axes (0, 1) which are (row, col)
    return np.rot90(img, k=k % 4, axes=(0, 1)).copy()


def adjust_brightness(img, factor):
    """
    Multiply every pixel value by ``factor`` to change overall brightness.

    A ``factor`` < 1 darkens the image; > 1 brightens it.  The result is
    always clipped to ``[0, 1]``.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    factor : float
        Brightness multiplier. Must be ≥ 0.

    Returns
    -------
    np.ndarray
        Brightness-adjusted image in ``[0, 1]``, same shape and dtype.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray, or ``factor`` is not
        numeric.
    ValueError
        If ``img`` is not 2-D or 3-D, or ``factor`` is negative.
    """
    _validate_image(img)
    if not isinstance(factor, (int, float)):
        raise TypeError(
            f"factor must be numeric, got {type(factor).__name__!r}."
        )
    if factor < 0:
        raise ValueError(f"factor must be ≥ 0, got {factor}.")

    return _clip(img.astype(np.float64) * factor).astype(img.dtype)


def add_noise(img, noise_level=0.05):
    """
    Add zero-mean Gaussian noise to an image.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    noise_level : float, optional
        Standard deviation of the Gaussian noise distribution.
        Typical values: ``0.01`` (subtle) … ``0.1`` (heavy).
        Must be in ``[0, 1]``. Default is ``0.05``.

    Returns
    -------
    np.ndarray
        Noisy image clipped to ``[0, 1]``, same shape and dtype as ``img``.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D, or ``noise_level`` is not in ``[0, 1]``.
    """
    _validate_image(img)
    if not isinstance(noise_level, (int, float)):
        raise TypeError(
            f"noise_level must be numeric, got {type(noise_level).__name__!r}."
        )
    if not (0.0 <= noise_level <= 1.0):
        raise ValueError(
            f"noise_level must be in [0, 1], got {noise_level}."
        )

    noise = np.random.normal(loc=0.0, scale=noise_level, size=img.shape)
    return _clip(img.astype(np.float64) + noise).astype(img.dtype)


def adjust_contrast(img, factor):
    """
    Scale contrast around the image mean by ``factor``.

    The transform is::

        out = mean + factor * (img - mean)

    ``factor`` = 1 → identity; < 1 → reduces contrast; > 1 → increases it.
    The result is clipped to ``[0, 1]``.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    factor : float
        Contrast scale factor. Must be ≥ 0.

    Returns
    -------
    np.ndarray
        Contrast-adjusted image in ``[0, 1]``, same shape and dtype.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray or ``factor`` is not
        numeric.
    ValueError
        If ``img`` is not 2-D or 3-D or ``factor`` is negative.
    """
    _validate_image(img)
    if not isinstance(factor, (int, float)):
        raise TypeError(
            f"factor must be numeric, got {type(factor).__name__!r}."
        )
    if factor < 0:
        raise ValueError(f"factor must be ≥ 0, got {factor}.")

    img_d = img.astype(np.float64)
    mean = img_d.mean()
    return _clip(mean + factor * (img_d - mean)).astype(img.dtype)


def random_crop(img, crop_h, crop_w):
    """
    Randomly crop a region of size ``(crop_h, crop_w)`` from ``img``.

    The crop is selected uniformly at random from all valid positions.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    crop_h : int
        Height of the crop. Must be ≤ ``H``.
    crop_w : int
        Width of the crop. Must be ≤ ``W``.

    Returns
    -------
    np.ndarray
        Cropped image of shape ``(crop_h, crop_w)`` or
        ``(crop_h, crop_w, C)``.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray, or crop dims are not int.
    ValueError
        If crop dimensions exceed the image dimensions.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    crop_h, crop_w = int(crop_h), int(crop_w)

    if crop_h > H or crop_w > W:
        raise ValueError(
            f"Crop size ({crop_h}, {crop_w}) exceeds image size ({H}, {W})."
        )
    if crop_h < 1 or crop_w < 1:
        raise ValueError(
            f"Crop dimensions must be ≥ 1, got ({crop_h}, {crop_w})."
        )

    top  = random.randint(0, H - crop_h)
    left = random.randint(0, W - crop_w)
    return img[top: top + crop_h, left: left + crop_w].copy()


def gamma_correction(img, gamma):
    """
    Apply power-law (gamma) correction: ``out = img ** gamma``.

    ``gamma`` < 1 → brightens mid-tones; ``gamma`` > 1 → darkens them.

    Parameters
    ----------
    img : np.ndarray
        Float image in ``[0, 1]``, shape ``(H, W)`` or ``(H, W, C)``.
    gamma : float
        Exponent. Must be > 0.

    Returns
    -------
    np.ndarray
        Gamma-corrected image in ``[0, 1]``, same shape and dtype.

    Raises
    ------
    TypeError
        If ``img`` is not a floating-point np.ndarray or ``gamma`` is not
        numeric.
    ValueError
        If ``gamma`` ≤ 0 or ``img`` is not 2-D or 3-D.
    """
    _validate_image(img)
    if not isinstance(gamma, (int, float)):
        raise TypeError(
            f"gamma must be numeric, got {type(gamma).__name__!r}."
        )
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}.")

    img_d = np.clip(img.astype(np.float64), 0.0, 1.0)
    return _clip(np.power(img_d, gamma)).astype(img.dtype)


# ---------------------------------------------------------------------------
# Augmentation catalogue
# ---------------------------------------------------------------------------

# Registry of augmentation callables available to apply_augmentations.
# Each entry is a zero-argument factory that returns an (fn, kwargs) pair,
# keeping parameter sampling decoupled from the augmentation functions.

def _random_brightness():
    factor = random.uniform(0.5, 1.5)
    return adjust_brightness, {"factor": factor}

def _random_noise():
    level = random.uniform(0.01, 0.08)
    return add_noise, {"noise_level": level}

def _random_contrast():
    factor = random.uniform(0.5, 1.8)
    return adjust_contrast, {"factor": factor}

def _random_gamma():
    gamma = random.uniform(0.5, 2.0)
    return gamma_correction, {"gamma": gamma}


_AUGMENTATION_FACTORIES = [
    lambda: (flip_horizontal, {}),
    lambda: (flip_vertical,   {}),
    lambda: (rotate_90,       {"k": random.choice([1, 2, 3])}),
    _random_brightness,
    _random_noise,
    _random_contrast,
    _random_gamma,
]


# ---------------------------------------------------------------------------
# Batch-level API
# ---------------------------------------------------------------------------

def apply_augmentations(X, y, num_augments=1, seed=None):
    """
    Randomly augment every image in a batch and append to the dataset.

    For each image in ``X`` the function samples ``num_augments``
    augmentation transforms (with replacement) and appends the results to
    the dataset.  The originals are always kept.

    Parameters
    ----------
    X : np.ndarray
        Batch of images in ``[0, 1]``, shape ``(N, H, W)`` or
        ``(N, H, W, C)``.  Must be a floating-point array.
    y : np.ndarray
        Integer labels, shape ``(N,)``.
    num_augments : int, optional
        Number of augmented copies to generate **per original image**.
        Must be ≥ 1. Default is ``1``.
    seed : int or None, optional
        Random seed for reproducibility. ``None`` → non-deterministic.
        Default is ``None``.

    Returns
    -------
    X_aug : np.ndarray
        Augmented image batch, shape ``(N * (1 + num_augments), H, W[, C])``,
        same dtype as ``X``.
    y_aug : np.ndarray
        Corresponding labels, shape ``(N * (1 + num_augments),)``, dtype
        ``int64``.

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray, ``num_augments`` is not int, or
        ``X`` is not a floating-point array.
    ValueError
        If ``X`` has fewer than 3 dimensions, ``X`` and ``y`` have mismatched
        first dimensions, or ``num_augments`` < 1.

    Notes
    -----
    - The original ``X`` and ``y`` are **never modified**.
    - Each augmented copy is produced by one randomly chosen transform.
      To compose multiple transforms in sequence, increase ``num_augments``
      (each copy applies an independently sampled single transform).
    - ``random_crop`` is intentionally excluded from the catalogue because
      it changes the spatial dimensions of the image, which would prevent
      stacking with the originals.
    """
    # ── Validate inputs ─────────────────────────────────────────────────────
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be np.ndarray, got {type(X).__name__!r}.")
    if not isinstance(y, np.ndarray):
        raise TypeError(f"y must be np.ndarray, got {type(y).__name__!r}.")
    if X.ndim < 3:
        raise ValueError(
            f"X must have ≥ 3 dimensions (N, H, W[, C]), got shape {X.shape}."
        )
    if not np.issubdtype(X.dtype, np.floating):
        raise TypeError(
            f"X must be a floating-point array; got dtype '{X.dtype}'. "
            "Run preprocessing.normalize_images(X) first."
        )
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must have the same first dimension, "
            f"got {X.shape[0]} vs {y.shape[0]}."
        )
    if not isinstance(num_augments, int) or num_augments < 1:
        raise ValueError(
            f"num_augments must be a positive int, got {num_augments!r}."
        )

    # ── Seed RNGs ────────────────────────────────────────────────────────────
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    N = X.shape[0]
    aug_images: list[np.ndarray] = []
    aug_labels: list[int] = []

    for i in range(N):
        img = X[i]                          # view, not a copy
        label = int(y[i])

        for _ in range(num_augments):
            factory = random.choice(_AUGMENTATION_FACTORIES)
            fn, kwargs = factory()
            try:
                augmented = fn(img, **kwargs)
            except Exception as exc:        # noqa: BLE001
                # Fallback: keep original if an augmentation fails
                print(
                    f"[WARNING] Augmentation {fn.__name__} failed on sample "
                    f"{i}: {exc}. Using original."
                )
                augmented = img.copy()

            aug_images.append(augmented)
            aug_labels.append(label)

    # ── Concatenate originals + augmented ────────────────────────────────────
    X_aug = np.concatenate(
        [X, np.stack(aug_images, axis=0)],
        axis=0,
    )
    y_aug = np.concatenate(
        [y, np.array(aug_labels, dtype=np.int64)],
        axis=0,
    )

    return X_aug, y_aug


def describe_augmentations():
    """
    Return a list of the augmentation names registered in the catalogue.

    Useful for logging and experiment tracking.

    Returns
    -------
    list of str
        Names of all registered augmentation functions.
    """
    seen = set()
    names = []
    for factory in _AUGMENTATION_FACTORIES:
        fn, _ = factory()
        if fn.__name__ not in seen:
            seen.add(fn.__name__)
            names.append(fn.__name__)
    return names