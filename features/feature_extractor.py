"""
features.feature_extractor
==========================
Converts raw image arrays into structured 1-D feature vectors suitable
for classical ML models (k-NN, Softmax, SVM, …).

Three feature families are implemented:

1. **Histogram features**  — pixel intensity distribution (uses minicv).
2. **Sobel gradient features** — edge / texture statistics (uses minicv).
3. **Statistical features** — global moment statistics.

All three are fused by :func:`combine_features` into a single descriptor,
and :func:`extract_dataset_features` lifts that to a full dataset matrix.
"""

import numpy as np

from minicv.features import compute_histogram, sobel_features
from minicv.io import rgb_to_gray


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_gray_float(img: np.ndarray) -> np.ndarray:
    """
    Ensure ``img`` is a 2-D float64 array in ``[0, 1]``.

    Accepts grayscale ``(H, W)`` or RGB ``(H, W, 3)`` in either uint8
    ``[0, 255]`` or float ``[0, 1]``.

    Parameters
    ----------
    img : np.ndarray
        Input image.

    Returns
    -------
    np.ndarray
        2-D float64 array, shape ``(H, W)``, values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``img`` is not a np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"img must be np.ndarray, got {type(img).__name__!r}.")
    if img.ndim not in (2, 3):
        raise ValueError(f"img must be 2-D or 3-D, got shape {img.shape}.")

    if img.ndim == 3:
        img = rgb_to_gray(img)          # (H, W), preserves dtype

    img = img.astype(np.float64)
    if img.max() > 1.0:                 # uint8 path
        img = img / 255.0
    return img


def _safe_normalize(vec: np.ndarray) -> np.ndarray:
    """L1-normalise a non-negative vector; return zeros if the sum is zero."""
    total = vec.sum()
    return vec / total if total > 0.0 else vec


# ---------------------------------------------------------------------------
# 1. Histogram features
# ---------------------------------------------------------------------------

def extract_histogram_features(img: np.ndarray, bins: int = 64) -> np.ndarray:
    """
    Compute a normalised pixel-intensity histogram as a 1-D feature vector.

    The histogram captures the *global* intensity distribution of the image
    and is invariant to spatial arrangement. It is L1-normalised so that
    images of different sizes produce comparable descriptors.

    Uses :func:`minicv.features.compute_histogram` internally.

    Parameters
    ----------
    img : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
        Accepts uint8 ``[0, 255]`` or float ``[0, 1]``.
    bins : int, optional
        Number of histogram bins. Must be ≥ 2. Default is ``64``.

    Returns
    -------
    np.ndarray
        1-D float64 array of length ``bins``, L1-normalised (sums to 1).

    Raises
    ------
    TypeError
        If ``img`` is not np.ndarray or ``bins`` is not int.
    ValueError
        If ``img`` is not 2-D/3-D, or ``bins`` < 2.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    >>> v = extract_histogram_features(img, bins=32)
    >>> v.shape
    (32,)
    >>> abs(v.sum() - 1.0) < 1e-9
    True
    """
    if not isinstance(bins, int) or bins < 2:
        raise ValueError(f"bins must be an int ≥ 2, got {bins!r}.")

    gray = _to_gray_float(img)

    # minicv returns (counts, bin_edges) for a 2-D image
    counts = compute_histogram(gray, bins=bins)
    return _safe_normalize(counts.astype(np.float64))


# ---------------------------------------------------------------------------
# 2. Sobel gradient features
# ---------------------------------------------------------------------------

def extract_sobel_features(img: np.ndarray) -> np.ndarray:
    """
    Summarise the Sobel gradient field as a compact statistical descriptor.

    The following statistics are extracted from the gradient maps produced
    by :func:`minicv.features.sobel_features`:

    +-----------+-------+--------------------------------------------------+
    | Index     | Name  | Description                                      |
    +===========+=======+==================================================+
    | 0         | μ_mag | Mean gradient magnitude                          |
    | 1         | σ_mag | Std of gradient magnitude                        |
    | 2         | p25   | 25th-percentile of magnitude                     |
    | 3         | p75   | 75th-percentile of magnitude                     |
    | 4         | μ_gx  | Mean of horizontal gradient (Gx)                 |
    | 5         | σ_gx  | Std of horizontal gradient                       |
    | 6         | μ_gy  | Mean of vertical gradient (Gy)                   |
    | 7         | σ_gy  | Std of vertical gradient                         |
    | 8         | μ_ang | Mean gradient angle (degrees, mapped to [0,1])   |
    | 9         | σ_ang | Std of gradient angle (mapped to [0,1])          |
    +-----------+-------+--------------------------------------------------+

    Parameters
    ----------
    img : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
        Accepts uint8 ``[0, 255]`` or float ``[0, 1]``.

    Returns
    -------
    np.ndarray
        1-D float64 array of length 10.

    Raises
    ------
    TypeError
        If ``img`` is not np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    >>> v = extract_sobel_features(img)
    >>> v.shape
    (10,)
    """
    gray = _to_gray_float(img)

    grad = sobel_features(gray)         # dict: magnitude, angle, gx, gy, …
    mag  = grad["magnitude"].ravel()    # already in [0, 1]
    gx   = grad["gx"].ravel()
    gy   = grad["gy"].ravel()
    ang  = grad["angle"].ravel()        # degrees in [-180, 180]

    # Map angle to [0, 1] for scale consistency
    ang_norm = (ang + 180.0) / 360.0

    features = np.array([
        mag.mean(),                     # 0 — μ magnitude
        mag.std(),                      # 1 — σ magnitude
        float(np.percentile(mag, 25)),  # 2 — Q1 magnitude
        float(np.percentile(mag, 75)),  # 3 — Q3 magnitude
        gx.mean(),                      # 4 — μ Gx
        gx.std(),                       # 5 — σ Gx
        gy.mean(),                      # 6 — μ Gy
        gy.std(),                       # 7 — σ Gy
        ang_norm.mean(),                # 8 — μ angle (normalised)
        ang_norm.std(),                 # 9 — σ angle (normalised)
    ], dtype=np.float64)

    return features


# ---------------------------------------------------------------------------
# 3. Statistical features
# ---------------------------------------------------------------------------

def extract_statistical_features(img: np.ndarray) -> np.ndarray:
    """
    Compute global and local moment statistics of pixel intensities.

    This lightweight descriptor captures the *shape* of the intensity
    distribution independently of spatial layout.  It is fast to compute
    and complements histogram and gradient features well.

    The 12 statistics returned are:

    +---------+------------------------------------------+
    | Index   | Statistic                                |
    +=========+==========================================+
    | 0       | Mean                                     |
    | 1       | Standard deviation                       |
    | 2       | Minimum                                  |
    | 3       | Maximum                                  |
    | 4       | Median                                   |
    | 5       | Range (max − min)                        |
    | 6       | Skewness  (3rd standardised moment)      |
    | 7       | Kurtosis  (4th standardised moment − 3)  |
    | 8       | Mean of top-10 % brightest pixels        |
    | 9       | Mean of bottom-10 % darkest pixels       |
    | 10      | Variance                                 |
    | 11      | Inter-quartile range (Q75 − Q25)         |
    +---------+------------------------------------------+

    Parameters
    ----------
    img : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
        Accepts uint8 ``[0, 255]`` or float ``[0, 1]``.

    Returns
    -------
    np.ndarray
        1-D float64 array of length 12.

    Raises
    ------
    TypeError
        If ``img`` is not np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    >>> v = extract_statistical_features(img)
    >>> v.shape
    (12,)
    """
    flat = _to_gray_float(img).ravel()      # 1-D, values in [0, 1]

    mean   = flat.mean()
    std    = flat.std()
    vmin   = flat.min()
    vmax   = flat.max()
    median = float(np.median(flat))
    rng    = vmax - vmin
    var    = float(np.var(flat))

    q25, q75 = float(np.percentile(flat, 25)), float(np.percentile(flat, 75))
    iqr = q75 - q25

    # Skewness (3rd standardised central moment)
    if std > 0:
        skewness = float(np.mean(((flat - mean) / std) ** 3))
        kurtosis = float(np.mean(((flat - mean) / std) ** 4)) - 3.0
    else:
        skewness = 0.0
        kurtosis = 0.0

    # Tail means — brightest / darkest 10 %
    cutoff = max(1, int(len(flat) * 0.10))
    sorted_flat = np.sort(flat)
    bright_mean = float(sorted_flat[-cutoff:].mean())
    dark_mean   = float(sorted_flat[:cutoff].mean())

    return np.array([
        mean, std, vmin, vmax, median, rng,
        skewness, kurtosis, bright_mean, dark_mean,
        var, iqr,
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Texture / LBP-inspired features
# ---------------------------------------------------------------------------

def extract_texture_features(img: np.ndarray, regions: int = 4) -> np.ndarray:
    """
    Capture spatial texture variation via a grid of local statistics.

    The image is divided into a ``regions × regions`` non-overlapping grid
    and the mean and std of pixel intensities are computed per cell.  This
    introduces a coarse spatial encoding absent from global statistics.

    Parameters
    ----------
    img : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
        Accepts uint8 ``[0, 255]`` or float ``[0, 1]``.
    regions : int, optional
        Number of grid divisions along each axis.  The output length is
        ``2 * regions ** 2``. Default is ``4`` (→ 32-D vector).

    Returns
    -------
    np.ndarray
        1-D float64 array of length ``2 * regions ** 2``.

    Raises
    ------
    TypeError
        If ``img`` is not np.ndarray or ``regions`` is not int.
    ValueError
        If ``img`` is not 2-D/3-D, or ``regions`` < 1``.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    >>> v = extract_texture_features(img, regions=4)
    >>> v.shape
    (32,)
    """
    if not isinstance(regions, int) or regions < 1:
        raise ValueError(f"regions must be a positive int, got {regions!r}.")

    gray = _to_gray_float(img)
    H, W = gray.shape
    features: list[float] = []

    row_edges = np.linspace(0, H, regions + 1, dtype=int)
    col_edges = np.linspace(0, W, regions + 1, dtype=int)

    for ri in range(regions):
        for ci in range(regions):
            cell = gray[
                row_edges[ri]: row_edges[ri + 1],
                col_edges[ci]: col_edges[ci + 1],
            ]
            features.append(float(cell.mean()))
            features.append(float(cell.std()))

    return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Fused descriptor
# ---------------------------------------------------------------------------

def combine_features(
    img: np.ndarray,
    hist_bins: int = 64,
    texture_regions: int = 4,
) -> np.ndarray:
    """
    Extract all feature families and concatenate them into one descriptor.

    The final vector is the concatenation of:

    * Histogram features      — length ``hist_bins``         (default 64)
    * Sobel gradient features — length 10
    * Statistical features    — length 12
    * Texture grid features   — length ``2 * texture_regions²`` (default 32)

    **Total default dimensionality: 118.**

    Each family is computed independently so that any subset can be ablated
    by editing this function without touching the individual extractors.

    Parameters
    ----------
    img : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
        Accepts uint8 ``[0, 255]`` or float ``[0, 1]``.
    hist_bins : int, optional
        Number of bins for the histogram extractor. Default is ``64``.
    texture_regions : int, optional
        Grid divisions per axis for the texture extractor. Default is ``4``.

    Returns
    -------
    np.ndarray
        1-D float64 feature vector.  Length =
        ``hist_bins + 10 + 12 + 2 * texture_regions²``.

    Raises
    ------
    TypeError
        If ``img`` is not np.ndarray.
    ValueError
        If ``img`` is not 2-D or 3-D.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    >>> v = combine_features(img)
    >>> v.shape
    (118,)
    >>> np.isfinite(v).all()
    True
    """
    hist_vec    = extract_histogram_features(img, bins=hist_bins)
    sobel_vec   = extract_sobel_features(img)
    stat_vec    = extract_statistical_features(img)
    texture_vec = extract_texture_features(img, regions=texture_regions)

    descriptor = np.concatenate([hist_vec, sobel_vec, stat_vec, texture_vec])

    # Guard: replace any NaN / Inf with 0 (defensive; should not occur)
    descriptor = np.where(np.isfinite(descriptor), descriptor, 0.0)
    return descriptor


# ---------------------------------------------------------------------------
# 6. Dataset-level extraction
# ---------------------------------------------------------------------------

def extract_dataset_features(
    X: np.ndarray,
    hist_bins: int = 64,
    texture_regions: int = 4,
    verbose: bool = True,
) -> np.ndarray:
    """
    Extract feature vectors for every image in a dataset batch.

    Iterates over the leading axis of ``X``, calls :func:`combine_features`
    for each sample, and stacks the results into a 2-D feature matrix
    compatible with scikit-learn–style estimators.

    Parameters
    ----------
    X : np.ndarray
        Dataset array, shape ``(N, H, W)`` or ``(N, H, W, 3)``.
        Accepts uint8 or float images.
    hist_bins : int, optional
        Passed through to :func:`combine_features`. Default is ``64``.
    texture_regions : int, optional
        Passed through to :func:`combine_features`. Default is ``4``.
    verbose : bool, optional
        When ``True`` (default) prints a progress line every 100 images and
        a summary upon completion.

    Returns
    -------
    np.ndarray
        Feature matrix of shape ``(N, D)`` where
        ``D = hist_bins + 10 + 12 + 2 * texture_regions²``.
        dtype is ``float64``.

    Raises
    ------
    TypeError
        If ``X`` is not np.ndarray.
    ValueError
        If ``X`` has fewer than 3 dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randint(0, 256, (10, 32, 32), dtype=np.uint8)
    >>> F = extract_dataset_features(X, verbose=False)
    >>> F.shape
    (10, 118)
    """
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be np.ndarray, got {type(X).__name__!r}.")
    if X.ndim < 3:
        raise ValueError(
            f"X must have ≥ 3 dimensions (N, H, W[, C]), got shape {X.shape}."
        )

    N = X.shape[0]
    feature_rows: list[np.ndarray] = []

    for i in range(N):
        if verbose and i > 0 and i % 100 == 0:
            print(f"[features] Processed {i}/{N} images …")

        vec = combine_features(
            X[i],
            hist_bins=hist_bins,
            texture_regions=texture_regions,
        )
        feature_rows.append(vec)

    F = np.stack(feature_rows, axis=0)     # (N, D)

    if verbose:
        print(
            f"[features] Extraction complete: {N} samples → "
            f"feature matrix shape {F.shape}."
        )

    return F


# ---------------------------------------------------------------------------
# 7. Per-family convenience wrappers
# ---------------------------------------------------------------------------

def extract_family_features(
    X: np.ndarray,
    family: str = "all",
    hist_bins: int = 64,
    texture_regions: int = 4,
) -> np.ndarray:
    """
    Extract a single feature family (or all) for an entire dataset.

    Useful for ablation studies where you want to evaluate each feature
    family independently.

    Parameters
    ----------
    X : np.ndarray
        Dataset array, shape ``(N, H, W)`` or ``(N, H, W, 3)``.
    family : str, optional
        One of ``"histogram"``, ``"sobel"``, ``"statistical"``,
        ``"texture"``, or ``"all"`` (default).
    hist_bins : int, optional
        Bin count for histogram family. Default is ``64``.
    texture_regions : int, optional
        Grid size for texture family. Default is ``4``.

    Returns
    -------
    np.ndarray
        Feature matrix ``(N, D_family)``.

    Raises
    ------
    TypeError
        If ``X`` is not np.ndarray.
    ValueError
        If ``family`` is not one of the recognised options, or ``X`` is
        not ≥ 3-D.
    """
    _FAMILIES = {"histogram", "sobel", "statistical", "texture", "all"}
    if family not in _FAMILIES:
        raise ValueError(
            f"family must be one of {_FAMILIES}, got {family!r}."
        )
    if not isinstance(X, np.ndarray) or X.ndim < 3:
        raise ValueError("X must be a np.ndarray with ≥ 3 dimensions.")

    extractors = {
        "histogram":   lambda img: extract_histogram_features(img, bins=hist_bins),
        "sobel":       extract_sobel_features,
        "statistical": extract_statistical_features,
        "texture":     lambda img: extract_texture_features(img, regions=texture_regions),
        "all":         lambda img: combine_features(img, hist_bins, texture_regions),
    }
    fn = extractors[family]
    return np.stack([fn(X[i]) for i in range(X.shape[0])], axis=0)