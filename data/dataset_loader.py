"""
data.dataset_loader
===================
Loads image datasets from a structured directory layout:

    dataset/
        train/
            class_a/
                img1.jpg
                img2.png
                ...
            class_b/
                ...

Uses minicv exclusively for all image I/O and resizing.
"""

import os
import numpy as np

from minicv.io import read_image
from minicv.transforms import resize


# File extensions considered valid image files
_VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_dataset(path, image_size=(64, 64), as_gray=True):
    """
    Load a labelled image dataset from a class-per-folder directory structure.

    Expected layout::

        <path>/
            class_name_1/
                image_a.jpg
                image_b.png
            class_name_2/
                image_c.jpg

    Each sub-directory name becomes a class label. Labels are mapped to
    consecutive integers in alphabetical order of the class name so that
    the mapping is deterministic across runs.

    Parameters
    ----------
    path : str
        Absolute or relative path to the dataset split directory
        (e.g. ``"dataset/train"``).
    image_size : tuple of (int, int), optional
        Target spatial dimensions ``(height, width)`` applied to every image
        via bilinear interpolation. Default is ``(64, 64)``.
    as_gray : bool, optional
        When ``True`` (default) images are converted to grayscale, producing
        arrays of shape ``(H, W)``. When ``False`` RGB arrays ``(H, W, 3)``
        are loaded; the returned ``X`` will have shape ``(N, H, W, 3)``.

    Returns
    -------
    X : np.ndarray
        Image data array.
        - Grayscale: shape ``(N, H, W)``, dtype ``uint8``.
        - RGB:       shape ``(N, H, W, 3)``, dtype ``uint8``.
    y : np.ndarray
        Integer class labels, shape ``(N,)``, dtype ``int64``.
    class_names : list of str
        Sorted list mapping integer index → class name.
        ``class_names[y[i]]`` is the human-readable label for sample ``i``.

    Raises
    ------
    TypeError
        If ``path`` is not a string, or ``image_size`` is not a
        two-element tuple of positive integers.
    ValueError
        If ``path`` does not exist, is not a directory, contains no
        valid sub-directories, or ``image_size`` values are non-positive.
    RuntimeError
        If no valid images could be loaded from any class directory.

    Notes
    -----
    - Files whose extension is not in ``{.jpg, .jpeg, .png, .bmp, .tif,
      .tiff}`` are silently skipped.
    - Files that raise any exception during reading or resizing are
      skipped with a printed warning so that one corrupt file does not
      abort an entire dataset load.
    """
    # ── Input validation ────────────────────────────────────────────────────
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__!r}.")
    if not os.path.exists(path):
        raise ValueError(f"Dataset path does not exist: '{path}'.")
    if not os.path.isdir(path):
        raise ValueError(f"Dataset path is not a directory: '{path}'.")

    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise TypeError("image_size must be a (height, width) tuple.")
    h, w = int(image_size[0]), int(image_size[1])
    if h < 1 or w < 1:
        raise ValueError(
            f"image_size dimensions must be ≥ 1, got ({h}, {w})."
        )

    if not isinstance(as_gray, bool):
        raise TypeError(f"as_gray must be a bool, got {type(as_gray).__name__!r}.")

    # ── Discover class directories ──────────────────────────────────────────
    class_names = sorted(
        entry.name
        for entry in os.scandir(path)
        if entry.is_dir()
    )
    if not class_names:
        raise ValueError(
            f"No sub-directories found in '{path}'. "
            "Expected one directory per class."
        )

    label_map = {name: idx for idx, name in enumerate(class_names)}

    # ── Collect images ──────────────────────────────────────────────────────
    images: list[np.ndarray] = []
    labels: list[int] = []
    skipped = 0

    for class_name in class_names:
        class_dir = os.path.join(path, class_name)
        class_idx = label_map[class_name]
        loaded_for_class = 0

        # Sort filenames for deterministic ordering
        try:
            filenames = sorted(os.listdir(class_dir))
        except PermissionError as exc:
            print(f"[WARNING] Cannot read directory '{class_dir}': {exc}")
            continue

        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _VALID_EXTENSIONS:
                continue

            fpath = os.path.join(class_dir, fname)
            try:
                img = read_image(fpath, as_gray=as_gray)
                img = resize(img, (h, w), method="bilinear")
            except Exception as exc:  # noqa: BLE001
                print(f"[WARNING] Skipping '{fpath}': {exc}")
                skipped += 1
                continue

            images.append(img)
            labels.append(class_idx)
            loaded_for_class += 1

        if loaded_for_class == 0:
            print(
                f"[WARNING] No valid images found in class directory "
                f"'{class_dir}'."
            )

    if not images:
        raise RuntimeError(
            f"No valid images could be loaded from '{path}'. "
            f"Checked extensions: {_VALID_EXTENSIONS}. "
            f"Files skipped due to errors: {skipped}."
        )

    if skipped:
        print(f"[INFO] Dataset loaded. Skipped {skipped} unreadable file(s).")

    # ── Stack into arrays ───────────────────────────────────────────────────
    X = np.stack(images, axis=0)           # (N, H, W) or (N, H, W, 3)
    y = np.array(labels, dtype=np.int64)   # (N,)

    print(
        f"[INFO] Loaded {len(X)} images across {len(class_names)} classes "
        f"from '{path}'."
    )
    return X, y, class_names


def get_class_distribution(y, class_names):
    """
    Compute the number of samples per class.

    Parameters
    ----------
    y : np.ndarray
        Integer label array of shape ``(N,)``.
    class_names : list of str
        Ordered class names as returned by :func:`load_dataset`.

    Returns
    -------
    dict
        Mapping ``{class_name: count}`` for every class in ``class_names``.

    Raises
    ------
    TypeError
        If ``y`` is not a np.ndarray or ``class_names`` is not a list.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(f"y must be np.ndarray, got {type(y).__name__!r}.")
    if not isinstance(class_names, list):
        raise TypeError(
            f"class_names must be a list, got {type(class_names).__name__!r}."
        )

    return {
        name: int(np.sum(y == idx))
        for idx, name in enumerate(class_names)
    }


def train_val_split(X, y, val_ratio=0.2, shuffle=True, seed=42):
    """
    Split arrays ``X`` and ``y`` into training and validation subsets.

    Parameters
    ----------
    X : np.ndarray
        Image array of shape ``(N, ...)``.
    y : np.ndarray
        Label array of shape ``(N,)``.
    val_ratio : float, optional
        Fraction of samples reserved for validation. Must be in ``(0, 1)``.
        Default is ``0.2``.
    shuffle : bool, optional
        Whether to shuffle the dataset before splitting. Default is ``True``.
    seed : int, optional
        Random seed used when ``shuffle=True`` for reproducibility.
        Default is ``42``.

    Returns
    -------
    X_train, X_val : np.ndarray
        Training and validation image arrays.
    y_train, y_val : np.ndarray
        Corresponding label arrays.

    Raises
    ------
    TypeError
        If ``X`` or ``y`` are not np.ndarray.
    ValueError
        If ``X`` and ``y`` have mismatched first dimensions, or ``val_ratio``
        is not in ``(0, 1)``.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be np.ndarray, got {type(X).__name__!r}.")
    if not isinstance(y, np.ndarray):
        raise TypeError(f"y must be np.ndarray, got {type(y).__name__!r}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must have the same first dimension, "
            f"got {X.shape[0]} vs {y.shape[0]}."
        )
    if not isinstance(val_ratio, float) or not (0.0 < val_ratio < 1.0):
        raise ValueError(
            f"val_ratio must be a float in (0, 1), got {val_ratio!r}."
        )

    N = X.shape[0]
    indices = np.arange(N)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    split = int(N * (1.0 - val_ratio))
    train_idx, val_idx = indices[:split], indices[split:]

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]