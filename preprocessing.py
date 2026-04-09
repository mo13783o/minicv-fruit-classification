import numpy as np

def normalize_images(X):
    """
    Normalize images to range [0, 1]
    """
    X = X.astype(np.float32)
    return X / 255.0