import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from minicv.io import read_image
from minicv.transforms import resize


def load_dataset(path, image_size=(64, 64)):
    X = []
    y = []

    class_names = sorted(os.listdir(path))

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(path, class_name)

        if not os.path.isdir(class_path):
            continue

        for file in os.listdir(class_path):
            img_path = os.path.join(class_path, file)

            try:
                img = read_image(img_path, as_gray=True)
                img = resize(img, image_size)

                X.append(img)
                y.append(label)

            except Exception:
                continue

    return np.array(X), np.array(y), class_names