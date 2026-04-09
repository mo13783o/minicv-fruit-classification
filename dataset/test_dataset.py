
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from dataset.dataset_loader import load_dataset

X, y, classes = load_dataset("dataset/train")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", classes)