from data.dataset_loader import load_dataset
from features.feature_extractor import extract_dataset_features

# load data
X, y, classes = load_dataset("dataset/train")

print("Loaded:", X.shape)

# extract features
features = extract_dataset_features(X)

print("Feature shape:", features.shape)