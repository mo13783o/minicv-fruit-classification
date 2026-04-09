import numpy as np

from data.dataset_loader import load_dataset
from data.preprocessing import normalize_images

from features.feature_extractor import extract_dataset_features
from models.knn import knn_predict, knn_accuracy
from models.softmax import train_softmax, predict_softmax


# -------------------------------
# Standardization
# -------------------------------
def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std


# -------------------------------
# Load Data
# -------------------------------
X_train_img, y_train, _ = load_dataset("dataset/train")
X_test_img, y_test, _ = load_dataset("dataset/test")

X_train_img = normalize_images(X_train_img)
X_test_img  = normalize_images(X_test_img)

X_train = extract_dataset_features(X_train_img)
X_test  = extract_dataset_features(X_test_img)


# -------------------------------
# KNN
# -------------------------------
y_pred_knn = knn_predict(X_train, y_train, X_test, k=3)
acc_knn = knn_accuracy(y_test, y_pred_knn)


# -------------------------------
# Softmax
# -------------------------------
X_train, mean, std = standardize(X_train)
X_test, _, _ = standardize(X_test, mean, std)

result = train_softmax(X_train, y_train, lr=0.05, epochs=300, verbose=False)

W = result["W"]
b = result["b"]

y_pred_sm = predict_softmax(X_test, W, b)
acc_sm = np.mean(y_pred_sm == y_test)


# -------------------------------
# Print Comparison
# -------------------------------
print("\n===== Model Comparison =====")
print(f"KNN Accuracy     : {acc_knn:.4f}")
print(f"Softmax Accuracy : {acc_sm:.4f}")
print("============================")