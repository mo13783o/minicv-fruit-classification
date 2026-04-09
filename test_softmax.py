import numpy as np

from data.dataset_loader import load_dataset
from data.preprocessing import normalize_images

from features.feature_extractor import extract_dataset_features
from models.softmax import train_softmax, predict_softmax


# -------------------------------
# 1) Standardization Function 🔥
# -------------------------------
def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std


# -------------------------------
# 2) Load TRAIN / TEST
# -------------------------------
X_train_img, y_train, classes = load_dataset("dataset/train")
X_test_img, y_test, _ = load_dataset("dataset/test")

print("[INFO] Train:", X_train_img.shape)
print("[INFO] Test :", X_test_img.shape)
print("[INFO] Classes:", classes)


# -------------------------------
# 3) Normalize Images
# -------------------------------
X_train_img = normalize_images(X_train_img)
X_test_img  = normalize_images(X_test_img)


# -------------------------------
# 4) Feature Extraction
# -------------------------------
X_train = extract_dataset_features(X_train_img)
X_test  = extract_dataset_features(X_test_img)

print("[INFO] Features train:", X_train.shape)
print("[INFO] Features test :", X_test.shape)


# -------------------------------
# 5) 🔥 Standardize Features
# -------------------------------
X_train, mean, std = standardize(X_train)
X_test, _, _ = standardize(X_test, mean, std)


# -------------------------------
# 6) Train Softmax
# -------------------------------
result = train_softmax(
    X_train,
    y_train,
    lr=0.05,        # 🔥 higher learning rate
    epochs=300,     # 🔥 more training
    verbose=True
)

W = result["W"]
b = result["b"]


# -------------------------------
# 7) Predict
# -------------------------------
y_pred = predict_softmax(X_test, W, b)


# -------------------------------
# 8) Accuracy
# -------------------------------
acc = np.mean(y_pred == y_test)

print("\n==============================")
print(f"Softmax Accuracy: {acc:.4f}")
print("==============================")


# -------------------------------
# 9) Confusion Matrix
# -------------------------------
def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


cm = confusion_matrix(y_test, y_pred, num_classes=len(classes))

print("\n===== Confusion Matrix =====")
print(cm)
print("============================")