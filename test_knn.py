import numpy as np

from data.dataset_loader import load_dataset
from data.preprocessing import normalize_images
from data.augmentation import add_noise

from features.feature_extractor import extract_dataset_features
from models.knn import knn_predict, knn_accuracy


# -------------------------------
# 1) Load TRAIN and TEST separately
# -------------------------------
X_train_img, y_train, classes = load_dataset("dataset/train")
X_test_img, y_test, _ = load_dataset("dataset/test")

print("[INFO] Train Loaded:", X_train_img.shape)
print("[INFO] Test Loaded:", X_test_img.shape)
print("[INFO] Classes:", classes)


# -------------------------------
# 2) Normalize
# -------------------------------
X_train_img = normalize_images(X_train_img)
X_test_img  = normalize_images(X_test_img)


# -------------------------------
# 3) Add Noise (optional but recommended 🔥)
# -------------------------------
X_test_img = np.array([
    add_noise(img, noise_level=0.2) for img in X_test_img
])


# -------------------------------
# 4) Extract Features
# -------------------------------
X_train = extract_dataset_features(X_train_img)
X_test  = extract_dataset_features(X_test_img)

print("[INFO] Feature shape (train):", X_train.shape)
print("[INFO] Feature shape (test):", X_test.shape)


# -------------------------------
# 5) KNN Evaluation
# -------------------------------
print("\n===== KNN Evaluation (Realistic Test) =====")

for k in [1, 3, 5, 7, 15]:
    y_pred = knn_predict(X_train, y_train, X_test, k=k)
    acc = knn_accuracy(y_test, y_pred)

    print(f"k = {k:<2} → Accuracy = {acc:.4f}")

print("===========================================")


# -------------------------------
# 6) Sanity Check (Random Labels)
# -------------------------------
print("\n===== Sanity Check =====")

y_random = y_test.copy()
np.random.shuffle(y_random)

random_acc = knn_accuracy(y_random, y_pred)
print(f"Random Accuracy ≈ {random_acc:.4f} (should be ~0.16)")

print("================================")