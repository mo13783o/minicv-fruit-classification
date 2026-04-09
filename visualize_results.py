import numpy as np
import matplotlib.pyplot as plt

from data.dataset_loader import load_dataset
from data.preprocessing import normalize_images
from features.feature_extractor import extract_dataset_features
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
# Confusion Matrix
# -------------------------------
def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


# -------------------------------
# Load Data
# -------------------------------
X_train_img, y_train, classes = load_dataset("dataset/train")
X_test_img, y_test, _ = load_dataset("dataset/test")

X_train_img = normalize_images(X_train_img)
X_test_img  = normalize_images(X_test_img)

X_train = extract_dataset_features(X_train_img)
X_test  = extract_dataset_features(X_test_img)

# Standardize
X_train, mean, std = standardize(X_train)
X_test, _, _ = standardize(X_test, mean, std)


# -------------------------------
# Train Softmax
# -------------------------------
result = train_softmax(X_train, y_train, lr=0.05, epochs=300, verbose=False)

W = result["W"]
b = result["b"]

loss_history = result["loss_history"]
acc_history  = result["acc_history"]


# -------------------------------
# Predictions
# -------------------------------
y_pred = predict_softmax(X_test, W, b)


# -------------------------------
# Plot 1: Loss Curve
# -------------------------------
plt.figure()
plt.plot(loss_history)
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.show()


# -------------------------------
# Plot 2: Accuracy Curve
# -------------------------------
plt.figure()
plt.plot(acc_history)
plt.title("Training Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid()
plt.show()


# -------------------------------
# Plot 3: Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred, len(classes))

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()

plt.xticks(range(len(classes)), classes, rotation=45)
plt.yticks(range(len(classes)), classes)

plt.show()