import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

DATA_URL = "https://www.kaggle.com/c/dogs-vs-cats/data"
TRAIN_DIR = "train"
IMG_SIZE = 64
N_SAMPLES = 500  # images per class (adjust if low on RAM)

def load_data():
    if not os.path.isdir(TRAIN_DIR):
        print(f"'{TRAIN_DIR}/' folder not found.")
        print(f"Download dataset from: {DATA_URL}")
        print("Extract train.zip into this folder so you have 'train/cat.0.jpg', 'train/dog.0.jpg', etc.")
        exit(1)

    images, labels = [], []
    classes = [('cat', 0), ('dog', 1)]

    for name, label in classes:
        files = sorted([f for f in os.listdir(TRAIN_DIR) if f.startswith(name) and f.endswith('.jpg')])
        selected = files[:N_SAMPLES]
        for fname in selected:
            path = os.path.join(TRAIN_DIR, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label)
        print(f"Loaded {len(selected)} {name} images")

    return np.array(images), np.array(labels)

def extract_hog_features(images):
    hog = cv2.HOGDescriptor(
        _winSize=(IMG_SIZE, IMG_SIZE),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )
    features = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        feat = hog.compute(gray)
        features.append(feat.flatten())
    return np.array(features)

def main():
    print("Loading images...")
    images, labels = load_data()
    print(f"Total images: {len(images)}, shape: {images[0].shape}")

    print("Extracting HOG features...")
    X = extract_hog_features(images)
    y = labels
    print(f"Feature vector size per image: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("\nTraining SVM (this may take a while)...")
    svm = SVC(kernel='rbf', gamma='scale', C=1.0, random_state=42)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax1 = axes[0]
    ax1.imshow(cm, cmap='Blues', interpolation='nearest')
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(['Cat', 'Dog'])
    ax1.set_yticklabels(['Cat', 'Dog'])
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")
    ax1.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, cm[i, j], ha='center', va='center', fontsize=14, color='white' if cm[i, j] > cm.max()/2 else 'black')

    ax2 = axes[1]
    classes = ['Cat', 'Dog']
    correct = [cm[0, 0], cm[1, 1]]
    incorrect = [cm[0, 1], cm[1, 0]]
    x = np.arange(len(classes))
    width = 0.35
    ax2.bar(x - width/2, correct, width, label='Correct', color='green', alpha=0.7)
    ax2.bar(x + width/2, incorrect, width, label='Incorrect', color='red', alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes)
    ax2.set_ylabel("Count")
    ax2.set_title("Correct vs Incorrect Predictions")
    ax2.legend()
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig("svm_results.png", dpi=150)
    print("\nPlot saved as 'svm_results.png'")
    plt.show()

    print("\n--- Sample Predictions ---")
    idxs = np.random.choice(len(X_test), 10, replace=False)
    for i in idxs:
        actual = "Dog" if y_test[i] == 1 else "Cat"
        predicted = "Dog" if y_pred[i] == 1 else "Cat"
        mark = "✓" if actual == predicted else "✗"
        print(f"  {mark} Actual: {actual:4s} | Predicted: {predicted:4s}")

if __name__ == "__main__":
    main()
