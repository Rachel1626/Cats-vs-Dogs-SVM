# Task 3: Cats vs Dogs Classification using SVM

## Objective
Implement a Support Vector Machine (SVM) to classify images of cats and dogs.

## Dataset
[Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)

## Setup & Run

1. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib scikit-learn opencv-python
   ```

2. **Download the dataset**
   - From the Kaggle link, download `train.zip`
   - Extract it inside this folder so you get a `train/` directory
   - Structure: `train/cat.0.jpg`, `train/dog.0.jpg`, ...

3. **Run the script**
   ```bash
   python cats_vs_dogs_svm.py
   ```

## Approach
- Loads 500 images per class (adjust `N_SAMPLES` in script)
- Resizes to 64×64, converts to grayscale
- Extracts **HOG (Histogram of Oriented Gradients)** features
- Standardizes features with `StandardScaler`
- Trains SVM with RBF kernel
- Evaluates with accuracy, classification report, confusion matrix

## Notes
- HOG feature extraction + SVM is memory efficient and works well on smaller datasets
- Increase `N_SAMPLES` for better accuracy (requires more RAM/CPU)
