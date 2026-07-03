# Hand Gesture Recognition using MLP, SVM & Hu Moments

### Standalone ML Project - Prodigy InfoTech Internship (Task 04)
---

## 📌 Project Overview
This project develops a hand gesture recognition model using advanced computer vision shape descriptors. It features:
* **Synthetic Gesture Generator:** Programmatically generates hand silhouettes (1,000 images, 10 classes) using OpenCV circle/line drawings with randomized scale, rotations, translations, and gaussian noise.
* **Hu Moments Shape Invariants:** Extracts 7 descriptors invariant to scale, rotation, and translation:
  $$h_i = -\text{sign}(\eta_i) \cdot \log_{10}(|\eta_i|)$$
  This mathematically enables the model to identify gestures even when rotated or shifted.
* **HOG Descriptors:** Captures edge orientations (1,764 features).
* **Multi-Model Comparison:** Trains and compares **SVM (RBF)**, **Multi-Layer Perceptron (MLP)**, and **Random Forest**.

## 🖐️ Gesture Classes
The model classifies the 10 gesture classes from the LeapGestRecog dataset: `01_palm`, `02_l`, `03_fist`, `04_fist_moved`, `05_thumb`, `06_index`, `07_ok`, `08_palm_moved`, `09_c`, `10_down`.

---

## 📈 Model Performance & Results
We trained and evaluated three models on the combined HOG + Hu features:
* **Multi-Layer Perceptron (MLP) Neural Network:** **`80.00%`** Test Accuracy (Best Model)
* **Random Forest Classifier:** **`79.00%`** Test Accuracy
* **Support Vector Machine (SVC):** **`74.50%`** Test Accuracy

### Test Classification Report (MLP):
```
               precision    recall  f1-score   support

      01_palm       0.50      0.65      0.57        20
         02_l       1.00      1.00      1.00        20
      03_fist       0.57      0.40      0.47        20
04_fist_moved       0.52      0.65      0.58        20
     05_thumb       1.00      1.00      1.00        20
     06_index       0.95      1.00      0.98        20
        07_ok       1.00      0.95      0.97        20
08_palm_moved       0.47      0.35      0.40        20
         09_c       1.00      1.00      1.00        20
      10_down       1.00      1.00      1.00        20
```
*Note: The model achieves perfect classification (1.00) on unique shapes (L-shape, Thumbs, Index, OK, C-shape, Down) and handles expected overlaps on shifted classes (Palm vs Palm Moved).*

---

## 🖼️ Visualizations
Plots are saved as `hand_gesture_plots.png`:
![Hand Gesture Classification Plots](hand_gesture_plots.png)

* **Accuracy Bar Comparison:** Compares SVM vs MLP vs Random Forest accuracies.
* **Confusion Matrix:** Shows the test set prediction matrix for the MLP.
* **Validation Grid:** Displays 12 test silhouette frames with true vs predicted classes.

---

## 🚀 How to Run

1. **Batch Pipeline (Synthetic Demo):**
   ```bash
   python gesture_recognition.py
   ```
2. **Batch Pipeline (Real Dataset):**
   ```bash
   python gesture_recognition.py --dataset_path /path/to/leapGestRecog/
   ```
3. **Interactive Jupyter Notebook:**
   Open and execute the cells in `hand_gesture_recognition.ipynb`.
