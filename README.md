# Machine Learning Models - Computer Vision Projects

This repository contains two portfolio-grade machine learning projects focused on computer vision, feature engineering, and model classification. 

---

## 🚀 Projects Overview

### 🖐️ 1. [Hand Gesture Recognition (Hu Moments + MLP/SVM)](task_04_hand_gesture)
* **Goal:** Identify and classify 10 different hand gestures.
* **Methodology:** Includes a synthetic hand gesture silhouette generator with random rotations, translations, and noise. Extracts **Hu Moments** (7 rotation and scale-invariant shape moments) in addition to **HOG** contours. Trains and compares **MLP Neural Network**, **Random Forest**, and **SVM (SVC)**.
* **Results:** MLP Classifier selected as best model, reaching **`80.00%`** test accuracy.
* **Main Files:** [gesture_recognition.py](task_04_hand_gesture/gesture_recognition.py) | [hand_gesture_recognition.ipynb](task_04_hand_gesture/hand_gesture_recognition.ipynb) | [Plots](task_04_hand_gesture/hand_gesture_plots.png)

### 🍎🍕 2. [Food Item Recognition & Calorie Estimator (GBDT/RF/SVM)](task_05_food_recognition)
* **Goal:** Recognize food items from images and estimate their calorie content based on serving sizes.
* **Methodology:** Integrates a serving calorie database. Preprocesses and downloads food items (Pizza, Burger, Salad, Apple). Extracts color histograms (color profiles) and HOG shape descriptors, trains and compares **HistGradientBoosting (GBDT)**, **Random Forest**, and **SVM**, and overlays predicted serving calories onto test images.
* **Results:** GBDT Classifier selected as best model, reaching **`95.83%`** test accuracy.
* **Main Files:** [food_calorie_estimator.py](task_05_food_recognition/food_calorie_estimator.py) | [food_calorie_estimator.ipynb](task_05_food_recognition/food_calorie_estimator.ipynb) | [Plots](task_05_food_recognition/food_calorie_plots.png)

---

## 🛠️ Installation & Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Anirudh-ak25/Machine-Learning-models.git
   cd Machine-Learning-models
   ```
2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `opencv-python`, and `pillow`.*
3. **Running Notebooks:**
   Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
   Open the `.ipynb` notebook file inside either task folder to run and test the pipelines interactively.
