import os
import argparse
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import shuffle

# -------------------------------------------------------------------------
# 1. SYNTHETIC HAND GESTURE GENERATOR (with LeapGestRecog 10 classes)
# -------------------------------------------------------------------------
CLASSES = [
    "01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb",
    "06_index", "07_ok", "08_palm_moved", "09_c", "10_down"
]

def generate_synthetic_hand_image(gesture_class, img_size=(64, 64), seed=None):
    if seed is not None:
        np.random.seed(seed)
        
    img = np.zeros(img_size, dtype=np.uint8)
    cx, cy = img_size[0] // 2, img_size[1] // 2
    r_palm = int(img_size[0] * 0.2)
    
    scale = np.random.uniform(0.8, 1.2)
    tx = np.random.randint(-4, 5)
    ty = np.random.randint(-4, 5)
    
    cx = int(cx * scale) + tx
    cy = int(cy * scale) + ty
    r_palm = int(r_palm * scale)
    
    if gesture_class in ["01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb", "06_index", "07_ok", "08_palm_moved", "10_down"]:
        cv2.circle(img, (cx, cy), r_palm, 255, -1)
        
    if gesture_class == "01_palm" or gesture_class == "08_palm_moved":
        angles = [-75, -45, -15, 15, 45]
        length = int(r_palm * 1.5)
        for angle in angles:
            rad = np.radians(angle - 90)
            fx = int(cx + length * np.cos(rad))
            fy = int(cy + length * np.sin(rad))
            cv2.line(img, (cx, cy), (fx, fy), 255, int(r_palm * 0.35))
            
    elif gesture_class == "02_l":
        cv2.line(img, (cx, cy), (cx, cy - int(r_palm * 1.5)), 255, int(r_palm * 0.35))
        cv2.line(img, (cx, cy), (cx - int(r_palm * 1.4), cy), 255, int(r_palm * 0.35))
        
    elif gesture_class == "03_fist" or gesture_class == "04_fist_moved":
        cv2.circle(img, (cx, cy), int(r_palm * 1.1), 255, -1)
        for dx in [-10, -4, 4, 10]:
            cv2.circle(img, (cx + dx, cy - r_palm), int(r_palm * 0.3), 255, -1)
            
    elif gesture_class == "05_thumb":
        cv2.line(img, (cx, cy), (cx + int(r_palm * 1.2), cy - int(r_palm * 1.2)), 255, int(r_palm * 0.4))
        
    elif gesture_class == "06_index":
        cv2.line(img, (cx, cy), (cx, cy - int(r_palm * 1.6)), 255, int(r_palm * 0.35))
        
    elif gesture_class == "07_ok":
        for dx, dy in [(-5, -20), (5, -22), (15, -20)]:
            cv2.line(img, (cx, cy), (cx + dx, cy + dy), 255, int(r_palm * 0.25))
        cv2.circle(img, (cx - int(r_palm * 0.7), cy + int(r_palm * 0.4)), int(r_palm * 0.5), 255, int(r_palm * 0.2))
        
    elif gesture_class == "09_c":
        cv2.ellipse(img, (cx, cy), (int(r_palm * 1.3), int(r_palm * 1.0)), 0, 45, 315, 255, int(r_palm * 0.45))
        
    elif gesture_class == "10_down":
        cv2.line(img, (cx, cy), (cx + int(r_palm * 1.2), cy + int(r_palm * 1.2)), 255, int(r_palm * 0.4))

    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = np.random.normal(0, 15, img.shape).astype(np.float32)
    noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    
    return noisy_img

# -------------------------------------------------------------------------
# 2. SHAPE MOMENTS & HOG FEATURE EXTRACTION
# -------------------------------------------------------------------------
def extract_hand_features(img, hog_descriptor):
    # 1. HOG Feature
    hog_features = hog_descriptor.compute(img).flatten()
    
    # 2. Hu Moments (scale, rotation, and translation invariant descriptors)
    # Threshold to get clean binary image
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    moments = cv2.moments(thresh)
    hu_moments = cv2.HuMoments(moments).flatten()
    
    # Log scale Hu moments to make them numerically stable
    hu_log = []
    for m in hu_moments:
        if m != 0:
            hu_log.append(-1.0 * np.sign(m) * np.log10(np.abs(m)))
        else:
            hu_log.append(0.0)
            
    # Combine HOG and Hu Moments
    return np.hstack([hog_features, hu_log])

# -------------------------------------------------------------------------
# 3. DATASET LOADER
# -------------------------------------------------------------------------
def load_data(dataset_path=None, samples_per_class=100):
    X = []
    y = []
    hog = cv2.HOGDescriptor(_winSize=(64,64), _blockSize=(16,16), _blockStride=(8,8), _cellSize=(8,8), _nbins=9)

    if dataset_path and os.path.exists(dataset_path):
        print(f"Loading real LeapGestRecog dataset from: {dataset_path}")
        class_counts = {c: 0 for c in CLASSES}
        for root, dirs, files in os.walk(dataset_path):
            folder_name = os.path.basename(root)
            if folder_name in CLASSES:
                label = CLASSES.index(folder_name)
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        if class_counts[folder_name] >= samples_per_class:
                            continue
                        img_path = os.path.join(root, f)
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            img_resized = cv2.resize(img, (64, 64))
                            features = extract_hand_features(img_resized, hog)
                            X.append(features)
                            y.append(label)
                            class_counts[folder_name] += 1
        print("Real data loading complete.")
        if len(X) == 0:
            dataset_path = None
            
    if not dataset_path:
        print("Generating synthetic hand gesture dataset (with rotation/scale/noise invariants)...")
        for label, class_name in enumerate(CLASSES):
            print(f"Generating class: '{class_name}'...")
            for i in range(samples_per_class):
                img = generate_synthetic_hand_image(class_name, img_size=(64, 64), seed=i + label*samples_per_class)
                features = extract_hand_features(img, hog)
                X.append(features)
                y.append(label)
        print("Synthetic generation complete.")
        
    return np.array(X), np.array(y)

# -------------------------------------------------------------------------
# 4. MAIN RUN PIPELINE
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Hand Gesture Recognition Classifier (LeapGestRecog)")
    parser.add_argument("--dataset_path", type=str, default=None, help="Path to the LeapGestRecog root folder (optional)")
    args = parser.parse_args()
    
    X, y = load_data(args.dataset_path, samples_per_class=100)
    X, y = shuffle(X, y, random_state=42)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size:  {X_test.shape[0]} samples")
    print(f"Feature vector size: {X_train.shape[1]} features (HOG + Hu Moments)")
    
    # --- Fit Model 1: Support Vector Machine (SVC) ---
    print("\nTraining Support Vector Machine (SVC) with RBF kernel...")
    svm = SVC(C=10.0, kernel='rbf', gamma='scale', random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    print(f"SVM Test Accuracy: {acc_svm:.4f}")
    
    # --- Fit Model 2: Multi-Layer Perceptron (MLP) ---
    print("\nTraining Multi-Layer Perceptron (MLP) Neural Network...")
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, alpha=1e-4, solver='adam', random_state=42)
    mlp.fit(X_train, y_train)
    y_pred_mlp = mlp.predict(X_test)
    acc_mlp = accuracy_score(y_test, y_pred_mlp)
    print(f"MLP Test Accuracy: {acc_mlp:.4f}")
    
    # --- Fit Model 3: Random Forest Classifier ---
    print("\nTraining Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=150, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Random Forest Test Accuracy: {acc_rf:.4f}")
    
    # Select the best performing model
    models = {"SVM": (svm, acc_svm, y_pred_svm), "MLP": (mlp, acc_mlp, y_pred_mlp), "Random Forest": (rf, acc_rf, y_pred_rf)}
    best_name = max(models, key=lambda k: models[k][1])
    best_model, best_acc, y_pred_best = models[best_name]
    
    print(f"\n---> Best Model Selected: {best_name} with Accuracy: {best_acc:.4f}")
    print(f"\nClassification Report ({best_name} - Test Set):")
    print(classification_report(y_test, y_pred_best, target_names=CLASSES))
    
    # -------------------------------------------------------------------------
    # 5. VISUALIZATION
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(18, 12))
    
    # Plot 1: Model Accuracy Comparison
    plt.subplot(3, 2, 1)
    acc_df = pd.DataFrame({
        'Classifier': ['Support Vector Machine', 'Multi-Layer Perceptron', 'Random Forest'],
        'Accuracy': [acc_svm, acc_mlp, acc_rf]
    })
    sns.barplot(data=acc_df, x='Classifier', y='Accuracy', hue='Classifier', palette='viridis', legend=False)
    plt.ylim(0.5, 1.05)
    plt.title('Classifier Accuracy Comparison (Hu + HOG features)', fontsize=14)
    for index, row in acc_df.iterrows():
        plt.text(index, row['Accuracy'] + 0.01, f"{row['Accuracy']*100:.2f}%", color='black', ha="center", fontweight='bold')

    # Plot 2: Confusion Matrix for the best model
    plt.subplot(3, 2, 2)
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Confusion Matrix on Test Set ({best_name})', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    
    # Plot 3: Display 12 Sample Predictions
    np.random.seed(99)
    test_indices = np.random.choice(len(X_test), 12, replace=False)
    sample_images, sample_true_lbls, sample_pred_lbls = [], [], []
    
    for idx in test_indices:
        true_lbl = y_test[idx]
        pred_lbl = y_pred_best[idx]
        class_name = CLASSES[true_lbl]
        img = generate_synthetic_hand_image(class_name, img_size=(64, 64), seed=int(idx))
        sample_images.append(img)
        sample_true_lbls.append(true_lbl)
        sample_pred_lbls.append(pred_lbl)
        
    for idx in range(12):
        ax = fig.add_subplot(3, 6, idx + 7)
        ax.imshow(sample_images[idx], cmap='gray')
        true_clean = CLASSES[sample_true_lbls[idx]].split('_')[1] if '_' in CLASSES[sample_true_lbls[idx]] else CLASSES[sample_true_lbls[idx]]
        pred_clean = CLASSES[sample_pred_lbls[idx]].split('_')[1] if '_' in CLASSES[sample_pred_lbls[idx]] else CLASSES[sample_pred_lbls[idx]]
        color = 'green' if sample_true_lbls[idx] == sample_pred_lbls[idx] else 'red'
        ax.set_title(f"True: {true_clean}\nPred: {pred_clean}", color=color)
        ax.axis('off')
        
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), "hand_gesture_plots.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\nUpgraded hand gesture plots saved to: {plot_path}")

if __name__ == "__main__":
    main()
