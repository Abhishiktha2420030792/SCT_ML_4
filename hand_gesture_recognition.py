"""
Hand Gesture Recognition System
================================
Uses HOG features + SVM / Random Forest to classify hand gestures
from the LeapGestRecog dataset.

Run: python hand_gesture_recognition.py
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")          # headless – swap to "TkAgg" if you want pop-ups
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
from skimage.feature import hog          # pip install scikit-image (already via scikit-learn)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_PATH = r"C:\Users\abhis\OneDrive\Desktop\HAND_GESTURE_RECOGNITION\leapGestRecog"
IMG_SIZE      = (64, 64)
TEST_SIZE     = 0.2
RANDOM_STATE  = 42
MODEL_DIR     = "models"
SCREENSHOT_DIR = "screenshots"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# GESTURE LABEL MAP  (LeapGestRecog folder names)
# ─────────────────────────────────────────────
GESTURE_LABELS = {
    "01_palm":        "Palm",
    "02_l":           "L",
    "03_fist":        "Fist",
    "04_fist_moved":  "Fist Moved",
    "05_thumb":       "Thumb",
    "06_index":       "Index",
    "07_ok":          "OK",
    "08_palm_moved":  "Palm Moved",
    "09_c":           "C",
    "10_down":        "Down",
}


# ══════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════
def load_dataset(dataset_path: str):
    """
    Walk the LeapGestRecog directory structure:
        leapGestRecog/
            00/   ← subject folder
                01_palm/
                    frame_00_01_0001.png …
    Returns images (N, H, W), labels (N,), class_names list.
    """
    images, labels = [], []

    # Collect all subject sub-folders
    subject_dirs = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    print(f"Found {len(subject_dirs)} subject folder(s): {subject_dirs}")

    for subject in subject_dirs:
        subject_path = os.path.join(dataset_path, subject)
        gesture_dirs = sorted([
            d for d in os.listdir(subject_path)
            if os.path.isdir(os.path.join(subject_path, d))
        ])

        for gesture_folder in gesture_dirs:
            gesture_path = os.path.join(subject_path, gesture_folder)
            # Map folder name → human label
            label = GESTURE_LABELS.get(gesture_folder, gesture_folder)

            img_files = (
                glob.glob(os.path.join(gesture_path, "*.png")) +
                glob.glob(os.path.join(gesture_path, "*.jpg")) +
                glob.glob(os.path.join(gesture_path, "*.jpeg"))
            )

            for img_path in img_files:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, IMG_SIZE)
                img = img.astype(np.float32) / 255.0   # normalise
                images.append(img)
                labels.append(label)

    images = np.array(images)
    labels = np.array(labels)
    class_names = sorted(list(set(labels)))

    print(f"\nTotal images loaded : {len(images)}")
    print(f"Gesture classes     : {class_names}\n")
    return images, labels, class_names


# ══════════════════════════════════════════════
# 2. VISUALISE SAMPLE IMAGES
# ══════════════════════════════════════════════
def plot_sample_images(images, labels, class_names, save_path):
    """Show one sample per class."""
    n_classes = len(class_names)
    cols = min(n_classes, 5)
    rows = (n_classes + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    fig.patch.set_facecolor("#1a1a2e")
    axes = np.array(axes).flatten()

    for i, cls in enumerate(class_names):
        idx = np.where(labels == cls)[0]
        if len(idx) == 0:
            continue
        sample = images[idx[0]]
        axes[i].imshow(sample, cmap="gray")
        axes[i].set_title(cls, color="white", fontsize=10, fontweight="bold")
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Images per Gesture Class",
                 color="white", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {save_path}")


# ══════════════════════════════════════════════
# 3. HOG FEATURE EXTRACTION
# ══════════════════════════════════════════════
def extract_hog_features(images):
    """Extract HOG descriptors for every image."""
    features = []
    for img in tqdm(images, desc="Extracting HOG features"):
        img_uint8 = (img * 255).astype(np.uint8)
        feat = hog(
            img_uint8,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        features.append(feat)
    return np.array(features)


# ══════════════════════════════════════════════
# 4. MODEL TRAINING
# ══════════════════════════════════════════════
def train_models(X_train, X_test, y_train, y_test):
    """Train SVM and Random Forest; return results dict."""
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    results = {}

    # — SVM —
    print("Training SVM …")
    svm = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=RANDOM_STATE)
    svm.fit(X_train_sc, y_train)
    y_pred_svm  = svm.predict(X_test_sc)
    acc_svm     = accuracy_score(y_test, y_pred_svm)
    train_acc_svm = accuracy_score(y_train, svm.predict(X_train_sc))
    print(f"  SVM Test Accuracy  : {acc_svm:.4f}")

    results["SVM"] = {
        "model": svm, "scaler": scaler,
        "y_pred": y_pred_svm,
        "test_acc": acc_svm, "train_acc": train_acc_svm,
    }

    # — Random Forest —
    print("Training Random Forest …")
    rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)      # RF doesn't need scaling
    y_pred_rf   = rf.predict(X_test)
    acc_rf      = accuracy_score(y_test, y_pred_rf)
    train_acc_rf = accuracy_score(y_train, rf.predict(X_train))
    print(f"  Random Forest Test Accuracy : {acc_rf:.4f}")

    results["Random Forest"] = {
        "model": rf, "scaler": None,
        "y_pred": y_pred_rf,
        "test_acc": acc_rf, "train_acc": train_acc_rf,
    }

    return results, X_train_sc, X_test_sc


# ══════════════════════════════════════════════
# 5. EVALUATION PLOTS
# ══════════════════════════════════════════════
def plot_confusion_matrix(y_test, y_pred, class_names, title, save_path):
    cm = confusion_matrix(y_test, y_pred, labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="#0f3460", ax=ax,
                annot_kws={"size": 9, "color": "white"})

    ax.set_title(f"Confusion Matrix – {title}",
                 color="white", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted", color="#e94560", fontsize=11)
    ax.set_ylabel("Actual",    color="#e94560", fontsize=11)
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {save_path}")


def plot_accuracy_comparison(results, save_path):
    models      = list(results.keys())
    train_accs  = [results[m]["train_acc"] for m in models]
    test_accs   = [results[m]["test_acc"]  for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars1 = ax.bar(x - width/2, train_accs, width,
                   label="Train Accuracy", color="#e94560", alpha=0.9)
    bars2 = ax.bar(x + width/2, test_accs,  width,
                   label="Test Accuracy",  color="#0f3460", alpha=0.9,
                   edgecolor="#e94560", linewidth=1.5)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2%}", ha="center", va="bottom",
                color="white", fontsize=9, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2%}", ha="center", va="bottom",
                color="white", fontsize=9, fontweight="bold")

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, color="white", fontsize=11)
    ax.set_ylabel("Accuracy", color="white")
    ax.set_title("Train vs Test Accuracy Comparison",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#0f3460")
    ax.spines["left"].set_color("#0f3460")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#16213e", edgecolor="#0f3460",
              labelcolor="white", fontsize=10)
    ax.yaxis.grid(True, color="#0f3460", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {save_path}")


# ══════════════════════════════════════════════
# 6. PREDICTION ON A SINGLE IMAGE
# ══════════════════════════════════════════════
def predict_gesture(image_path: str, model, scaler, label_encoder,
                    save_path: str = None):
    """
    Load one image → extract HOG → predict → display / save result.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return None

    img_resized  = cv2.resize(img, IMG_SIZE)
    img_norm     = img_resized.astype(np.float32) / 255.0
    img_uint8    = (img_norm * 255).astype(np.uint8)

    feat = hog(img_uint8, orientations=9,
               pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys").reshape(1, -1)

    if scaler is not None:
        feat = scaler.transform(feat)

    pred_encoded = model.predict(feat)[0]
    # pred_encoded is already the string label (we fit on strings)
    label = pred_encoded

    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.imshow(img_resized, cmap="gray")
    ax.set_title(f"Predicted: {label}",
                 color="#e94560", fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Saved → {save_path}")
    plt.close()
    return label


# ══════════════════════════════════════════════
# 7. REAL-TIME GESTURE RECOGNITION (BONUS)
# ══════════════════════════════════════════════
def realtime_recognition(model, scaler, class_names):
    """
    Live webcam loop using MediaPipe for hand detection and the
    trained model for gesture classification.
    Press 'q' to quit.
    """
    try:
        import mediapipe as mp
    except ImportError:
        print("[WARN] mediapipe not installed – skipping real-time demo.")
        return

    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARN] Could not open webcam.")
        return

    print("\n[INFO] Real-time recognition started. Press 'q' to quit.\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            label  = "No Hand Detected"

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Crop bounding box around the hand
                h, w, _ = frame.shape
                xs = [lm.x for lm in result.multi_hand_landmarks[0].landmark]
                ys = [lm.y for lm in result.multi_hand_landmarks[0].landmark]
                x1 = max(0, int(min(xs) * w) - 20)
                y1 = max(0, int(min(ys) * h) - 20)
                x2 = min(w, int(max(xs) * w) + 20)
                y2 = min(h, int(max(ys) * h) + 20)

                hand_roi = frame[y1:y2, x1:x2]
                if hand_roi.size > 0:
                    gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                    gray = cv2.resize(gray, IMG_SIZE)
                    norm = gray.astype(np.float32) / 255.0

                    feat = hog(
                        (norm * 255).astype(np.uint8),
                        orientations=9, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), block_norm="L2-Hys"
                    ).reshape(1, -1)

                    if scaler is not None:
                        feat = scaler.transform(feat)

                    label = model.predict(feat)[0]

            # Overlay
            cv2.rectangle(frame, (0, 0), (350, 40), (26, 26, 46), -1)
            cv2.putText(frame, f"Gesture: {label}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (233, 69, 96), 2, cv2.LINE_AA)
            cv2.imshow("Hand Gesture Recognition – Press Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
def main():
    print("=" * 60)
    print("   HAND GESTURE RECOGNITION SYSTEM")
    print("=" * 60)

    # 1. Load dataset
    images, labels, class_names = load_dataset(DATASET_PATH)

    # 2. Sample visualisation
    plot_sample_images(
        images, labels, class_names,
        os.path.join(SCREENSHOT_DIR, "dataset_samples.png")
    )

    # 3. HOG feature extraction
    print("\nExtracting HOG features …")
    X = extract_hog_features(images)
    print(f"Feature vector shape : {X.shape}")

    # 4. Encode labels & split
    le = LabelEncoder()
    y  = le.fit_transform(labels)

    X_train, X_test, y_train_enc, y_test_enc = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    y_train = le.inverse_transform(y_train_enc)
    y_test  = le.inverse_transform(y_test_enc)

    print(f"\nTrain size : {len(X_train)}")
    print(f"Test  size : {len(X_test)}")

    # 5. Train models
    print("\n" + "=" * 60)
    results, X_train_sc, X_test_sc = train_models(
        X_train, X_test, y_train, y_test
    )

    # 6. Evaluation
    print("\n" + "=" * 60)
    for name, res in results.items():
        print(f"\n── {name} ──")
        print(f"  Train Accuracy : {res['train_acc']:.4f}")
        print(f"  Test  Accuracy : {res['test_acc']:.4f}")
        print("\n" + classification_report(
            y_test, res["y_pred"], target_names=class_names, zero_division=0
        ))

        plot_confusion_matrix(
            y_test, res["y_pred"], class_names, name,
            os.path.join(SCREENSHOT_DIR,
                         f"confusion_matrix_{name.replace(' ', '_')}.png")
        )

    # 7. Accuracy comparison plot
    plot_accuracy_comparison(
        results,
        os.path.join(SCREENSHOT_DIR, "accuracy_graph.png")
    )

    # 8. Pick best model & save
    best_name = max(results, key=lambda k: results[k]["test_acc"])
    best      = results[best_name]
    print(f"\n✅  Best model: {best_name}  "
          f"(Test Accuracy: {best['test_acc']:.4f})")

    model_path = os.path.join(MODEL_DIR, "gesture_model.pkl")
    joblib.dump({
        "model":        best["model"],
        "scaler":       best["scaler"],
        "label_encoder": le,
        "class_names":  class_names,
    }, model_path)
    print(f"Model saved → {model_path}")

    # 9. Demo prediction on the two provided sample images
    sample_images = [
    r"leapGestRecog\00\01_palm\frame_00_01_0001.png",
    r"leapGestRecog\00\01_palm\frame_00_01_0002.png",
    ]   
    for i, img_path in enumerate(sample_images, 1):
        if os.path.exists(img_path):
            predict_gesture(
                img_path,
                best["model"], best["scaler"], le,
                save_path=os.path.join(
                    SCREENSHOT_DIR, f"prediction_output_{i}.png"
                )
            )

    # 10. Real-time (optional – comment out if no webcam)
    print("\nStarting real-time recognition … (close window or press Q to exit)")
    # realtime_recognition(best["model"], best["scaler"], class_names)


if __name__ == "__main__":
    main()
