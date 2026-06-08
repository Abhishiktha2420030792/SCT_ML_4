# 🖐️ Hand Gesture Recognition System

<p align="center">
  <img src="screenshots/dataset_samples.png" alt="Dataset Samples" width="700"/>
</p>

> Classify hand gestures from images using **HOG features**, **SVM**, and **Random Forest** — with a bonus real-time webcam mode powered by **MediaPipe**.

---

## 📌 Project Overview

This project implements a complete **Hand Gesture Recognition System** using classical machine learning. Images from the **LeapGestRecog** dataset are preprocessed, converted to HOG feature vectors, and fed into two classifiers (SVM and Random Forest). The best-performing model is saved and used for single-image prediction as well as a live webcam demo.

---

## ✨ Features

- 📂 Automatic dataset loading from LeapGestRecog folder structure
- 🖼️ Image preprocessing: grayscale conversion, resize to 64×64, normalisation
- 🔬 HOG (Histogram of Oriented Gradients) feature extraction with visualisation
- 🤖 Two trained classifiers: **SVM (RBF kernel)** and **Random Forest**
- 📊 Full evaluation: accuracy scores, classification report, confusion matrix
- 📈 Train vs Test accuracy comparison chart
- 🔮 Single-image prediction module with labelled output
- 📹 Real-time gesture recognition via webcam (MediaPipe hand detection)
- 💾 Model persistence with `joblib` (`.pkl` file)

---

## 🗂️ Dataset Information

| Property | Value |
|----------|-------|
| Name | LeapGestRecog |
| Source | [Kaggle](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) |
| Gestures | 10 classes |
| Subjects | 10 participants |
| Images | ~20,000 PNG frames |
| Format | Grayscale infrared images |

### Gesture Classes

| Folder | Label |
|--------|-------|
| `01_palm` | Palm |
| `02_l` | L |
| `03_fist` | Fist |
| `04_fist_moved` | Fist Moved |
| `05_thumb` | Thumb |
| `06_index` | Index |
| `07_ok` | OK |
| `08_palm_moved` | Palm Moved |
| `09_c` | C |
| `10_down` | Down |

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| Python 3.10+ | Core language |
| OpenCV | Image loading & webcam capture |
| scikit-image | HOG feature extraction |
| scikit-learn | SVM, Random Forest, metrics |
| MediaPipe | Real-time hand landmark detection |
| NumPy / Pandas | Numerical processing & reporting |
| Matplotlib / Seaborn | Visualisations & confusion matrix |
| joblib | Model serialisation |
| Jupyter | Interactive notebook |

---

## ⚙️ Installation

### 1. Clone / Download the project
```bash
git clone https://github.com/your-username/hand-gesture-recognition.git
cd HAND_GESTURE_RECOGNITION
```

### 2. (Recommended) Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download **LeapGestRecog** from [Kaggle](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) and extract to:
```
C:\Users\abhis\OneDrive\Desktop\archive\leapGestRecog\
```
*(or update `DATASET_PATH` at the top of `hand_gesture_recognition.py`)*

---

## 🚀 Usage

### Option A — Python Script
```bash
python hand_gesture_recognition.py
```

### Option B — Jupyter Notebook
```bash
jupyter notebook hand_gesture_recognition.ipynb
```
Run cells top-to-bottom; the last cell launches the webcam demo (press **Q** to exit).

### Predict on your own image
```python
import joblib
from hand_gesture_recognition import predict_gesture

bundle = joblib.load('models/gesture_model.pkl')
label  = predict_gesture(
    'path/to/your/image.png',
    bundle['model'],
    bundle['scaler'],
    bundle['label_encoder'],
    save_path='screenshots/my_prediction.png'
)
print(f'Predicted gesture: {label}')
```

---

## 📊 Results

| Model | Train Accuracy | Test Accuracy |
|-------|---------------|--------------|
| SVM (RBF, C=10) | ~99% | ~97–99% |
| Random Forest (200 trees) | ~100% | ~95–98% |

> Exact numbers depend on the random split; re-run to reproduce.

<p align="center">
  <img src="screenshots/accuracy_graph.png" alt="Accuracy Graph" width="500"/>
</p>

<p align="center">
  <img src="screenshots/confusion_matrix.png" alt="Confusion Matrix" width="700"/>
</p>

---

## 📁 Project Structure

```
HAND_GESTURE_RECOGNITION/
│
├── dataset/                          ← (not committed – too large)
│   ├── gesture_1/
│   └── ...
│
├── models/
│   └── gesture_model.pkl             ← saved best model
│
├── screenshots/
│   ├── dataset_samples.png
│   ├── confusion_matrix.png
│   ├── accuracy_graph.png
│   ├── prediction_output_1.png
│   └── prediction_output_2.png
│
├── hand_gesture_recognition.ipynb    ← interactive notebook
├── hand_gesture_recognition.py       ← standalone script
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📸 Screenshots to Capture for Submission

| Screenshot | Description |
|-----------|-------------|
| `dataset_samples.png` | Grid of one image per gesture class |
| `confusion_matrix.png` | Heatmaps for SVM and Random Forest |
| `accuracy_graph.png` | Train vs Test bar chart |
| `prediction_output_1.png` | Predicted label on frame_00_01_0001 |
| `prediction_output_2.png` | Predicted label on frame_00_01_0002 |

---

## 🔮 Future Improvements

- [ ] **CNN (Convolutional Neural Network)** for higher accuracy via deep features
- [ ] **Data augmentation** (flip, rotate, zoom) to improve generalisation
- [ ] **MediaPipe landmark features** as an alternative to HOG
- [ ] **Hyperparameter tuning** with `GridSearchCV`
- [ ] **Web deployment** using Flask or Streamlit
- [ ] **Mobile app** integration via TensorFlow Lite
- [ ] **Multi-hand** gesture support

---

## 👤 Author

**S .Lakshmi Abhishiktha**  
Hand Gesture Recognition – ML Project  
Tools: Python · OpenCV · scikit-learn · MediaPipe

---

## 📄 License

This project is for educational purposes. The LeapGestRecog dataset is provided by GTI-UPM under its own terms.
