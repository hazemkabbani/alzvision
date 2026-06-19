# AlzVision 🧠

**Alzheimer's Disease Detection from MRI Scans using YOLOv8**

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://ultralytics.com)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-91.03%25-brightgreen)]()
[![Val Accuracy](https://img.shields.io/badge/Val%20Top--1-100%25-green)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey)]()

> Graduation Project — Computer Engineering

---

## Problem

Alzheimer's disease affects over 55 million people worldwide. Early-stage diagnosis is critical but difficult — manual MRI analysis is time-consuming and prone to human error. This project applies deep learning (YOLOv8 transfer learning) to classify Alzheimer's severity from brain MRI scans automatically.

---

## Dataset

| Property | Details |
|----------|---------|
| Source | [Augmented Alzheimer MRI Dataset — Kaggle](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset) |
| Total Images | ~34,000 MRI scans |
| Classes | 4 |
| Split | Train / Validation / Test |

**4 Classes:**

| Class | Description |
|-------|-------------|
| `NonDemented` | No cognitive impairment |
| `VeryMildDemented` | Earliest detectable stage |
| `MildDemented` | Mild cognitive decline |
| `ModerateDemented` | Significant cognitive decline |

---

## Model

| Property | Details |
|----------|---------|
| Architecture | YOLOv8s-cls (classification head) |
| Pretrained on | ImageNet |
| Fine-tuned on | Alzheimer MRI Dataset |
| Input size | 224×224 |
| Epochs | 47 |
| Optimizer | SGD with cosine LR decay |

---

## Results

| Metric | Score |
|--------|-------|
| **Test Accuracy (external)** | **91.03%** |
| Val Top-1 Accuracy | 100% |
| Val Top-5 Accuracy | 100% |
| Final Val Loss | 0.00041 |

### Training Curves
![Training Results](results/results.png)

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix_normalized.png)

### Sample Predictions
| | |
|--|--|
| ![Sample 1](sample_predictions/sample_01.png) | ![Sample 2](sample_predictions/sample_02.png) |
| ![Sample 3](sample_predictions/sample_03.png) | ![Sample 4](sample_predictions/sample_04.png) |

---

## How to Run

### Training (Google Colab recommended)
```bash
# Open the notebook in Colab
# alzheimer_detection_yolov8.ipynb

# Install dependencies
pip install ultralytics kagglehub
```

### Inference with pretrained model
```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model("path/to/mri_image.jpg")

# Classes: 0=MildDemented, 1=ModerateDemented, 2=NonDemented, 3=VeryMildDemented
print(results[0].probs.top1)
```

---

## Project Structure

```
alzvision/
├── alzheimer_detection_yolov8.ipynb   # Full training pipeline
├── best.pt                            # Trained YOLOv8s-cls weights
├── results/
│   ├── results.png                    # Training curves (loss, accuracy)
│   ├── results.csv                    # Per-epoch metrics
│   ├── confusion_matrix.png           # Confusion matrix
│   └── confusion_matrix_normalized.png
└── sample_predictions/                # Example model outputs
    ├── sample_01.png
    ├── sample_02.png
    ├── sample_03.png
    └── sample_04.png
```

---

## Dependencies

```
ultralytics>=8.0
kagglehub
torch>=2.0
torchvision
```

---

## Author

**Hazem Kabbani** — [GitHub](https://github.com/hazemkabbani)

*Graduation Project — Computer Engineering Department*
