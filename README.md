# Seismic Signal Classification with 1D CNN

An earthquake early warning system that classifies seismic signals using a 1D Convolutional Neural Network. The model distinguishes **P-wave-like earthquake signals** from **background noise**, enabling rapid detection for early warning purposes.

## Overview

This project generates synthetic seismic time-series data and trains a 1D CNN to perform binary classification:

| Class | Description |
|-------|-------------|
| **1** | Earthquake signal (P-wave characteristics) |
| **0** | Noise (background / random signal) |

Each signal consists of **1500 samples** (simulating 15 seconds at 100 Hz sampling rate).

## Project Structure

```
├── 1_load_and_visualize.py   # Synthetic data generation & visualization
├── 2_preprocessing.py        # Z-score normalization & train/test split
├── 3_model_and_train.py      # 1D CNN model definition & training
├── 4_test.py                 # Model evaluation & confusion matrix
├── requirements.txt          # Python dependencies
└── README.md
```

## Model Architecture

```
Conv1D(16, k=5) → BatchNorm → MaxPool
Conv1D(32, k=5) → BatchNorm → MaxPool
Conv1D(64, k=3) → BatchNorm → MaxPool
Flatten → Dense(64) → Dropout(0.5) → Sigmoid
```

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Early Stopping:** Monitors validation loss (patience=5)

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data

```bash
python 1_load_and_visualize.py
```

### 3. Preprocess Data

```bash
python 2_preprocessing.py
```

### 4. Train the Model

```bash
python 3_model_and_train.py
```

### 5. Evaluate the Model

```bash
python 4_test.py
```

## Results

The model outputs the following metrics on the test set:
- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**
- **Confusion Matrix** (visualized as a heatmap)

## Technologies

- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib & Seaborn
- scikit-learn
