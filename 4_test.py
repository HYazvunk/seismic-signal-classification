"""
Model Test ve Değerlendirme
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix görselleştirmesi
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_DIR = "data"
MODEL_PATH = "cnn_seismic_model.h5"

def main():
    if not os.path.exists(MODEL_PATH):
        print("Hata: Eğitilmiş model bulunamadı. Lütfen önce modeli eğitin.")
        return

    # Test verisini yükle
    try:
        X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
        y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    except FileNotFoundError:
        print("Hata: Test verileri bulunamadı.")
        return

    X_test = X_test[..., np.newaxis]  # (200, 1500, 1)

    # Modeli yükle
    model = load_model(MODEL_PATH)
    print("Model başarıyla yüklendi.")

    # Tahmin
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    # Metrikler
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\nModel Performans Metrikleri:")
    print(f"-"*30)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"-"*30)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Gürültü", "Deprem"],
        yticklabels=["Gürültü", "Deprem"]
    )
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek Etiket")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()