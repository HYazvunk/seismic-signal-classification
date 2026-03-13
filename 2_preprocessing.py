"""
Ön İşleme Adımı
  - Z-score normalizasyon
  - Eğitim / test ayrımı (%80 / %20)
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split

DATA_DIR = "data"


def z_score_normalize(signal_batch: np.ndarray) -> np.ndarray:
    """
    Her sinyali ayrı ayrı z-score ile normalize et.
    (ortalama=0, std=1)
    """
    normalized = []
    for signal in signal_batch:
        mean = np.mean(signal)
        std = np.std(signal)
        if std == 0:
            std = 1  # sıfıra bölme koruması
        normalized.append((signal - mean) / std)
    return np.array(normalized)


def main():
    # Ham sinyalleri ve etiketleri yükle
    X_path = os.path.join(DATA_DIR, "X_signals.npy")
    y_path = os.path.join(DATA_DIR, "y_labels.npy")

    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("Hata: Veri dosyaları bulunamadı. Lütfen önce '1_load_and_visualize.py' scriptini çalıştırın.")
        return

    X = np.load(X_path)  # (1000, 1500)
    y = np.load(y_path)  # (1000,)

    X_normalized = z_score_normalize(X)

    # Eğitim ve test setlerine ayırma
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Eğitim veri boyutu: {X_train.shape}")
    print(f"Test veri boyutu:   {X_test.shape}")

    # İşlenmiş veriyi kaydet
    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test)
    print("Veri hazırlığı tamamlandı ve kaydedildi.")

if __name__ == "__main__":
    main()