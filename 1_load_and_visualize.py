"""
1D CNN ile Deprem Erken Uyarı Sistemi - Veri Üretimi ve Görselleştirme

Sentetik deprem ve gürültü sinyalleri üretir, .npy formatında kaydeder.
  - Sinyal uzunluğu: 15 saniye, 100 Hz = 1500 örnek
  - Sınıf 1: deprem sinyali (P-dalgası benzeri)
  - Sınıf 0: gürültü (arka plan / rastgele sinyal)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Temel parametreler
SAMPLES = 1500      # her sinyal 1500 örnekten oluşur (15s x 100Hz)
NUM_SIGNALS = 1000  # toplam sinyal sayısı (500 deprem + 500 gürültü)


def generate_earthquake_signal() -> np.ndarray:
    """
    Deprem sinyali oluştur.
    Gaussian zarf ile modüle edilmiş sinüs sinyali + hafif gürültü.
    """
    t = np.linspace(0, 1, SAMPLES)
    freq = np.random.uniform(5, 15)                 # 5-15 Hz arası rastgele frekans
    envelope = np.exp(-((t - 0.5)**2) / 0.01)       # gaussian zarf
    signal = envelope * np.sin(2 * np.pi * freq * t)
    noise = np.random.normal(0, 0.1, SAMPLES)       # küçük gürültü
    return signal + noise


def generate_noise_signal() -> np.ndarray:
    """
    Deprem dışı sinyal (gürültü) oluşturur.
    Düşük frekanslı sinüs + yüksek miktarda beyaz gürültü.
    """
    t = np.linspace(0, 1, SAMPLES)
    base = np.sin(2 * np.pi * np.random.uniform(0.1, 1) * t)
    noise = np.random.normal(0, 0.3, SAMPLES)
    return base + noise


def main():
    os.makedirs("data", exist_ok=True)

    X = []
    y = []

    # 500 deprem + 500 gürültü sinyali üret
    for _ in range(NUM_SIGNALS // 2):
        X.append(generate_earthquake_signal())
        y.append(1)

    for _ in range(NUM_SIGNALS // 2):
        X.append(generate_noise_signal())
        y.append(0)

    X_array = np.array(X)
    y_array = np.array(y)

    # Verileri karıştır
    indices = np.arange(len(X_array))
    np.random.shuffle(indices)
    X_array = X_array[indices]
    y_array = y_array[indices]

    # Klasöre kaydet
    np.save("data/X_signals.npy", X_array)
    np.save("data/y_labels.npy", y_array)
    print(f"Veri üretildi: X={X_array.shape}, y={y_array.shape}")

    # İlk 3 sinyali görselleştir
    plt.figure(figsize=(12, 4))
    for i in range(3):
        plt.plot(X_array[i], label=f"Label: {y_array[i]}")
    plt.title("Örnek Sentetik Sinyaller")
    plt.xlabel("Örnek No")
    plt.ylabel("Genlik")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
