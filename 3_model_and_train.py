"""
1D CNN Model Tanımı ve Eğitim
  - 3 katmanlı Conv1D + BatchNorm + MaxPool
  - Flatten → Dense → Dropout → Sigmoid
  - Binary crossentropy, Adam optimizer
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping

DATA_DIR = "data"
MODEL_PATH = "cnn_seismic_model.h5"

def build_model() -> Sequential:
    """1D CNN model mimarisini oluşturur ve derler."""
    model = Sequential()

    # 1. convolution bloğu
    model.add(Conv1D(16, kernel_size=5, activation="relu", input_shape=(1500, 1)))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))

    # 2. convolution bloğu
    model.add(Conv1D(32, kernel_size=5, activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))

    # 3. convolution bloğu
    model.add(Conv1D(64, kernel_size=3, activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))

    # Sınıflandırma katmanları
    model.add(Flatten())
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    # Verileri yükle
    try:
        X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))  # (800, 1500)
        X_test  = np.load(os.path.join(DATA_DIR, "X_test.npy"))   # (200, 1500)
        y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))   # (800,)
        y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))    # (200,)
    except FileNotFoundError:
        print("Hata: Eğitim verileri bulunamadı. Lütfen önce veri işleme adımlarını tamamlayın.")
        return

    # Conv1D 3 boyut bekler: (örnek, zaman, kanal)
    X_train = X_train[..., np.newaxis]  # (800, 1500, 1)
    X_test  = X_test[..., np.newaxis]   # (200, 1500, 1)

    model = build_model()
    model.summary()

    # Erken durdurma
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Eğitim işlemi
    print("Model eğitimi başlıyor...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=30,
        batch_size=32,
        callbacks=[early_stop]
    )

    # Eğitim grafikleri
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["loss"],     label="Eğitim Kaybı")
    ax1.plot(history.history["val_loss"], label="Doğrulama Kaybı")
    ax1.set_title("Kayıp (Loss)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(history.history["accuracy"],     label="Eğitim Doğruluğu")
    ax2.plot(history.history["val_accuracy"], label="Doğrulama Doğruluğu")
    ax2.set_title("Doğruluk (Accuracy)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.show()

    # Modeli kaydet
    model.save(MODEL_PATH)
    print(f"Model başarıyla '{MODEL_PATH}' olarak kaydedildi.")

if __name__ == "__main__":
    main()