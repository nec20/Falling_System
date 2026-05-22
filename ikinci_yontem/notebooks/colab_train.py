"""
Google Colab LSTM Eğitim Notebook'u (Script formu)

Bu dosyayı Google Colab'a yükleyin veya hücre hücre kopyalayın:
https://colab.research.google.com/

Adımlar:
  1. Yerel makinede data_preparation.py çalıştırın → X.npy, y.npy
  2. Bu dosyaları Google Drive'a yükleyin (fall_detection/processed/ klasörüne)
  3. Bu scripti Colab'da çalıştırın
  4. Eğitilen model Drive'da fall_detection/models/ klasörüne kaydedilir
"""

# ============================================================
# CELL 1: GPU kontrol ve Drive bağlama
# ============================================================
"""
# COLAB CELL 1 - Run this first

# GPU kontrol
import tensorflow as tf
print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")

# Google Drive'ı bağla
from google.colab import drive
drive.mount('/content/drive')
"""


# ============================================================
# CELL 2: Path tanımları ve veri yükleme
# ============================================================
"""
# COLAB CELL 2

import numpy as np
import json
from pathlib import Path

# Drive path
DRIVE_ROOT = Path('/content/drive/MyDrive/fall_detection')
DATA_DIR = DRIVE_ROOT / 'processed'
MODEL_DIR = DRIVE_ROOT / 'models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Veriyi yükle
X = np.load(DATA_DIR / 'X.npy')
y = np.load(DATA_DIR / 'y.npy')
print(f'X shape: {X.shape}')
print(f'y shape: {y.shape}')
print(f'Falls:  {(y==1).sum()}')
print(f'Normal: {(y==0).sum()}')

SEQUENCE_LENGTH = X.shape[1]
FEATURE_DIM = X.shape[2]
"""


# ============================================================
# CELL 3: Train/Val/Test ayırma + normalize
# ============================================================
"""
# COLAB CELL 3

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# Bölme
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
)
print(f'Train: {len(X_train)}')
print(f'Val:   {len(X_val)}')
print(f'Test:  {len(X_test)}')

# Normalize
scaler = StandardScaler()
X_train_2d = X_train.reshape(-1, FEATURE_DIM)
scaler.fit(X_train_2d)

def transform(arr):
    return scaler.transform(arr.reshape(-1, FEATURE_DIM)).reshape(arr.shape).astype(np.float32)

X_train_s = transform(X_train)
X_val_s = transform(X_val)
X_test_s = transform(X_test)

# Scaler kaydet
with open(MODEL_DIR / 'scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print('Scaler kaydedildi')
"""


# ============================================================
# CELL 4: Model mimarisi
# ============================================================
"""
# COLAB CELL 4

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_lstm(seq_len, feat_dim):
    model = keras.Sequential([
        keras.Input(shape=(seq_len, feat_dim)),
        layers.LSTM(128, return_sequences=True, activation='tanh'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False, activation='tanh'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

model = build_lstm(SEQUENCE_LENGTH, FEATURE_DIM)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy',
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall'),
             keras.metrics.AUC(name='auc')]
)
model.summary()
"""


# ============================================================
# CELL 5: Eğitim
# ============================================================
"""
# COLAB CELL 5

# Class weights (dengesiz veri için)
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weight = {0: float(cw[0]), 1: float(cw[1])}
print('Class weights:', class_weight)

# Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / 'best_model.h5'),
        monitor='val_auc', mode='max', save_best_only=True
    ),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
]

# Eğit
history = model.fit(
    X_train_s, y_train,
    batch_size=32,
    epochs=50,
    validation_data=(X_val_s, y_val),
    callbacks=callbacks,
    class_weight=class_weight,
    verbose=1
)

print('Eğitim tamamlandı!')
"""


# ============================================================
# CELL 6: Değerlendirme
# ============================================================
"""
# COLAB CELL 6

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Test sonuçları
print('Test metrikleri:')
test_metrics = model.evaluate(X_test_s, y_test, verbose=0)
for name, val in zip(model.metrics_names, test_metrics):
    print(f'  {name}: {val:.4f}')

# Tahmin
y_pred_probs = model.predict(X_test_s, verbose=0).flatten()
y_pred = (y_pred_probs > 0.5).astype(int)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f'\\nConfusion Matrix:')
print(f'                Tahmin Normal  Tahmin Fall')
print(f'Gerçek Normal:    {cm[0,0]:5d}        {cm[0,1]:5d}')
print(f'Gerçek Fall:      {cm[1,0]:5d}        {cm[1,1]:5d}')

print('\\n' + classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))
print(f'AUC-ROC: {roc_auc_score(y_test, y_pred_probs):.4f}')
"""


# ============================================================
# CELL 7: Grafikler
# ============================================================
"""
# COLAB CELL 7

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes[0, 0].plot(history.history['loss'], label='Train')
axes[0, 0].plot(history.history['val_loss'], label='Val')
axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)

axes[0, 1].plot(history.history['accuracy'], label='Train')
axes[0, 1].plot(history.history['val_accuracy'], label='Val')
axes[0, 1].set_title('Accuracy'); axes[0, 1].legend(); axes[0, 1].grid(True)

axes[1, 0].plot(history.history['precision'], label='Train')
axes[1, 0].plot(history.history['val_precision'], label='Val')
axes[1, 0].set_title('Precision'); axes[1, 0].legend(); axes[1, 0].grid(True)

axes[1, 1].plot(history.history['recall'], label='Train')
axes[1, 1].plot(history.history['val_recall'], label='Val')
axes[1, 1].set_title('Recall'); axes[1, 1].legend(); axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig(MODEL_DIR / 'training_history.png', dpi=100)
plt.show()
"""


# ============================================================
# CELL 8: TFLite dönüşümü
# ============================================================
"""
# COLAB CELL 8

# Final modeli kaydet
model.save(MODEL_DIR / 'final_model.h5')

# TFLite (Raspberry Pi için)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open(MODEL_DIR / 'best_model.tflite', 'wb') as f:
    f.write(tflite_model)

import os
print(f"Model boyutları:")
print(f"  H5:     {os.path.getsize(MODEL_DIR / 'final_model.h5') / 1024:.1f} KB")
print(f"  TFLite: {os.path.getsize(MODEL_DIR / 'best_model.tflite') / 1024:.1f} KB")
print(f"\\nModeller Drive'da: {MODEL_DIR}")
print('Şimdi indirip Raspberry Pi\\'ye taşıyabilirsiniz!')
"""

# ============================================================
# Sonu - bu dosya bir TEMPLATE'tir, Colab cell'lerine kopyalayın
# ============================================================

print("Bu dosya bir template. Cell'leri Google Colab'a kopyalayın.")
print("Detaylar için: README.md")
