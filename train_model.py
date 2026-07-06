"""
train_model.py
Transfer Learning dengan Xception untuk Klasifikasi Jenis Bunga
Studi kasus: daisy, dandelion, rose, sunflower, tulip
"""

import os
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# ------------------------------------------------------------------
# 1. Konfigurasi
# ------------------------------------------------------------------
DATA_DIR = "data"
IMG_SIZE = (299, 299)
BATCH_SIZE = 8          # kecil karena VRAM GPU kamu 4GB
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 5
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

print("TensorFlow version:", tf.__version__)
print("GPU terdeteksi:", tf.config.list_physical_devices('GPU'))

# ------------------------------------------------------------------
# 2. Data Generator (dengan augmentasi + split train/val)
# ------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.15,
    horizontal_flip=True,
    validation_split=0.2,
)

train_data = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

val_data = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)

class_names = list(train_data.class_indices.keys())
num_classes = len(class_names)
print("Kelas terdeteksi:", class_names)

with open(os.path.join(MODEL_DIR, "labels.txt"), "w") as f:
    for name in class_names:
        f.write(name + "\n")

# ------------------------------------------------------------------
# 3. Bangun model: Xception (pretrained) + classifier baru
# ------------------------------------------------------------------
base_model = Xception(weights="imagenet", include_top=False, input_shape=(299, 299, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
predictions = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

checkpoint = ModelCheckpoint(
    os.path.join(MODEL_DIR, "flower_xception_best.h5"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)
early_stop = EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)

# ------------------------------------------------------------------
# 4. Tahap 1: Feature Extraction (base model dibekukan)
# ------------------------------------------------------------------
print("\n=== TAHAP 1: Training classifier baru (feature extraction) ===")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_HEAD,
    callbacks=[checkpoint, early_stop],
)

# ------------------------------------------------------------------
# 5. Tahap 2: Fine-Tuning (buka sebagian layer terakhir Xception)
# ------------------------------------------------------------------
print("\n=== TAHAP 2: Fine-tuning layer akhir Xception ===")
base_model.trainable = True

fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_FINE_TUNE,
    callbacks=[checkpoint, early_stop],
)

# ------------------------------------------------------------------
# 6. Simpan model final
# ------------------------------------------------------------------
final_path = os.path.join(MODEL_DIR, "flower_xception_final.h5")
model.save(final_path)
print(f"\nModel final disimpan di: {final_path}")

# ------------------------------------------------------------------
# 7. Evaluasi akhir
# ------------------------------------------------------------------
val_loss, val_acc = model.evaluate(val_data)
print(f"\nAkurasi Validasi Akhir: {val_acc:.4f}")
print(f"Loss Validasi Akhir: {val_loss:.4f}")