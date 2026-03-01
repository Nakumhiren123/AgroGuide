import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import os
import pickle

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

dataset_dir = "E:\\SEM-8\\agroguideML\\agroguide\\data\\dataset"


train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print("Classes:", class_names)
print("Class order:", class_names)


data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')   # Binary
])
total = 108 + 435

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

labels = []

for _, y in train_dataset:
    labels.extend(y.numpy())

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)

class_weight = {
    0: class_weights[0],
    1: class_weights[1]
}

print("Balanced Class Weights:", class_weight)
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

os.makedirs("ml_models", exist_ok=True)
model.save("ml_models/disease_model.keras")

pickle.dump(class_names, open("ml_models/disease_classes.pkl", "wb"))

print("✅ Binary disease model saved successfully!")