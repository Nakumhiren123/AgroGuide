import os

healthy = len(os.listdir("data/dataset/Healthy"))
diseased = len(os.listdir("data/dataset/Diseased"))

print("Healthy images:", healthy)
print("Diseased images:", diseased)


# import tensorflow as tf

# train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
#     "data/train"
# )

# val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
#     "data/test"
# )

# print("Train classes:", train_dataset.class_names)
# print("Val classes:", val_dataset.class_names)