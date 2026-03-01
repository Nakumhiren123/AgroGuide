import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing import image
import os
IMG_SIZE = 224


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "ml_models", "disease_model.keras")
class_path = os.path.join(BASE_DIR, "ml_models", "disease_classes.pkl")

print("Loading model from:", model_path)

model = tf.keras.models.load_model(model_path)
class_names = pickle.load(open(class_path, "rb"))

def predict_disease(img_path):

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "Healthy"
        confidence = prediction * 100
    else:
        label = "Diseased"
        confidence = (1 - prediction) * 100

    return label, round(confidence, 2)

if __name__ == "__main__":

    test_image = r"E:\\SEM-8\\agroguideML\\agroguide\\data\\dataset\\Healthy\\0a334ae6-bea3-4453-b200-85e082794d56___GH_HL Leaf 310.1.JPG"  # <-- put real image path here

    result = predict_disease(test_image)
    print("Final Prediction:", result)