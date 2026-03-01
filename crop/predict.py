import pickle
import numpy as np
import os

# Get project base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load saved model files
model = pickle.load(open(os.path.join(BASE_DIR, "ml_models/crop_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "ml_models/scaler.pkl"), "rb"))
label_encoder = pickle.load(open(os.path.join(BASE_DIR, "ml_models/label_encoder.pkl"), "rb"))

def predict_crop(data):
    input_array = np.array(data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    crop = label_encoder.inverse_transform(prediction)
    return crop[0]