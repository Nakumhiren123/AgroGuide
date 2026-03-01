import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = pickle.load(open(os.path.join(BASE_DIR, "ml_models/fertilizer_model.pkl"), "rb"))
feature_encoders = pickle.load(open(os.path.join(BASE_DIR, "ml_models/fertilizer_feature_encoders.pkl"), "rb"))
target_encoder = pickle.load(open(os.path.join(BASE_DIR, "ml_models/fertilizer_target_encoder.pkl"), "rb"))
feature_columns = pickle.load(open(os.path.join(BASE_DIR, "ml_models/fertilizer_feature_columns.pkl"), "rb"))

def predict_fertilizer(input_data):

    processed_data = []

    for column in feature_columns:

        value = input_data[column]

        if column in feature_encoders:
            value = feature_encoders[column].transform([value])[0]
        else:
            value = float(value)

        processed_data.append(value)

    input_array = np.array(processed_data).reshape(1, -1)

    prediction = model.predict(input_array)
    fertilizer = target_encoder.inverse_transform(prediction)

    return fertilizer[0]