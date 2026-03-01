import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = pickle.load(open(os.path.join(BASE_DIR, "ml_models/yield_model.pkl"), "rb"))
label_encoders = pickle.load(open(os.path.join(BASE_DIR, "ml_models/yield_encoders.pkl"), "rb"))
feature_columns = pickle.load(open(os.path.join(BASE_DIR, "ml_models/yield_feature_columns.pkl"), "rb"))

def predict_yield(input_data):

    processed_data = []

    for column in feature_columns:
        value = input_data[column]

        if column in label_encoders:
            value = label_encoders[column].transform([value])[0]
        else:
            value = float(value)

        processed_data.append(value)

    input_array = np.array(processed_data).reshape(1, -1)

    prediction = model.predict(input_array)

    return round(prediction[0], 2)