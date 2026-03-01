# =========================================
# AgroGuideAI - Crop Recommendation Model
# =========================================

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def train_crop_model(dataset_path):
    """
    Trains crop recommendation model
    """

    # ----------------------------
    # 1. Load Dataset
    # ----------------------------
    df = pd.read_csv(dataset_path)
    print("Dataset Loaded Successfully!")

    # ----------------------------
    # 2. Handle Missing Values
    # ----------------------------
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # ----------------------------
    # 3. Separate Features & Target
    # ----------------------------
    X = df.drop("label", axis=1)
    y = df["label"]

    # ----------------------------
    # 4. Encode Labels
    # ----------------------------
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # ----------------------------
    # 5. Feature Scaling
    # ----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ----------------------------
    # 6. Train-Test Split
    # ----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    # ----------------------------
    # 7. Train Random Forest Model
    # ----------------------------
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42
    )

    model.fit(X_train, y_train)

    # ----------------------------
    # 8. Model Evaluation
    # ----------------------------
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}\n")
    print("Classification Report:\n")
    print(classification_report(y_test, y_pred))

    # ----------------------------
    # 9. Save Model & Preprocessors
    # ----------------------------
    with open("ml_models/crop_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("ml_models/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    with open("ml_models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("Model & Preprocessors Saved Successfully!")


# ----------------------------
# 10. Prediction Function
# ----------------------------
def predict_crop(input_data):
    """
    input_data = [N, P, K, temperature, humidity, pH, rainfall]
    """

    # Load saved objects
    model = pickle.load(open("../ml_models/crop_model.pkl", "rb"))
    scaler = pickle.load(open("../ml_models/scaler.pkl", "rb"))
    label_encoder = pickle.load(open("../ml_models/label_encoder.pkl", "rb"))

    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)
    crop_name = label_encoder.inverse_transform(prediction)

    return crop_name[0]


# Run training
if __name__ == "__main__":
    train_crop_model("E:\\SEM-8\\agroguideML\\agroguide\\data\\Crop_recommendation.csv")