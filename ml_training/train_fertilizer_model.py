import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_fertilizer_model():

    # Load dataset
    df = pd.read_csv("E:\\SEM-8\\agroguideML\\agroguide\\data\\fertilizer_recommendation.csv")
    print(df.dtypes)

    # Handle missing values
    df.fillna(df.mode().iloc[0], inplace=True)

    # Target column
    target_column = "Recommended_Fertilizer"

    # Separate features & target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Encode categorical features
    # categorical_columns = X.select_dtypes(include=['object', 'category']).columns
    categorical_columns = [
    "Soil_Type",
    "Crop_Type",
    "Crop_Growth_Stage",
    "Season",
    "Irrigation_Type",
    "Previous_Crop",
    "Region",
    "Fertilizer_Used_Last_Season"
    ]

    label_encoders = {}

    for column in categorical_columns:
        le = LabelEncoder()
        X[column] = X[column].astype(str)
        X[column] = le.fit_transform(X[column])
        label_encoders[column] = le
    print("Encoded Columns:", label_encoders.keys())

    # Encode target
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print("Fertilizer Model Accuracy:", accuracy)

    # Ensure ml_models folder exists
    os.makedirs("ml_models", exist_ok=True)
    feature_columns = X.columns.tolist()

    # Save model
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, "ml_models")

    os.makedirs(MODEL_DIR, exist_ok=True)

    pickle.dump(model, open(os.path.join(MODEL_DIR, "fertilizer_model.pkl"), "wb"))
    pickle.dump(label_encoders, open(os.path.join(MODEL_DIR, "fertilizer_feature_encoders.pkl"), "wb"))
    pickle.dump(target_encoder, open(os.path.join(MODEL_DIR, "fertilizer_target_encoder.pkl"), "wb"))
    pickle.dump(feature_columns, open(os.path.join(MODEL_DIR, "fertilizer_feature_columns.pkl"), "wb"))

    print("All fertilizer model files saved successfully!")


if __name__ == "__main__":
    train_fertilizer_model()