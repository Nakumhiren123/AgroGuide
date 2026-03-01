import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

def train_yield_model():

    # Load dataset
    df = pd.read_csv("data/yield.csv")

    # Target
    y = df["Yield"]
    X = df.drop("Yield", axis=1)

    # Define categorical columns
    categorical_columns = [
        "Crop",
        "Soil_Type",
        "Season",
        "Irrigation_Type"
    ]

    label_encoders = {}

    for col in categorical_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Save feature order
    feature_columns = X.columns.tolist()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("R2 Score:", round(r2, 4))
    print("RMSE:", round(rmse, 4))

    # Save model files
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, "ml_models")
    os.makedirs(MODEL_DIR, exist_ok=True)

    pickle.dump(model, open(os.path.join(MODEL_DIR, "yield_model.pkl"), "wb"))
    pickle.dump(label_encoders, open(os.path.join(MODEL_DIR, "yield_encoders.pkl"), "wb"))
    pickle.dump(feature_columns, open(os.path.join(MODEL_DIR, "yield_feature_columns.pkl"), "wb"))

    print("Yield model saved successfully!")

if __name__ == "__main__":
    train_yield_model()