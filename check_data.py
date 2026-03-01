import pandas as pd

# Load dataset
df = pd.read_csv("data/crop_recommendation.csv")

# Basic checks
print("Dataset loaded successfully!\n")

print("Shape (rows, columns):", df.shape)
print("\nColumns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())