import pandas as pd
import numpy as np

np.random.seed(42)

num_samples = 2000

crops = ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane"]
soil_types = ["Loamy", "Clay", "Sandy"]
seasons = ["Kharif", "Rabi", "Summer"]
irrigation_types = ["Canal", "Drip", "TubeWell"]

data = []

for _ in range(num_samples):

    crop = np.random.choice(crops)
    soil = np.random.choice(soil_types)
    season = np.random.choice(seasons)
    irrigation = np.random.choice(irrigation_types)

    rainfall = np.random.uniform(50, 300)
    temperature = np.random.uniform(15, 40)
    area = np.random.uniform(10, 200)
    fertilizer = np.random.uniform(50, 200)
    humidity = np.random.uniform(40, 90)

    # Base yield formula (logical relationship)
    yield_value = (
        0.02 * rainfall +
        -0.05 * abs(temperature - 25) +   # best yield near 25°C
        0.01 * fertilizer +
        0.03 * humidity +
        0.5 if soil == "Loamy" else 0.2
    )

    yield_value += np.random.normal(0, 0.1)  # add noise

    data.append([
        crop, soil, season, irrigation,
        area, rainfall, temperature,
        fertilizer, humidity,
        round(yield_value, 2)
    ])

df = pd.DataFrame(data, columns=[
    "Crop",
    "Soil_Type",
    "Season",
    "Irrigation_Type",
    "Area",
    "Rainfall",
    "Temperature",
    "Fertilizer_Used",
    "Humidity",
    "Yield"
])

df.to_csv("data/yield.csv", index=False)

print("Synthetic Yield Dataset Generated Successfully!")