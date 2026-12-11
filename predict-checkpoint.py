
import os
import pickle
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load saved files
with open(os.path.join(MODEL_DIR, "car_price_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, "car_price_scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

with open(os.path.join(MODEL_DIR, "car_feature_names.pkl"), "rb") as f:
    feature_names = pickle.load(f)

with open(os.path.join(MODEL_DIR, "model_frequency_map.pkl"), "rb") as f:
    model_frequency_map = pickle.load(f)

with open(os.path.join(MODEL_DIR, "market_encoder.pkl"), "rb") as f:
    market_encoder = pickle.load(f)

with open(os.path.join(MODEL_DIR, "vehicle_size_map.pkl"), "rb") as f:
    vehicle_size_map = pickle.load(f)


def predict_price(input_data):

    # Model frequency encoding
    model_frequency = model_frequency_map.get(input_data["model"], 0)

    # Vehicle size mapping
    vehicle_size = vehicle_size_map.get(input_data["vehicle_size"], 0)

    # Prepare input data
    data = {
        "model": model_frequency,
        "year": input_data["year"],
        "engine_hp": input_data["engine_hp"],
        "engine_cylinders": input_data["engine_cylinders"],
        "number_of_doors": input_data["number_of_doors"],
        "vehicle_size": vehicle_size,
        "highway_mpg": input_data["highway_mpg"],
        "city_mpg": input_data["city_mpg"],
        "popularity": input_data["popularity"],
        "make": input_data["make"],
        "engine_fuel_type": input_data["engine_fuel_type"],
        "transmission_type": input_data["transmission_type"],
        "driven_wheels": input_data["driven_wheels"],
        "vehicle_style": input_data["vehicle_style"]
    }

    input_df = pd.DataFrame([data])

    # Feature engineering
    cylinders = input_df["engine_cylinders"].replace(0, np.nan)

    input_df["hp_per_cylinder"] = (
        input_df["engine_hp"] / cylinders
    ).fillna(0)

    input_df["highway_city_mpg_ratio"] = (
        input_df["highway_mpg"] / input_df["city_mpg"]
    )

    input_df["mpg_difference"] = (
        input_df["highway_mpg"] - input_df["city_mpg"]
    )

    # One-hot encoding
    categorical_cols = [
        "make",
        "engine_fuel_type",
        "transmission_type",
        "driven_wheels",
        "vehicle_style"
    ]

    input_df = pd.get_dummies(
        input_df,
        columns=categorical_cols
    )

    # Market category encoding
    market_value = input_data["market_category"]

    if isinstance(market_value, str):
        market_values = [
            item.strip()
            for item in market_value.split(",")
            if item.strip()
        ]
    else:
        market_values = market_value

    market_encoded = market_encoder.transform([market_values])

    market_df = pd.DataFrame(
        market_encoded,
        columns=["market_" + col for col in market_encoder.classes_]
    )

    input_df = pd.concat(
        [input_df.reset_index(drop=True), market_df],
        axis=1
    )

    # Match training feature names and order
    input_df = input_df.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Scaling
    input_scaled = scaler.transform(input_df)

    # Prediction and inverse log transformation
    prediction_log = model.predict(input_scaled)[0]
    predicted_price = np.expm1(prediction_log)

    return round(float(predicted_price), 2)
