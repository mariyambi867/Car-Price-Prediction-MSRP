
import streamlit as st
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from predict import predict_price

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")
st.write("Enter the car details to estimate its price.")

col1, col2 = st.columns(2)

with col1:
    make = st.selectbox("Car Brand", [
        'Acura', 'Alfa Romeo', 'Aston Martin', 'Audi', 'BMW',
        'Bentley', 'Bugatti', 'Buick', 'Cadillac', 'Chevrolet',
        'Chrysler', 'Dodge', 'FIAT', 'Ferrari', 'Ford', 'GMC',
        'Genesis', 'HUMMER', 'Honda', 'Hyundai', 'Infiniti',
        'Kia', 'Lamborghini', 'Land Rover', 'Lexus', 'Lincoln',
        'Lotus', 'Maserati', 'Maybach', 'Mazda', 'McLaren',
        'Mercedes-Benz', 'Mitsubishi', 'Nissan', 'Oldsmobile',
        'Plymouth', 'Pontiac', 'Porsche', 'Rolls-Royce', 'Saab',
        'Scion', 'Spyker', 'Subaru', 'Suzuki', 'Tesla', 'Toyota',
        'Volkswagen', 'Volvo'
    ])

    with open(os.path.join(BASE_DIR, "models", "model_frequency_map.pkl"), "rb") as f:
        model_map = __import__("pickle").load(f)

    model_name = st.selectbox("Car Model", sorted(model_map.keys()))

    year = st.number_input("Manufacturing Year", 1990, 2026, 2017)
    engine_hp = st.number_input("Engine HP", 55, 1001, 252)
    engine_cylinders = st.selectbox(
        "Engine Cylinders", [0, 3, 4, 5, 6, 8, 10, 12, 16]
    )
    number_of_doors = st.selectbox("Number of Doors", [2, 3, 4])

    vehicle_size = st.selectbox(
        "Vehicle Size", ["Compact", "Midsize", "Large"]
    )

with col2:
    engine_fuel_type = st.selectbox("Fuel Type", [
        'diesel', 'electric',
        'flex-fuel (premium unleaded recommended/E85)',
        'flex-fuel (premium unleaded required/E85)',
        'flex-fuel (unleaded/E85)',
        'flex-fuel (unleaded/natural gas)',
        'natural gas',
        'premium unleaded (recommended)',
        'premium unleaded (required)',
        'regular unleaded'
    ])

    transmission_type = st.selectbox(
        "Transmission",
        ['AUTOMATED_MANUAL', 'AUTOMATIC', 'DIRECT_DRIVE',
         'MANUAL', 'UNKNOWN']
    )

    driven_wheels = st.selectbox("Driven Wheels", [
        'all wheel drive', 'four wheel drive',
        'front wheel drive', 'rear wheel drive'
    ])

    vehicle_style = st.selectbox("Vehicle Style", [
        '2dr Hatchback', '2dr SUV', '4dr Hatchback', '4dr SUV',
        'Cargo Minivan', 'Cargo Van', 'Convertible',
        'Convertible SUV', 'Coupe', 'Crew Cab Pickup',
        'Extended Cab Pickup', 'Passenger Minivan',
        'Passenger Van', 'Regular Cab Pickup', 'Sedan', 'Wagon'
    ])

    highway_mpg = st.number_input("Highway MPG", min_value=1, value=29)
    city_mpg = st.number_input("City MPG", min_value=1, value=20)
    popularity = st.number_input("Popularity", min_value=0, value=3105)

    market_category = st.multiselect(
        "Market Category",
        ['Crossover', 'Diesel', 'Exotic', 'Factory Tuner',
         'Flex Fuel', 'Hatchback', 'High-Performance',
         'Hybrid', 'Luxury', 'Performance']
    )

if st.button("Predict Car Price"):
    if city_mpg <= 0:
        st.error("City MPG must be greater than zero.")
    else:
        input_data = {
            "make": make,
            "model": model_name,
            "year": year,
            "engine_hp": engine_hp,
            "engine_cylinders": engine_cylinders,
            "number_of_doors": number_of_doors,
            "vehicle_size": vehicle_size,
            "highway_mpg": highway_mpg,
            "city_mpg": city_mpg,
            "popularity": popularity,
            "engine_fuel_type": engine_fuel_type,
            "transmission_type": transmission_type,
            "driven_wheels": driven_wheels,
            "vehicle_style": vehicle_style,
            "market_category": market_category
        }

        try:
            price = predict_price(input_data)
            st.success(f"Estimated Car Price: ${price:,.2f}")
        except Exception as e:
            st.error(f"Prediction error: {e}")
