import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("carprice.csv")


df = df.dropna()


df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
df['peak-rpm'] = pd.to_numeric(df['peak-rpm'], errors='coerce')
df['price'] = pd.to_numeric(df['price'], errors='coerce')

df = df.dropna()


le_fuel = LabelEncoder()
le_location = LabelEncoder()
le_engine = LabelEncoder()

df['fuel-type'] = le_fuel.fit_transform(df['fuel-type'])
df['engine-location'] = le_location.fit_transform(df['engine-location'])
df['engine-type'] = le_engine.fit_transform(df['engine-type'])


X = df[
    [
        'fuel-type',
        'engine-location',
        'engine-type',
        'horsepower',
        'peak-rpm',
        'city-mpg',
        'highway-mpg'
    ]
]

y = df['price']


model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)


st.title("Car Price Prediction Dashboard")


fuel = st.selectbox(
    "Fuel Type",
    le_fuel.classes_
)

engine_location = st.selectbox(
    "Engine Location",
    le_location.classes_
)

engine_type = st.selectbox(
    "Engine Type",
    le_engine.classes_
)

horsepower = st.number_input(
    "Horsepower",
    min_value=40,
    max_value=400,
    value=100
)

peak_rpm = st.number_input(
    "Peak RPM",
    min_value=3000,
    max_value=7000,
    value=5000
)

city_mpg = st.number_input(
    "City MPG",
    min_value=10,
    max_value=60,
    value=25
)

highway_mpg = st.number_input(
    "Highway MPG",
    min_value=10,
    max_value=70,
    value=30
)


if st.button("Predict Price"):

    input_data = [[
        le_fuel.transform([fuel])[0],
        le_location.transform([engine_location])[0],
        le_engine.transform([engine_type])[0],
        horsepower,
        peak_rpm,
        city_mpg,
        highway_mpg
    ]]

    prediction = model.predict(input_data)

    st.success(f"Predicted Car Price: ₹ {prediction[0]:,.2f}")


st.subheader("Feature Importance")

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

st.bar_chart(
    importance_df.set_index("Feature")
)