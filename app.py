import streamlit as st
import pickle
import pandas as pd
import joblib

st.title("ASG 04 MD - Davina - Spaceship Titanic Model Deployment")

model = joblib.load("models/logistic_regression.pkl")

st.header("Passenger Features")

Age = st.number_input("Age",0,100,30)
RoomService = st.number_input("RoomService",0,5000,0)
FoodCourt = st.number_input("FoodCourt",0,5000,0)
ShoppingMall = st.number_input("ShoppingMall",0,5000,0)
Spa = st.number_input("Spa",0,5000,0)
VRDeck = st.number_input("VRDeck",0,5000,0)

# HomePlanet
HomePlanet_option = st.selectbox("HomePlanet",["Europa","Earth","Mars"])
homeplanet_map = {
    "Europa":0,
    "Earth":1,
    "Mars":2
}
HomePlanet = homeplanet_map[HomePlanet_option]

# CryoSleep
CryoSleep_option = st.selectbox("CryoSleep",["False","True"])
CryoSleep = 1 if CryoSleep_option == "True" else 0

# Destination
Destination_option = st.selectbox(
    "Destination",
    ["TRAPPIST-1e","55 Cancri e","PSO J318.5-22"]
)

destination_map = {
    "TRAPPIST-1e":0,
    "55 Cancri e":1,
    "PSO J318.5-22":2
}

Destination = destination_map[Destination_option]

# VIP
VIP_option = st.selectbox("VIP",["False","True"])
VIP = 1 if VIP_option == "True" else 0

# Deck
Deck_option = st.selectbox("Deck",["A","B","C","D","E","F","G","T"])

deck_map = {
    "A":0,
    "B":1,
    "C":2,
    "D":3,
    "E":4,
    "F":5,
    "G":6,
    "T":7
}

Deck = deck_map[Deck_option]

# Side
Side_option = st.selectbox("Side",["P","S"])

side_map = {
    "P":0,
    "S":1
}

Side = side_map[Side_option]

# Cabin number
Cabin_num = st.number_input("Cabin Number",0,2000,120)

# Feature engineering
TotalSpending = RoomService + FoodCourt + ShoppingMall + Spa + VRDeck
Group_size = 1

input_data = pd.DataFrame({
"Age":[Age],
"RoomService":[RoomService],
"FoodCourt":[FoodCourt],
"ShoppingMall":[ShoppingMall],
"Spa":[Spa],
"VRDeck":[VRDeck],
"Cabin_num":[Cabin_num],
"Group_size":[Group_size],
"TotalSpending":[TotalSpending],
"HomePlanet":[HomePlanet],
"CryoSleep":[CryoSleep],
"Destination":[Destination],
"VIP":[VIP],
"Deck":[Deck],
"Side":[Side]
})

if st.button("Predict"):

    feature_order = [
        "HomePlanet",
        "CryoSleep",
        "Destination",
        "VIP",
        "Deck",
        "Side",
        "Age",
        "RoomService",
        "FoodCourt",
        "ShoppingMall",
        "Spa",
        "VRDeck",
        "Cabin_num",
        "Group_size",
        "TotalSpending"
    ]

    input_data = input_data[feature_order]

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Passenger Transported")
    else:
        st.error("Passenger Not Transported")