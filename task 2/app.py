import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Title
st.title("🏠 House Price Prediction App")

# Load data
data = pd.read_csv("house_data.csv")

# Display dataset
st.subheader("Dataset")
st.write(data)

# Features and target
X = data[["Square_Feet", "Bedrooms", "Bathrooms"]]
y = data["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy score
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)

st.subheader("Model Accuracy")
st.write(f"R² Score: {score:.2f}")

# -------- Graph Visualization --------
st.subheader("Price vs Square Feet Graph")

plt.scatter(data["Square_Feet"], data["Price"])
plt.xlabel("Square Feet")
plt.ylabel("Price")
plt.title("House Price vs Area")

st.pyplot(plt)

# -------- User Input Prediction --------
st.subheader("Predict House Price")

sqft = st.number_input("Square Feet", min_value=500, max_value=5000, value=2000)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)

if st.button("Predict Price"):
    new_house = [[sqft, bedrooms, bathrooms]]
    predicted_price = model.predict(new_house)
    
    st.success(f"Estimated Price: ₹ {predicted_price[0]:,.0f}") 