import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -------------------------------
# Load dataset
# -------------------------------
houseData = pd.read_csv("melb_data.csv")

# -------------------------------
# Data cleaning
# -------------------------------
# Remove missing values for selected features
features = ["Rooms", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt", "Distance", "Propertycount"]
houseData = houseData.dropna(subset=features + ["Price"])

# Remove extreme outliers in price (>10 million AUD)
houseData = houseData[houseData.Price < 10_000_000]

# -------------------------------
# Features and target
# -------------------------------
X = houseData[features]
y = np.log1p(houseData.Price)  # log-transform to reduce skew

# Split into training and validation sets
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# -------------------------------
# Train Models
# -------------------------------
# Tuned Random Forest
rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=25,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=1
)
rf_model.fit(train_X, train_y)

# Decision Tree (for comparison)
dt_model = DecisionTreeRegressor(random_state=1)
dt_model.fit(train_X, train_y)

# -------------------------------
# Evaluate
# -------------------------------
# Predict and revert log-transform
rf_pred = np.expm1(rf_model.predict(val_X))
dt_pred = np.expm1(dt_model.predict(val_X))
val_y_actual = np.expm1(val_y)

rf_mae = mean_absolute_error(val_y_actual, rf_pred)
rf_r2 = r2_score(val_y_actual, rf_pred) * 100

dt_mae = mean_absolute_error(val_y_actual, dt_pred)
dt_r2 = r2_score(val_y_actual, dt_pred) * 100

# Convert to Lakh and Crore
def format_price(aud):
    if aud >= 10_000_000:  # 1 crore
        return f"{aud/10_000_000:.2f} Cr AUD"
    else:
        return f"{aud/100_000:.2f} Lakh AUD"

# -------------------------------
# Dynamic User Input
# -------------------------------
def predict_price_user():
    print("\nEnter property details (simplified, values in dataset units):")

    try:
        user_input = {}
        user_input["Rooms"] = [int(input("Number of Rooms (1,2,3...): "))]
        user_input["Bathroom"] = [int(input("Number of Bathrooms (1,2,3...): "))]
        user_input["Car"] = [int(input("Number of Car spots (0,1,2...): "))]
        user_input["Landsize"] = [float(input("Landsize in sq.ft (e.g., 200, 500, 1000): "))]
        user_input["BuildingArea"] = [float(input("BuildingArea in sq.ft (e.g., 100, 150, 250): "))]
        user_input["YearBuilt"] = [int(input("Year Built (e.g., 1990, 2005, 2018): "))]
        user_input["Distance"] = [float(input("Distance to Central Business District in km (e.g., 5, 10, 15): "))]
        user_input["Propertycount"] = [int(input("Number of nearby properties (as per dataset, e.g., 150): "))]

        # Create DataFrame
        input_df = pd.DataFrame(user_input)

        # Predictions
        rf_price = np.expm1(rf_model.predict(input_df))[0]
        dt_price = np.expm1(dt_model.predict(input_df))[0]

        print("\nPredicted Price:")
        print(f"Random Forest: {format_price(rf_price)} | Accuracy: {round(rf_r2,2)}%")
        print(f"Decision Tree: {format_price(dt_price)} | Accuracy: {round(dt_r2,2)}%")

    except ValueError:
        print("Invalid input. Please enter numeric values as per hints.")

# Run dynamic prediction
predict_price_user()

# ================= EXAMPLE OUTPUT ==================

# Enter property details (simplified, values in dataset units):
# Number of Rooms (1,2,3...): 3
# Number of Bathrooms (1,2,3...): 2
# Number of Car spots (0,1,2...): 1
# Landsize in sq.ft (e.g., 200, 500, 1000): 450
# BuildingArea in sq.ft (e.g., 100, 150, 250): 200
# Year Built (e.g., 1990, 2005, 2018): 2017
# Distance to Central Business District in km (e.g., 5, 10, 15): 7
# Number of nearby properties (as per dataset, e.g., 150): 120

# Predicted Price:
# Random Forest: 14.21 Lakh AUD | Accuracy: 71.66%
# Decision Tree: 14.10 Lakh AUD | Accuracy: 49.13%









# ================= PREDICT HOUSE PRICE AHMEDABAD ==================
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.metrics import mean_absolute_error, r2_score   

# # Load dataset from CSV
# file_path = "Ahmedabad_Housing_Model.csv"  # Update path if needed
# df = pd.read_csv(file_path)

# # Features for prediction (simplified)
# features = ["Rooms", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt"]

# # Feature descriptions for user guidance
# feature_desc = {
#     "Rooms": "Number of rooms (e.g., 1, 2, 3)",
#     "Bathroom": "Number of bathrooms (e.g., 1, 2)",
#     "Car": "Number of car parking slots (e.g., 0, 1, 2)",
#     "Landsize": "Total land area in square feet (sq ft)",
#     "BuildingArea": "Built-up area of the house in square feet (sq ft)",
#     "YearBuilt": "Year when the house was built (e.g., 2015)",
# }

# X = df[features]
# y = df["Price (INR)"]

# # Split dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Create models
# dt_model = DecisionTreeRegressor(random_state=42)
# rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# # Train models
# dt_model.fit(X_train, y_train)
# rf_model.fit(X_train, y_train)

# # Evaluate models
# dt_pred_test = dt_model.predict(X_test)
# rf_pred_test = rf_model.predict(X_test)

# print("Decision Tree MAE:", mean_absolute_error(y_test, dt_pred_test))
# print("Decision Tree R2:", r2_score(y_test, dt_pred_test))
# print("Random Forest MAE:", mean_absolute_error(y_test, rf_pred_test))
# print("Random Forest R2:", r2_score(y_test, rf_pred_test))

# # Take user input for prediction with guidance
# print("\nEnter property details to predict price:")
# user_input = {}
# for feature in features:
#     prompt = f"{feature} ({feature_desc[feature]}): "
#     value = float(input(prompt))
#     user_input[feature] = [value]

# user_df = pd.DataFrame(user_input)

# # Predict price
# dt_price = dt_model.predict(user_df)[0]
# rf_price = rf_model.predict(user_df)[0]


# # Function to convert INR to readable format
# def format_price(price_inr):
#     if price_inr >= 1e7:  # 1 crore
#         return f"{price_inr/1e7:.2f} Cr"
#     elif price_inr >= 1e5:  # 1 lakh
#         return f"{price_inr/1e5:.2f} Lakh"
#     else:
#         return f"{price_inr:.0f} INR"


# print(f"\nPredicted Price by Decision Tree: {format_price(dt_price)}")
# print(f"Predicted Price by Random Forest: {format_price(rf_price)}")
