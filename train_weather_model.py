import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
data = pd.read_csv("weather_data.csv/weather_data.csv")

X = data[['temperature', 'humidity', 'rainfall']]
y = data[['next_temperature', 'next_humidity', 'next_rainfall']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "weather_model.pkl")

print("✅ Real Weather ML Model Saved")
