from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

app = Flask(__name__)


data = pd.DataFrame({
    'Temperature': [30, 32, 28, 26, 31],
    'Rainfall': [120, 140, 100, 80, 130],
    'Humidity': [70, 75, 65, 60, 72],
    'Soil_pH': [6.5, 6.8, 6.2, 5.9, 6.7],
    'Fertilizer': [40, 45, 35, 30, 42],
    'Yield': [2.6, 2.9, 2.1, 1.8, 2.7]
})

X = data[['Temperature', 'Rainfall', 'Humidity', 'Soil_pH', 'Fertilizer']]
y = data['Yield']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor()
model.fit(X_train, y_train)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        temp = float(request.form['Temperature'])
        rain = float(request.form['Rainfall'])
        hum = float(request.form['Humidity'])
        ph = float(request.form['Soil_pH'])
        fert = float(request.form['Fertilizer'])

        input_data = np.array([[temp, rain, hum, ph, fert]])
        pred = model.predict(input_data)[0]

        result = round(pred, 2)

    return render_template("index.html", prediction=result)
@app.route("/crop_recommendation")
def crop_recommendation():
    return render_template("crop_recommendation.html")

@app.route("/recommend_result", methods=["POST"])
def recommend_result():
    
    land_size = request.form.get('land_size')
    water = request.form.get('water')
    soil = request.form.get('soil')
    season = request.form.get('season')

    N = float(request.form.get("N",0))
    P = float(request.form.get("P",0))
    K = float(request.form.get("K",0))
    soil_ph = float(request.form.get("soil_ph",0))
    Temperature = float(request.form.get("Temperature",0))
    humidity = float(request.form.get("humidity",0))
    aainfall = float(request.form.get("rainfall",0))
    land_size = float(request.form.get("land_size",0))
    soil = request.form.get("soil",'').lower()
    season = request.form.get("season",'').lower()
    water = request.form.get("water",'').lower()
    


    # dummy result (later ML connect pannalam)
    crops = ["Rice", "Wheat", "Maize" ,"Cotton", "Sugarcane", "Groundnut", "Chili", "Tomato","Onion","Potato","Brinjal","Brinjal","Cabbage", "Carrot","Banana","Sunflower","Mustard"]

    return render_template("recommend_result.html", crops=crops)



if __name__ == "__main__":
    app.run(debug=True)