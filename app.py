from flask import Flask, render_template, request
import numpy as np
import pickle
import joblib
import matplotlib.pyplot as plt
import os
import random

app = Flask(__name__)

# Load your trained model
model = joblib.load(open("model.pkl", "rb"))
weather_model = joblib.load("weather_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/index')
def index():
    return render_template("index.html")


@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/dataset')
def dataset():
    return render_template("dataset.html")

@app.route('/predict')
def predict_page():
    return render_template("predict.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # get input values from the form
            temp = float(request.form.get('temperature', 0))
            rain = float(request.form.get('rainfall', 0))
            hum = float(request.form.get('humidity', 0))
            soil_ph = float(request.form.get('soil_ph', 0))
            fert = float(request.form.get('fertilizer', 0))

            # Convert to numpy array for prediction
            X = np.array([[temp, rain, hum, soil_ph, fert]])
            pred = model.predict(X)[0]
            pred=round(pred,2)
            pred=pred*1000
            
            return render_template("result.html", result=pred)
        
        except Exception as e:
            return f"Error in prediction: {e}"
    else:
        return render_template("predict.html")
   
crop_rules = {
    "Rice": {
        "N": (60, 120),
        "P": (40, 80),
        "K": (40, 80),
        "soil_ph": (5.5, 7.0),
        "Temperature": (20, 35),
        "humidity": (60, 90),
        "rainfall": (100, 300),
        "soil": ["clay", "loamy"],
        "season": ["kharif"],
        "water": ["high"],
        "land_size": (1, 10)
    },
    "Wheat": {
        "N": (40, 90),
        "P": (30, 60),
        "K": (30, 60),
        "soil_ph": (6.0, 7.5),
        "Temperature": (15, 25),
        "humidity": (40, 60),
        "rainfall": (50, 100),
        "soil": ["loamy"],
        "season": ["rabi"],
        "water": ["medium"],
        "land_size": (1, 8)
    },
    "Maize": {
        "N": (50, 100),
        "P": (40, 80),
        "K": (40, 80),
        "soil_ph": (5.8, 7.2),
        "Temperature": (18, 30),
        "humidity": (50, 70),
        "rainfall": (60, 120),
        "soil": ["sandy", "loamy"],
        "season": ["kharif"],
        "water": ["medium"],
        "land_size": (1, 6)
    },
    "Cotton": {
        "N": (50, 90),
        "P": (30, 60),
        "K": (40, 70),
        "soil_ph": (5.5, 8.0),
        "Temperature": (21, 35),
        "humidity": (50, 70),
        "rainfall": (50, 100),
        "soil": ["black", "loamy"],
        "season": ["kharif"],
        "water": ["low"],
        "land_size": (2, 15)
    },
    "Sugarcane": {
        "N": (90, 150),
        "P": (50, 100),
        "K": (50, 100),
        "soil_ph": (6.0, 7.5),
        "Temperature": (20, 38),
        "humidity": (60, 85),
        "rainfall": (100, 200),
        "soil": ["loamy", "clay"],
        "season": ["annual"],
        "water": ["high"],
        "land_size": (2, 30)
    },

    "Groundnut": {
        "N": (20, 60),
        "P": (30, 60),
        "K": (30, 60),
        "soil_ph": (5.5, 7.0),
        "Temperature": (25, 35),
        "humidity": (50, 70),
        "rainfall": (50, 100),
        "soil": ["sandy", "loamy"],
        "season": ["kharif"],
        "water": ["low"],
        "land_size": (1, 10)
    },

    "Chili": {
        "N": (40, 80),
        "P": (30, 60),
        "K": (30, 60),
        "soil_ph": (6.0, 7.5),
        "Temperature": (20, 30),
        "humidity": (50, 70),
        "rainfall": (60, 120),
        "soil": ["loamy"],
        "season": ["kharif", "rabi"],
        "water": ["medium"],
        "land_size": (1, 8)
    },
    "Tomato": {
        "N": (40, 80),
        "P": (30, 60),
        "K": (40, 80),
        "soil_ph": (5.5, 7.5),
        "Temperature": (18, 30),
        "humidity": (50, 70),
        "rainfall": (60, 120),
        "soil": ["loamy", "sandy"],
        "season": ["rabi", "summer"],
        "water": ["medium"],
        "land_size": (1, 6)
    },

    "Onion": {
        "N": (30, 60),
        "P": (20, 40),
        "K": (30, 50),
        "soil_ph": (6.0, 7.5),
        "Temperature": (15, 30),
        "humidity": (50, 70),
        "rainfall": (50, 100),
        "soil": ["loamy"],
        "season": ["rabi"],
        "water": ["medium"],
        "land_size": (1, 8)
    },

    "Potato": {
        "N": (60, 120),
        "P": (40, 80),
        "K": (60, 120),
        "soil_ph": (5.0, 6.5),
        "Temperature": (15, 25),
        "humidity": (60, 80),
        "rainfall": (70, 120),
        "soil": ["sandy", "loamy"],
        "season": ["rabi"],
        "water": ["medium"],
        "land_size": (1, 5)
    },

    "Brinjal": {
        "N": (40, 80),
        "P": (30, 60),
        "K": (40, 80),
        "soil_ph": (5.5, 7.0),
        "Temperature": (20, 35),
        "humidity": (50, 70),
        "rainfall": (60, 120),
        "soil": ["loamy"],
        "season": ["kharif", "rabi"],
        "water": ["medium"],
        "land_size": (1, 6)
    },

    "Cabbage": {
        "N": (80, 120),
        "P": (40, 80),
        "K": (60, 120),
        "soil_ph": (6.0, 7.5),
        "Temperature": (15, 25),
        "humidity": (60, 80),
        "rainfall": (80, 150),
        "soil": ["loamy"],
        "season": ["rabi"],
        "water": ["medium"],
        "land_size": (1, 5)
    },

    "Carrot": {
        "N": (30, 60),
        "P": (20, 40),
        "K": (30, 60),
        "soil_ph": (6.0, 6.8),
        "Temperature": (15, 25),
        "humidity": (50, 70),
        "rainfall": (50, 100),
        "soil": ["sandy"],
        "season": ["rabi"],
        "water": ["low"],
        "land_size": (1, 4)
    },

    "Banana": {
        "N": (100, 200),
        "P": (60, 120),
        "K": (150, 300),
        "soil_ph": (6.0, 7.5),
        "Temperature": (20, 35),
        "humidity": (70, 90),
        "rainfall": (100, 200),
        "soil": ["loamy"],
        "season": ["kharif"],
        "water": ["high"],
        "land_size": (2, 15)
    },

    "Sunflower": {
        "N": (40, 80),
        "P": (20, 40),
        "K": (40, 80),
        "soil_ph": (6.0, 7.5),
        "Temperature": (20, 30),
        "humidity": (40, 60),
        "rainfall": (50, 100),
        "soil": ["black", "loamy"],
        "season": ["kharif", "rabi"],
        "water": ["low"],
        "land_size": (1, 10)
    },

    "Mustard": {
        "N": (40, 60),
        "P": (20, 40),
        "K": (20, 40),
        "soil_ph": (6.0, 7.5),
        "Temperature": (10, 25),
        "humidity": (40, 60),
        "rainfall": (40, 80),
        "soil": ["loamy"],
        "season": ["rabi"],
        "water": ["low"],
        "land_size": (1, 10)
    }
}

@app.route('/crop_recommendation')
def crop_recommendation():
    return render_template("crop_recommendation.html")

@app.route("/recommend_result", methods=["POST"])
def recommend_result():

    N = float(request.form.get("N",0))
    P = float(request.form.get("P",0))
    K = float(request.form.get("K",0))
    soil_ph = float(request.form.get("soil_ph",0))
    Temperature = float(request.form.get("Temperature",0))
    humidity = float(request.form.get("humidity",0))
    rainfall = float(request.form.get("rainfall",0))
    land_size = float(request.form.get("land_size",0))
    soil = request.form.get("soil",'').lower()
    season = request.form.get("season",'').lower()
    water = request.form.get("water",'').lower()
    

    scores = {}

    for crop, r in crop_rules.items():
        score = 0

        if r["N"][0] <= N <= r["N"][1]: score += 1
        if r["P"][0] <= P <= r["P"][1]: score += 1
        if r["K"][0] <= K <= r["K"][1]: score += 1
        if r["soil_ph"][0] <= soil_ph <= r["soil_ph"][1]: score += 1
        if r["Temperature"][0] <= Temperature <= r["Temperature"][1]: score += 1
        if r["humidity"][0] <= humidity <= r["humidity"][1]: score += 1
        if r["rainfall"][0] <= rainfall <= r["rainfall"][1]: score += 1
        if soil in r["soil"]: score += 1
        if season in r["season"]: score += 1
        if water in r["water"]: score += 1
        if r["land_size"][0] <= land_size <= r["land_size"][1]: score += 1

        scores[crop] = score

    top_crops = sorted(scores, key=scores.get, reverse=True)[:3]

    return render_template("recommend_result.html", crops=top_crops)


# ===============================
# WEATHER CONDITION FUNCTION
# ===============================
def get_weather_condition(rainfall, Temperature):
    if rainfall > 15:
        return "Heavy Rain"
    elif rainfall > 5:
        return "Light Rain"
    elif Temperature > 33:
        return "Hot"
    elif Temperature > 30:
        return "Sunny"
    else:
        return "Cloudy"

# ===============================
# WEATHER ROUTE
# ===============================
@app.route('/weather', methods=['GET', 'POST'])
def weather():

    weather_data = []
    future_Temperature = []
    future_humidity = []
    future_rainfall = []

    if request.method == 'POST':

        # USER INPUT
        Temperature = float(request.form.get('Temperature'))
        humidity = float(request.form.get('humidity'))
        rainfall = float(request.form.get('rainfall'))

        # 7 DAYS AI PREDICTION
        for i in range(7):

            # REAL AI MODEL PREDICTION
            rain_pred = weather_model.predict(
                [[Temperature, humidity, rainfall]]
            )[0]
            pred=float(rain_pred[0])
            rainfall = round(max(0, rainfall), 1)

            condition = get_weather_condition(rainfall, Temperature)

            weather_data.append({
                "day": f"Day {i+1}",
                "Temperature": round(Temperature, 1),
                "humidity": round(humidity, 1),
                "rainfall": rainfall,
                "weather": condition
            })

            future_Temperature.append(Temperature)
            future_humidity.append(humidity)
            future_rainfall.append(rainfall)

            # NEXT DAY VARIATION
            Temperature += random.uniform(-1, 1)
            humidity += random.uniform(-3, 3)

        # ===============================
        # GRAPH GENERATION
        # ===============================
        days = [1, 2, 3, 4, 5, 6, 7]

        plt.figure(figsize=(10, 5))
        plt.plot(days, future_Temperature, marker='o', label='Temperature (°C)')
        plt.plot(days, future_humidity, marker='o', label='Humidity (%)')
        plt.plot(days, future_rainfall, marker='o', label='Rainfall (mm)')

        plt.xlabel("Next 7 Days")
        plt.ylabel("Values")
        plt.title("7 Days Weather Prediction (AI)")
        plt.legend()
        plt.grid(True)

        if not os.path.exists('static'):
            os.makedirs('static')

        plt.savefig('static/weather.png')
        plt.close()

        return render_template(
            'weather_result.html',
            weather_data=weather_data
        )

    return render_template('weather.html')

# ---------- Crop Protection AI Logic ----------
crop_protection_rules = {
    "Rice": {
        "Yellow leaves": {
            "problem": "Nitrogen Deficiency",
            "solution": "Apply urea fertilizer (45–50 kg/ha)"
        },
        "Brown spots": {
            "problem": "Brown Spot Disease",
            "solution": "Apply fungicide (Mancozeb)"
        }
    },
    "Tomato": {
        "White powder": {
            "problem": "Powdery Mildew",
            "solution": "Spray sulphur fungicide or neem oil"
        },
        "Leaf curl": {
            "problem": "Leaf Curl Virus",
            "solution": "Use resistant variety and control whiteflies"
        }
    },
    "Cotton": {
        "Holes in leaves": {
            "problem": "Bollworm Pest",
            "solution": "Apply recommended insecticide"
        }
    },
    "Mustard": {
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen-rich fertilizer"
        },
        "White spots": {
            "problem": "White Rust",
            "solution": "Spray fungicide (Mancozeb)"
        }
    },
    "Sunflower": {
        "Leaf spots": {
            "problem": "Leaf Spot Disease",
            "solution": "Use Copper-based fungicide"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        }
    },
    "Banana": {
        "Black leaf spots": {
            "problem": "Black Sigatoka",
            "solution": "Spray fungicide (Propiconazole)"
        },
        "Yellowing leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Potassium and Nitrogen fertilizer"
        }
    },
    "Carrot": {
        "Wilted leaves": {
            "problem": "Fusarium Wilt",
            "solution": "Use disease-free seeds and rotate crop"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        }
    },
    "Cabbage": {
        "Holes in leaves": {
            "problem": "Cabbage Worm Pest",
            "solution": "Spray recommended insecticide"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply balanced NPK fertilizer"
        }
    },
    "Brinjal": {
        "Leaf curl": {
            "problem": "Leaf Curl Virus",
            "solution": "Use resistant variety and control whiteflies"
        },
        "Holes in leaves": {
            "problem": "Shoot and Fruit Borer",
            "solution": "Spray recommended insecticide"
        }
    },
    "Potato": {
        "Brown spots": {
            "problem": "Early Blight",
            "solution": "Spray fungicide (Mancozeb)"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply balanced fertilizer"
        }
    },
    "Onion": {
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        },
        "White mold": {
            "problem": "Downy Mildew",
            "solution": "Spray fungicide (Mancozeb or Metalaxyl)"
        }
    },
    "Chili": {
        "Leaf spots": {
            "problem": "Anthracnose",
            "solution": "Spray Copper-based fungicide"
        },
        "Curl leaves": {
            "problem": "Leaf Curl Virus",
            "solution": "Use resistant varieties and control whiteflies"
        }
    },
    "Groundnut": {
        "Yellow leaves": {
            "problem": "Nitrogen Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        },
        "Leaf spots": {
            "problem": "Leaf Spot Disease",
            "solution": "Spray fungicide (Mancozeb)"
        }
    },
    "Sugarcane": {
        "Red leaf": {
            "problem": "Red Rot",
            "solution": "Use resistant varieties and fungicide treatment"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply balanced fertilizer"
        }
    },
    "Maize": {
        "White streaks": {
            "problem": "Maize Streak Virus",
            "solution": "Use resistant varieties and control leafhoppers"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        }
    },
    "Wheat": {
        "White powder": {
            "problem": "Powdery Mildew",
            "solution": "Spray fungicide (Sulphur-based)"
        },
        "Yellow leaves": {
            "problem": "Nutrient Deficiency",
            "solution": "Apply Nitrogen fertilizer"
        }
    }
}


@app.route("/crop_protection", methods=["GET", "POST"])
def crop_protection():
    result = None

    if request.method == "POST":
        crop = request.form.get("crop",0)
        symptom = request.form.get("symptom",0)

        if crop in crop_protection_rules and symptom in crop_protection_rules[crop]:
            data = crop_protection_rules[crop][symptom]
            result = {
                "problem": data["problem"],
                "solution": data["solution"]
            }
        else:
            result = {
                "problem": "No major disease detected",
                "solution": "Maintain field hygiene and proper irrigation"
            }

    return render_template("crop_protection.html", result=result)


if __name__ == "__main__":
    app.run(debug=True, threaded=False)