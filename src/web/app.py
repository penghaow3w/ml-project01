import os
import sys

from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.predict import get_predictor

app = Flask(__name__)

DUTCH_CITIES = [
    "Amsterdam", "Rotterdam", "The Hague", "Utrecht", "Eindhoven",
    "Groningen", "Tilburg", "Almere", "Breda", "Nijmegen",
    "Arnhem", "Haarlem", "Enschede", "Leiden", "Dordrecht",
    "Maastricht", "Delft", "Zwolle", "Leeuwarden", "Den Bosch",
]

PROPERTY_TYPES = [
    "Room", "Apartment", "Studio", "Anti-squat",
    "Student Housing", "Furnished", "Short Term", "Long Term",
]

FURNISHING_OPTIONS = ["Uncarpeted", "Unfurnished", "Furnished"]

FACILITIES_OPTIONS = [
    "Private bathroom", "Private kitchen",
    "Private toilet", "Internet available",
]

STATUS_OPTIONS = ["Student", "Working", "Working student", "Looking for a job"]
OTHER_OPTIONS = ["Smoking inside allowed", "Pets inside allowed"]
ROOMMATES_NUMBER = ["None", "4 or less", "8 or less", "More than 8"]
ROOMMATES_GENDER = ["Male", "Female", "Mixed"]
OWNER_TYPES = ["Private owner", "Real estate agent", "Roommate", "Other"]

predictor = None


def init_predictor():
    global predictor
    if predictor is None:
        try:
            predictor = get_predictor()
            return True
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            return False
    return True


@app.route("/")
def index():
    return render_template(
        "index.html",
        cities=DUTCH_CITIES,
        property_types=PROPERTY_TYPES,
        furnishing_options=FURNISHING_OPTIONS,
        facilities_options=FACILITIES_OPTIONS,
        status_options=STATUS_OPTIONS,
        other_options=OTHER_OPTIONS,
        roommates_numbers=ROOMMATES_NUMBER,
        roommates_genders=ROOMMATES_GENDER,
        owner_types=OWNER_TYPES,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)

    if not init_predictor():
        return jsonify({"error": "Model not loaded"}), 503

    input_dict = build_input_dict(data)
    predicted_price = predictor.predict(input_dict)

    return jsonify({
        "predicted_rent": predicted_price,
        "currency": "EUR",
        "input": data,
    })


def build_input_dict(data):
    d = {}

    city = data.get("city", "")
    if city:
        d["city"] = city

    size_m2 = data.get("size_m2")
    if size_m2 is not None:
        d["size_m2"] = float(size_m2)

    room_type = data.get("room_type", "")
    if room_type:
        d["room_type"] = room_type

    furnishing = data.get("furnishing", "")
    if furnishing:
        d["furnishing"] = furnishing

    d["includes_utilities"] = data.get("includes_utilities", "no")

    days = data.get("days_until_available")
    if days is not None:
        d["days_until_available"] = int(float(days))

    facilities = data.get("facilities", [])
    if isinstance(facilities, list) and facilities:
        d["facilities"] = ";".join(facilities)

    availability = data.get("availability", "")
    if availability:
        d["availability"] = availability

    ideal_count = data.get("ideal_tenant_count")
    if ideal_count is not None:
        d["ideal_tenant_count"] = int(float(ideal_count))

    gender = data.get("gender", "")
    if gender:
        d["gender"] = gender.lower()

    age_min = data.get("age_min")
    if age_min is not None:
        d["age_min"] = int(float(age_min))

    age_max = data.get("age_max")
    if age_max is not None:
        d["age_max"] = int(float(age_max))

    status_values = data.get("status", [])
    if isinstance(status_values, list) and status_values:
        d["status"] = ";".join(status_values)

    other_values = data.get("other", [])
    if isinstance(other_values, list) and other_values:
        d["other"] = ";".join(other_values)

    roommates_number = data.get("roommates_number", "")
    if roommates_number:
        d["roommates_number"] = roommates_number

    roommates_gender = data.get("roommates_gender", "")
    if roommates_gender:
        d["roommates_gender"] = roommates_gender

    owner_type = data.get("owner_type", "")
    if owner_type:
        d["owner_type"] = owner_type

    return d


if __name__ == "__main__":
    init_predictor()
    app.run(debug=True, host="0.0.0.0", port=5000)