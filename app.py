import os
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "bmw_price_model.pkl")

model = joblib.load(MODEL_PATH)
app = Flask(__name__)

REQUIRED_COLUMNS = list(model.feature_names_in_)
LOWERCASE_COLUMNS = {
    "fuel_type",
    "transmission",
    "body_type",
    "color",
    "accident_history",
    "service_history",
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Invalid or missing JSON payload"}), 400

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in data]
    if missing_cols:
        return jsonify({
            "error": "Missing required fields",
            "missing_fields": missing_cols,
        }), 400

    try:
        cleaned = dict(data)
        for col in LOWERCASE_COLUMNS:
            if isinstance(cleaned.get(col), str):
                cleaned[col] = cleaned[col].strip().lower()

        input_df = pd.DataFrame([cleaned])
        prediction = model.predict(input_df)[0]
        return jsonify({"predicted_price": round(float(prediction), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
