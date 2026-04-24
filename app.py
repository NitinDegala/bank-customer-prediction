from flask import Flask, render_template, request
import pickle
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load model and scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("standar_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Collect form inputs
            features = [
                float(request.form["campaign_trim"]),
                float(request.form["emp_var_rate_trim"]),
                float(request.form["cons_price_idx_trim"]),
                float(request.form["cons_conf_idx_trim"]),
                float(request.form["euribor3m_trim"]),
                float(request.form["nr_employed_trim"]),
                float(request.form["job_blue-collar"]),
                float(request.form["job_entrepreneur"]),
                float(request.form["job_housemaid"]),
                float(request.form["job_management"]),
                float(request.form["job_retired"]),
                float(request.form["job_self-employed"]),
                float(request.form["job_services"]),
                float(request.form["job_student"]),
                float(request.form["job_technician"]),
                float(request.form["job_unemployed"]),
                float(request.form["job_unknown"]),
                float(request.form["marital_married"]),
                float(request.form["marital_single"]),
                float(request.form["marital_unknown"]),
                float(request.form["default_unknown"]),
                float(request.form["default_yes"]),
                float(request.form["housing_unknown"]),
                float(request.form["housing_yes"]),
                float(request.form["loan_unknown"]),
                float(request.form["loan_yes"]),
                float(request.form["contact_telephone"]),
                float(request.form["poutcome_nonexistent"]),
                float(request.form["poutcome_success"]),
                float(request.form["education_od"]),
                float(request.form["month_od"]),
                float(request.form["day_of_week_od"])
            ]

            # Convert to numpy array
            features_array = np.array([features])

            # Scale features
            features_scaled = scaler.transform(features_array)

            # Make prediction
            prediction = model.predict(features_scaled)[0]
            if prediction == 0:
                return render_template("index.html", prediction='Bad Customer')
            else:
                return render_template("index.html", prediction="Good Customer")

        except Exception as e:
            # If an error occurs during POST, render the template with the error message
            prediction = f"Error: {str(e)}"
            return render_template("index.html", prediction=prediction) # <--- Added return here for error handling

    # This handles the initial GET request (when the page is loaded)
    # and any scenario where the POST block didn't execute or encountered an error.
    return render_template("index.html", prediction=prediction) # <--- ADDED REQUIRED RETURN STATEMENT


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
