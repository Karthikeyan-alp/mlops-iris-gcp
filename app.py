"""
app.py

Local UI for Iris Prediction

Run:
    python app.py
Then open:
    http://127.0.0.1:5000
"""

import joblib
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

model = joblib.load("iris_model.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Iris Prediction</title>
    <style>
        body { font-family: Arial; background:#f5f5f5; text-align:center; padding:40px; }
        input { padding:8px; margin:5px; width:200px; }
        button { padding:10px 20px; background:#007bff; color:white; border:none; }
        .result { margin-top:20px; font-size:20px; font-weight:bold; }
    </style>
</head>
<body>
    <h1>Iris Flower Prediction</h1>

    <form method="POST">
        <input name="sepal_length" placeholder="Sepal Length" required><br>
        <input name="sepal_width" placeholder="Sepal Width" required><br>
        <input name="petal_length" placeholder="Petal Length" required><br>
        <input name="petal_width" placeholder="Petal Width" required><br>
        <button type="submit">Predict</button>
    </form>

    {% if prediction %}
        <div class="result">
            Prediction: {{ prediction }}
        </div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        features = np.array([[
            float(request.form["sepal_length"]),
            float(request.form["sepal_width"]),
            float(request.form["petal_length"]),
            float(request.form["petal_width"])
        ]])

        prediction = model.predict(features)[0]

    return render_template_string(HTML, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
