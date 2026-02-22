from flask import Flask, render_template, request, send_file
import joblib
import pandas as pd
import sqlite3
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
import os

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
model = joblib.load("heart_pipeline.pkl")
print("Model loaded. Features:", model.named_steps["preprocessor"].feature_names_in_)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            risk_score REAL,
            prediction INTEGER,
            timestamp TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.form.to_dict()

    # ---------------- Convert Inputs ----------------
    numeric_cols = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
    categorical_cols = ["sex", "dataset", "cp", "fbs", "restecg", "exang", "slope", "thal"]

    # Convert numeric inputs
    for col in numeric_cols:
        data[col] = float(data[col])

    # Convert True/False dropdowns to string/numeric mapping
    tf_map = {"True": 1, "False": 0}
    for col in ["fbs", "exang"]:
        if data[col] in tf_map:
            data[col] = str(data[col])  # Keep as string for OneHotEncoder

    # Convert other categorical inputs to string
    for col in ["sex","dataset","cp","restecg","slope","thal"]:
        data[col] = str(data[col])

    # Create dataframe
    df = pd.DataFrame([data])

    # Predict
    prob = model.predict_proba(df)[0][1]
    prediction = 1 if prob > 0.5 else 0
    risk_score = round(prob * 100, 2)

    # Save to DB
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO patients (age, risk_score, prediction, timestamp) VALUES (?, ?, ?, ?)",
        (data["age"], risk_score, prediction, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

    # Render result
    return render_template(
        "result.html",
        risk_score=risk_score,
        prediction=prediction
    )

# ---------------- HISTORY DASHBOARD ----------------
@app.route("/history")
def history():
    conn = sqlite3.connect("database.db")
    df = pd.read_sql_query("SELECT * FROM patients ORDER BY timestamp ASC", conn)
    conn.close()
    return render_template(
        "history.html",
        data=df.to_dict(orient="records")
    )

# ---------------- PDF REPORT ----------------
@app.route("/download/<int:risk>")
def download(risk):
    filename = "report.pdf"
    doc = SimpleDocTemplate(filename)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("Heart Health Risk Report", styles["Title"]))
    elements.append(Spacer(1, 0.5 * inch))

    table_data = [
        ["Risk Score", f"{risk}%"],
        ["Assessment", "High Risk" if risk > 50 else "Low Risk"],
        ["Generated On", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    ]

    table = Table(table_data)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    elements.append(table)
    doc.build(elements)

    return send_file(filename, as_attachment=True)

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)