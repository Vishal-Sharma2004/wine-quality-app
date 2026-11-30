import urllib.request
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="VinoAI | Wine Quality Predictor", page_icon="🍷", layout="wide")

FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol"
]
DATASETS = {
    "Red Wine": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "White Wine": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
}
MODEL_FILES = {"Red Wine": "rf_model_red.pkl", "White Wine": "rf_model_white.pkl"}

@st.cache_resource
def load_models():
    models = {}
    for wine_type, url in DATASETS.items():
        model_path = Path(MODEL_FILES[wine_type])
        if model_path.exists():
            models[wine_type] = joblib.load(model_path)
            continue
        data_path = Path("winequality-" + ("red" if wine_type == "Red Wine" else "white") + ".csv")
        if not data_path.exists():
            urllib.request.urlretrieve(url, data_path)
        data = pd.read_csv(data_path, sep=";")
        data.columns = [c.strip().replace(" ", "_") for c in data.columns]
        X = data[FEATURES]
        y = (data["quality"] >= 7).astype(int)
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
        models[wine_type] = model
    return models

with st.spinner("Loading or training the wine-quality models on first launch..."):
    try:
        models = load_models()
    except Exception as exc:
        st.error("The models could not be loaded. Please refresh the app and try again.")
        st.exception(exc)
        st.stop()

PRESETS = {
    "Red Wine": {
        "Standard Batch (Score ~5)": [7.4, 0.70, 0.00, 1.9, 0.076, 11, 34, 0.9978, 3.51, 0.56, 9.4],
        "Reserve Vintage (Score ≥ 7)": [8.5, 0.28, 0.56, 1.8, 0.092, 35, 103, 0.9969, 3.30, 0.75, 12.8],
    },
    "White Wine": {
        "Standard Batch (Score ~5)": [7.0, 0.27, 0.36, 20.7, 0.045, 45, 170, 1.0010, 3.00, 0.45, 8.8],
        "Reserve Vintage (Score ≥ 7)": [6.6, 0.16, 0.40, 1.5, 0.044, 48, 143, 0.9912, 3.54, 0.52, 12.4],
    },
}

st.title("🍷 VinoAI Quality Analyzer")
st.caption("Predict wine quality from its physicochemical properties using Random Forest.")

with st.sidebar:
    st.header("Configuration")
    wine_type = st.radio("Wine Variety", list(DATASETS))
    preset = st.selectbox("Quick Load Preset", list(PRESETS[wine_type]))
    defaults = PRESETS[wine_type][preset]

st.subheader(f"{'🔴' if wine_type == 'Red Wine' else '🟡'} {wine_type}")
st.write("Adjust the laboratory measurements below to generate a prediction.")
left, right = st.columns([1.2, 1], gap="large")

with left:
    st.subheader("Physicochemical Properties")
    c1, c2 = st.columns(2)
    with c1:
        fixed_acidity = st.slider("Fixed Acidity", 3.5, 16.0, float(defaults[0]), 0.1)
        volatile_acidity = st.slider("Volatile Acidity", 0.05, 1.60, float(defaults[1]), 0.01)
        citric_acid = st.slider("Citric Acid", 0.0, 1.7, float(defaults[2]), 0.01)
        residual_sugar = st.slider("Residual Sugar", 0.5, 66.0, float(defaults[3]), 0.1)
        chlorides = st.number_input("Chlorides", 0.010, 0.650, float(defaults[4]), 0.001, format="%.3f")
        free_sulfur_dioxide = st.slider("Free Sulfur Dioxide", 1.0, 290.0, float(defaults[5]), 1.0)
    with c2:
        total_sulfur_dioxide = st.slider("Total Sulfur Dioxide", 6.0, 440.0, float(defaults[6]), 1.0)
        density = st.number_input("Density", 0.9850, 1.0400, float(defaults[7]), 0.0001, format="%.4f")
        pH = st.slider("pH Level", 2.70, 4.10, float(defaults[8]), 0.01)
        sulphates = st.slider("Sulphates", 0.20, 2.00, float(defaults[9]), 0.01)
        alcohol = st.slider("Alcohol (% by vol)", 8.0, 15.0, float(defaults[10]), 0.1)

input_df = pd.DataFrame([[
    fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
    free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol
]], columns=FEATURES)
model = models[wine_type]
prediction = int(model.predict(input_df)[0])
probability = float(model.predict_proba(input_df)[0][1])

with right:
    st.subheader("Prediction Results")
    verdict = "High Quality" if prediction == 1 else "Standard"
    st.metric("Classification", verdict, "Quality score ≥ 7" if prediction else "Quality score < 7")
    st.metric("High-Quality Probability", f"{probability:.1%}")
    st.progress(probability, text="Estimated high-quality probability")
    if prediction:
        st.success("This profile is predicted to be in the high-quality category.")
    else:
        st.info("This profile is predicted to be in the standard-quality category.")
    st.subheader("Key Model Features")
    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True).tail(6)
    st.bar_chart(importance.set_index("Feature"), horizontal=True)

st.caption("This is a machine-learning estimate, not a laboratory certification or guarantee of actual wine quality.")
