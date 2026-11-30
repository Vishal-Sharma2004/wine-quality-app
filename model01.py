import urllib.request
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol"
]

DATASETS = {
    "red": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "white": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
}

for wine_type, url in DATASETS.items():
    csv_path = f"winequality-{wine_type}.csv"
    model_path = f"rf_model_{wine_type}.pkl"

    print(f"Downloading {wine_type} wine dataset...")
    urllib.request.urlretrieve(url, csv_path)

    data = pd.read_csv(csv_path, sep=";")
    data.columns = [column.strip().replace(" ", "_") for column in data.columns]
    X = data[FEATURES]
    y = (data["quality"] >= 7).astype(int)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)
    print(f"Saved {model_path}")

print("Both wine-quality models are ready.")
