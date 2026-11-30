# VinoAI – Wine Quality Prediction

VinoAI is a machine-learning application that predicts whether a red or white wine belongs to the **high-quality** category based on its physicochemical properties.

The project uses separate Random Forest classifiers for red and white wine and provides an interactive interface built with Streamlit.

## Features

- Predicts red wine and white wine quality using separate trained models.
- Uses 11 physicochemical input features.
- Classifies wine into:
  - **High Quality:** quality score of 7 or higher.
  - **Standard:** quality score below 7.
- Displays the model's predicted high-quality probability.
- Shows the six most important features for the selected model.
- Includes preset chemical profiles for quick testing.

## Tech Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib

## Project Structure

```text
wine-quality/
├── app.py
├── model01.py
├── requirements.txt
├── rf_model_red.pkl
├── rf_model_white.pkl
├── winequality-red.csv
├── winequality-white.csv
└── README.md
```

## Dataset

The project uses the **Wine Quality** datasets from the UCI Machine Learning Repository:

- Red wine: `winequality-red.csv`
- White wine: `winequality-white.csv`

Dataset page: https://archive.ics.uci.edu/dataset/186/wine+quality

Each dataset contains physicochemical measurements and a quality score. The training script converts the quality score into a binary target:

- `1` when `quality >= 7`
- `0` when `quality < 7`

The model uses these 11 input features:

1. Fixed acidity
2. Volatile acidity
3. Citric acid
4. Residual sugar
5. Chlorides
6. Free sulfur dioxide
7. Total sulfur dioxide
8. Density
9. pH
10. Sulphates
11. Alcohol

## Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/Vishal-Sharma2004/wine-quality-app.git
   cd wine-quality-app
   ```

2. (Optional but recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows:

   ```bash
   venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Train the Models

Run the training script:

```bash
python model01.py
```

The script downloads the red and white wine datasets from the UCI repository, trains two `RandomForestClassifier` models with 100 trees, and saves:

- `rf_model_red.pkl`
- `rf_model_white.pkl`

The script uses a stratified 80/20 train-test split configuration, but currently fits the models on the training portion and does not calculate or report test-set evaluation metrics.

## Run the Streamlit App

The app automatically downloads the UCI datasets and trains both models on its first launch if the saved model files are not present. The generated model files are cached for subsequent runs. You can also train them manually with the script below:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Deploy Online

This is a Streamlit application, so GitHub stores the source code while Streamlit Community Cloud hosts the running app. To deploy:

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app** and choose this repository: `Vishal-Sharma2004/wine-quality-app`.
3. Select the `main` branch and set the main file path to `app.py`.
4. Select **Deploy**. The first launch downloads the datasets and trains the models, so initial startup may take a few minutes.

After deployment, Streamlit will provide a public app URL.

## How to Use

1. Select **Red Wine** or **White Wine** from the sidebar.
2. Choose a preset profile, or adjust the physicochemical values using the controls.
3. View the prediction in the results panel.
4. Review the high-quality probability and feature-importance chart.
<img width="1778" height="832" alt="Screenshot 2026-11-30 135343" src="https://github.com/user-attachments/assets/01f2f2ab-18fb-4e14-9a5b-174d91d58c17" />
<img width="1827" height="837" alt="Screenshot 2026-11-30 134900" src="https://github.com/user-attachments/assets/dbe52190-33c8-42fe-bfe5-29b1e8dccae3" />

## Model Details

| Item | Details |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of estimators | 100 |
| Models | Separate red wine and white wine models |
| Target | High quality (`quality >= 7`) |
| Random state | 42 |

## Notes

- The displayed probability is the model's estimated probability for the high-quality class; it is not a guarantee of actual wine quality.
- Predictions depend on the quality and range of the input measurements.
- The repository does not currently include reported accuracy, precision, recall, F1-score, or other test-set metrics.
- The saved `.pkl` model files should be loaded only from trusted sources.

## Acknowledgements

Dataset: Cortez et al., **Modeling wine preferences by data mining from physicochemical properties**, and the UCI Machine Learning Repository.
