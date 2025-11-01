import os
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import numpy as np

app = Flask(__name__)

# File paths
MODEL_PATH = "model.pkl"
REAL_TIME_PREDICTIONS_PATH = 'data/real_time_predictions.csv'
BATCH_PREDICTIONS_PATH = 'data/batch_predictions.csv'
ONLINE_DATA_PATH = 'data/online_data.csv'

# Feature names
REQUIRED_FEATURES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'BMI', 'DiabetesPedigreeFunction', 'Age'
]


# ---------------------- DATASET ----------------------
def fetch_and_save_data():
    """Download dataset and save it locally."""
    url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
    columns = REQUIRED_FEATURES + ['Outcome']
    data = pd.read_csv(url, header=None, names=columns)
    os.makedirs("data", exist_ok=True)
    data.to_csv(ONLINE_DATA_PATH, index=False)
    print("✅ Dataset downloaded and saved into data folder")
    return data


# ---------------------- MODEL TRAINING ----------------------
def train_and_save_model():
    """Train RandomForest model and save it."""
    if not os.path.exists(ONLINE_DATA_PATH):
        data = fetch_and_save_data()
    else:
        data = pd.read_csv(ONLINE_DATA_PATH)

    X = data.drop(columns=['Outcome'])
    y = data['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model trained successfully! Accuracy: {accuracy:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"✅ Model saved at {MODEL_PATH}")


# ---------------------- LOAD MODEL ----------------------
def load_model():
    """Load model or train if not found."""
    if not os.path.exists(MODEL_PATH):
        print("⚠️ Model not found. Training a new model...")
        train_and_save_model()
    return joblib.load(MODEL_PATH)


model = load_model()


# ---------------------- INPUT VALIDATION ----------------------
def validate_input(data, required_features):
    """Ensure all required features are present."""
    missing_features = [feature for feature in required_features if feature not in data]
    if missing_features:
        raise ValueError(f"Missing features in input data: {', '.join(missing_features)}")


# ---------------------- ROUTES ----------------------
@app.route('/')
def home():
    return "✅ Flask Diabetes Prediction API is running! Use /predict or /batch-predict."


@app.route('/predict', methods=['POST'])
def predict():
    """Handle real-time prediction requests."""
    try:
        data = request.get_json()
        validate_input(data, REQUIRED_FEATURES)

        # Convert inputs to float for consistency
        input_data = np.array([data[feature] for feature in REQUIRED_FEATURES]).reshape(1, -1)

        # Prediction and probability
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1]

        record = {**data, 'Prediction': int(prediction[0]), 'Probability': round(float(probability), 3)}

        os.makedirs("data", exist_ok=True)
        file_exists = os.path.exists(REAL_TIME_PREDICTIONS_PATH)
        df = pd.DataFrame([record])
        df.to_csv(REAL_TIME_PREDICTIONS_PATH, mode='a', header=not file_exists, index=False)

        # Return prediction + confidence
        return jsonify({
            'prediction': int(prediction[0]),
            'probability_of_diabetes': round(float(probability), 3)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """Handle batch prediction from uploaded CSV file."""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400

        file = request.files['file']
        batch_data = pd.read_csv(file)

        # Keep only the required columns (ignore Outcome if present)
        batch_data = batch_data[[col for col in batch_data.columns if col in REQUIRED_FEATURES]]

        missing_features = [f for f in REQUIRED_FEATURES if f not in batch_data.columns]
        if missing_features:
            return jsonify({"error": f"Missing features in input data: {', '.join(missing_features)}"}), 400

        # Convert all inputs to float
        X = batch_data[REQUIRED_FEATURES].astype(float)

        # Predict
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        batch_data['Predictions'] = predictions
        batch_data['Probability'] = probabilities

        os.makedirs("data", exist_ok=True)
        batch_data.to_csv(BATCH_PREDICTIONS_PATH, index=False)

        return jsonify({"message": f"✅ Batch predictions saved to {BATCH_PREDICTIONS_PATH}"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ---------------------- RUN APP ----------------------
if __name__ == "__main__":
    app.run(debug=True)



