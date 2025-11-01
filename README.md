🩺 Diabetes Prediction API using Flask & Machine Learning
📖 Overview

This project is a Flask-based web API that predicts the likelihood of diabetes based on key medical parameters.
It uses the Pima Indians Diabetes Dataset and a Random Forest Classifier for model training and real-time prediction.

🚀 Features

✅ Train and save a machine learning model automatically (if not found)
✅ Make real-time predictions via a JSON API
✅ Handle batch predictions from uploaded CSV files
✅ Automatically logs all predictions into CSV files
✅ Provides probability of diabetes along with binary prediction

🧠 Tech Stack

Python 3.10+

Flask — for the web API

scikit-learn — for machine learning model

Pandas & NumPy — for data handling

Joblib — for model serialization

📦 Project Structure
diabetes-prediction-flask/
│
├── app.py                         # Main Flask app
├── model.pkl                      # Trained ML model (auto-created)
├── data/
│   ├── online_data.csv             # Dataset (auto-downloaded)
│   ├── real_time_predictions.csv   # Real-time prediction logs
│   └── batch_predictions.csv       # Batch prediction results
├── requirements.txt
└── README.md

⚙️ Installation & Setup
1️⃣ Clone the repository
git clone https://github.com/<your-username>/diabetes-prediction-flask.git
cd diabetes-prediction-flask

2️⃣ Create a virtual environment
python -m venv venv


Activate it:

Windows:

venv\Scripts\activate


Mac/Linux:

source venv/bin/activate

3️⃣ Install dependencies
pip install -r requirements.txt


If you don’t have requirements.txt yet, create one:

flask
pandas
scikit-learn
numpy
joblib

4️⃣ Run the Flask server
python app.py


Flask will start at:

http://127.0.0.1:5000

📡 API Endpoints
🔹 POST /predict

Make a single prediction with JSON input.

Example Request:

{
  "Pregnancies": 2,
  "Glucose": 120,
  "BloodPressure": 70,
  "SkinThickness": 25,
  "BMI": 32.5,
  "DiabetesPedigreeFunction": 0.372,
  "Age": 29
}


Response:

{
  "prediction": 0,
  "probability_of_diabetes": 0.37
}

🔹 POST /batch-predict

Upload a CSV file with multiple patient records.

Example (using cURL):

curl -X POST -F "file=@patients.csv" http://127.0.0.1:5000/batch-predict


Response:

{
  "message": "✅ Batch predictions saved to data/batch_predictions.csv"
}

📊 Model Details

Dataset: Pima Indians Diabetes Dataset

Algorithm: Random Forest Classifier

Accuracy: ~75–80% on test set

Target: Binary classification — 1 = Diabetic, 0 = Non-Diabetic

🛠️ Future Improvements

Add a simple React/HTML UI to make predictions visually

Deploy on Render / Railway / AWS / Hugging Face Spaces

Add model explainability using SHAP or LIME

💡 Author

👩‍💻 Nivedita Hirge
AI & ML Engineer | Passionate about Applied Machine Learning
📬 Feel free to connect on GitHub and contribute!
