# app.py → AuraAlert Cloud API 🚀 WITH Firebase push

from flask import Flask, request, jsonify
import joblib
import numpy as np
import firebase_admin
from firebase_admin import credentials, db
import datetime

# Load model
model = joblib.load('./auraalert_rf_model.pkl')
print("✅ AuraAlert model loaded.")

# (Optional) If you used scaler:
# scaler = joblib.load('./auraalert_scaler.pkl')
# print("✅ Scaler loaded.")

# Init Firebase
cred = credentials.Certificate('./firebase-adminsdk.json')
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://auraalert-e2980.firebaseio.com'  # your project
})
print("✅ Firebase initialized.")

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return jsonify({'message': 'AuraAlert API is running 🚀'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = data['features']  # List of floats → SAME ORDER as training!

        if not features or not isinstance(features, list):
            return jsonify({'error': 'Invalid input: expected list of features.'}), 400

        features_array = np.array(features).reshape(1, -1)

        # If using scaler:
        # features_array = scaler.transform(features_array)

        pred = model.predict(features_array)[0]
        proba = model.predict_proba(features_array)[0][1]

        # Prepare result
        result = {
            'prediction': int(pred),  # 0 = normal, 1 = pre-ictal
            'probability': round(float(proba), 4),
            'timestamp': datetime.datetime.utcnow().isoformat()
        }

        # PUSH TO FIREBASE under uid_67890 (example UID)
        ref = db.reference('predictions/uid_67890')
        ref.set(result)
        print("✅ Prediction pushed to Firebase:", result)

        return jsonify(result)

    except Exception as e:
        print("❌ Error in /predict:", e)
        return jsonify({'error': str(e)}), 500

# For local test run:
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
