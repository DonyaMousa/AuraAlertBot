# realtime_predict.py → REAL-TIME PREDICT + PUSH TO FIREBASE 🚀

import joblib
import numpy as np
import pandas as pd
import firebase_admin
from firebase_admin import credentials, db
import datetime
import time

# -------------------------------
# INIT FIREBASE
# -------------------------------

cred = credentials.Certificate('./firebase-adminsdk.json')
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://auraalert-e2980.firebaseio.com'
})
print("✅ Firebase initialized.")

# -------------------------------
# LOAD TRAINED MODEL + SCALER
# -------------------------------

clf = joblib.load('cloudrun/auraalert_rf_model.pkl')
print("✅ Loaded model: auraalert_rf_model.pkl")

scaler = joblib.load('cloudrun/auraalert_scaler.pkl')
print("✅ Loaded scaler: auraalert_scaler.pkl")

# -------------------------------
# LOAD LABELED DATASET (FOR TEST)
# -------------------------------

df = pd.read_csv('./output/final_dataset_auraalert_labeled.csv')

# Drop non-feature columns
X = df.drop(columns=['label', 'subject', 'session', 'window_start'])

# -------------------------------
# SIMULATE REAL-TIME LOOP
# -------------------------------

# Simulate streaming / live predictions!
for i in range(-10, 0):  # Example: last 10 windows
    latest_row = X.iloc[i]
    example_features = scaler.transform([latest_row.values])

    # Predict
    prediction = clf.predict(example_features)[0]
    proba = clf.predict_proba(example_features)[0][1]  # Probability of class 1 (pre-ictal)

    print(f"\n--- Real-time prediction for window {i}: ---")
    print(f"Prediction: {prediction} (1 = pre-ictal, 0 = normal)")
    print(f"Probability of pre-ictal (seizure in 1 hour): {proba:.2f}")

    # Prepare result
    result = {
        'prediction': int(prediction),
        'probability': round(float(proba), 4),
        'timestamp': datetime.datetime.utcnow().isoformat()
    }

    # PUSH TO FIREBASE → under uid_67890
    ref = db.reference('predictions/uid_67890')
    ref.set(result)
    print("✅ Pushed to Firebase:", result)

    # Simulate real-time delay
    time.sleep(3)  # Wait 3 seconds between each simulated window
