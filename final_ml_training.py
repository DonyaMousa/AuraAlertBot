import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------------------
# LOAD DATA
# -------------------------------

df = pd.read_csv('./output/final_dataset_auraalert_labeled.csv')

X = df.drop(columns=['label', 'subject', 'session', 'window_start'])
y = df['label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, 'cloudrun/auraalert_scaler.pkl')

# -------------------------------
# SPLIT DATA
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# BUILD MODEL (FUNCTIONAL API → best for TFLite!)
# -------------------------------

inputs = tf.keras.Input(shape=(X_train.shape[1],))
x = tf.keras.layers.Dense(32, activation='relu')(inputs)
x = tf.keras.layers.Dense(16, activation='relu')(x)
outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# -------------------------------
# TRAIN MODEL
# -------------------------------

model.fit(X_train, y_train, epochs=30, batch_size=16, validation_split=0.2)

# -------------------------------
# EVALUATE MODEL
# -------------------------------

loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Keras model accuracy: {acc:.2f}")

# -------------------------------
# EXPORT FOR TFLite
# -------------------------------

# 🚀 Best: Functional API + model.export()
model.export('./output/auraalert_tf_model')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_saved_model('./output/auraalert_tf_model')
tflite_model = converter.convert()

with open('./output/auraalert_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ TFLite model saved to: ./output/auraalert_model.tflite")
