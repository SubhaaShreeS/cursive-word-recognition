
import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K

# === Config ===
IMG_WIDTH = 128
IMG_HEIGHT = 32
CHARACTERS = "abcdefghijklmnopqrstuvwxyz"  # same as training
MODEL_PATH = "phase3_word_model.keras"  # trained model path

app = Flask(__name__)

# === Build base CRNN model (same as training) ===
def build_crnn_base(img_w=IMG_WIDTH, img_h=IMG_HEIGHT, n_classes=len(CHARACTERS) + 1):
    input_data = layers.Input(name='input_data', shape=(img_h, img_w, 1), dtype='float32')
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(input_data)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    conv_shape = tf.keras.backend.int_shape(x)
    time_steps = conv_shape[2]
    x = layers.Reshape(target_shape=(time_steps, conv_shape[1] * conv_shape[3]))(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)

    y_pred = layers.Dense(n_classes, activation='softmax', name='softmax')(x)
    model = models.Model(inputs=input_data, outputs=y_pred)
    return model

# === Preprocess function ===
def preprocess_image(file_stream):
    file_bytes = np.frombuffer(file_stream.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image data")
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # add channel
    return img

# === Decode CTC output ===
def decode_prediction(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    decoded, _ = K.ctc_decode(pred, input_length=input_len, greedy=True)
    decoded = decoded[0].numpy()
    results = []
    for seq in decoded:
        text = ''.join([CHARACTERS[c] for c in seq if c != -1])
        results.append(text)
    return results

# === Load model once on startup ===
print("[INFO] Loading CRNN model...")
model = build_crnn_base()
model.load_weights(MODEL_PATH, skip_mismatch=True)
print("[INFO] Model loaded.")

# === Prediction endpoint ===
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        img = preprocess_image(request.files["image"])
        pred = model.predict(np.expand_dims(img, axis=0))
        decoded_text = decode_prediction(pred)[0]
        return jsonify({"prediction": decoded_text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9011, debug=False)
