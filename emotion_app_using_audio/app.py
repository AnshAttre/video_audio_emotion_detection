# app.py

import os
import numpy as np
import librosa
import tensorflow as tf
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS # For handling Cross-Origin Resource Sharing
import pickle # For loading scaler and label encoder
import tempfile # For creating temporary files

# --- Configuration ---
app = Flask(__name__)
CORS(app) # Enable CORS for all routes (important for local development)

# Define paths to your saved model and preprocessing objects
MODEL_PATH = 'models/emotion_detection_model.h5'
SCALER_PATH = 'models/scaler.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder.pkl'

# --- Load Model and Preprocessing Objects ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    with open(LABEL_ENCODER_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
    print("Model, Scaler, and Label Encoder loaded successfully!")
except Exception as e:
    print(f"Error loading model or preprocessing objects: {e}")
    print("Please ensure 'models' directory exists and contains:")
    print(f"- {MODEL_PATH}")
    print(f"- {SCALER_PATH}")
    print(f"- {LABEL_ENCODER_PATH}")
    exit() # Exit if crucial components can't be loaded

# --- Feature Extraction Function (Reused from preprocessing) ---
# This function is designed to take a file path (or a file-like object directly by librosa)
def extract_features(file_path):
    # Load the audio file, forcing a target sampling rate (e.g., 22050 Hz)
    # This helps librosa handle problematic audio files more gracefully and ensures consistency.
    y, sr = librosa.load(file_path, sr=22050, res_type='kaiser_fast')

    features = []

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    features.append(np.mean(mfccs, axis=1))
    features.append(np.std(mfccs, axis=1))

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features.append(np.mean(chroma, axis=1))
    features.append(np.std(chroma, axis=1))

    # Mel Spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
    features.append(np.mean(mel_spectrogram_db, axis=1))
    features.append(np.std(mel_spectrogram_db, axis=1))

    return np.concatenate(features)

# --- Flask Routes ---

# Route for the main HTML page
@app.route('/')
def index():
    return render_template('index.html')

# Route to serve static files (like script.js, styles.css if you put them in a 'static' folder)
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

# Route for audio prediction
@app.route('/predict_emotion', methods=['POST'])
def predict_emotion():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Create a temporary file to save the uploaded audio
    # This is safer and cleaner than directly passing the FileStorage stream
    # as some librosa backends prefer a real file path.
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_audio:
        audio_file.save(tmp_audio.name)
        temp_file_path = tmp_audio.name

    try:
        # 1. Extract features
        features = extract_features(temp_file_path)
        # Reshape for scaler (needs 2D array: 1 sample, n_features)
        features_reshaped = features.reshape(1, -1)

        # 2. Scale features using the loaded scaler
        scaled_features = scaler.transform(features_reshaped)

        # 3. Predict emotion
        predictions = model.predict(scaled_features)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        predicted_emotion = label_encoder.inverse_transform([predicted_class_index])[0]

        # Get prediction probabilities for all classes
        emotion_probabilities = {
            label_encoder.classes_[i]: float(predictions[0][i])
            for i in range(len(label_encoder.classes_))
        }

        # Return the prediction
        return jsonify({
            'emotion': predicted_emotion,
            'probabilities': emotion_probabilities
        })

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': f'Error processing audio: {e}'}), 500
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000) # Changed host to '127.0.0.1'
