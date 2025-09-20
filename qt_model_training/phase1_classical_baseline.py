#!/usr/bin/env python3
"""
Simplified Phase 1: Train Simple Classical CNN Baseline
=======================================================

This script:
1. Extracts features from audio files (Real/Fake)
2. Preprocesses the data (scaling, one-hot encoding)
3. Creates a simple CNN model
4. Trains the model on the Fake Audio dataset
5. Saves the model and results

Usage: python phase1_classical_baseline.py
"""

import os
import numpy as np
import pandas as pd
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import glob
from pathlib import Path
import joblib

# Configuration
DATA_DIR = "data/fake_audio"
RESULTS_DIR = "results"
MODEL_PATH = os.path.join(RESULTS_DIR, "classical_model.h5")

def setup_directories():
    os.makedirs(RESULTS_DIR, exist_ok=True)

def extract_features_and_labels():
    print("🎵 Extracting features from audio files...")

    real_files = glob.glob(f"{DATA_DIR}/Original_audios/*.wav")
    fake_files = glob.glob(f"{DATA_DIR}/Fake_audios/*.wav")

    all_features = []
    all_labels = []

    for file_path in real_files + fake_files:
        try:
            audio, sr = librosa.load(file_path, sr=16000, mono=True)
            segments = segment_and_extract_features(audio, sr)

            label = 'Real' if 'Original' in file_path else 'Fake'
            for seg in segments:
                all_features.append(seg)
                all_labels.append(label)

            print(f"✅ Processed: {Path(file_path).name} ({label})")
        except Exception as e:
            print(f"❌ Error processing {file_path}: {e}")

    return all_features, all_labels

def segment_and_extract_features(audio, sr=16000):
    segment_samples = int(2.0 * sr)
    step_samples = int(0.25 * sr)
    segments = [audio[i:i+segment_samples] for i in range(0, len(audio) - segment_samples + 1, step_samples)]
    features = []

    for segment in segments:
        if len(segment) < segment_samples:
            continue

        mfccs = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=segment, sr=sr)
        spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=segment, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y=segment)

        feature_dict = {
            'mfcc_mean': np.mean(mfccs, axis=1),
            'mfcc_std': np.std(mfccs, axis=1),
            'chroma': np.mean(chroma, axis=1),
            'spectral_centroid': np.mean(spectral_centroid),
            'spectral_bandwidth': np.mean(spectral_bandwidth),
            'rolloff': np.mean(rolloff),
            'zero_crossing_rate': np.mean(zero_crossing_rate)
        }
        features.append(feature_dict)

    return features

def prepare_data(features, labels):
    print("🔄 Preparing data...")

    df = pd.concat([
        pd.DataFrame([f['mfcc_mean'] for f in features]),
        pd.DataFrame([f['mfcc_std'] for f in features]),
        pd.DataFrame([f['chroma'] for f in features]),
        pd.DataFrame([[f['spectral_centroid'], f['spectral_bandwidth'],
                      f['rolloff'], f['zero_crossing_rate']] for f in features])
    ], axis=1)

    scaler = StandardScaler()
    X = scaler.fit_transform(df)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    # Save preprocessors
    joblib.dump(scaler, os.path.join(RESULTS_DIR, 'scaler.pkl'))
    joblib.dump(le, os.path.join(RESULTS_DIR, 'label_encoder.pkl'))

    return X, y, scaler, le

def create_classical_model(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation='sigmoid')  # Binary output
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = create_classical_model((X.shape[1], 1))
    model.summary()

    history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)

    # Parameter count
    total_params = model.count_params()

    model.save(MODEL_PATH)

    return model, test_acc, total_params, history

def main():
    setup_directories()

    features, labels = extract_features_and_labels()
    X, y, scaler, le = prepare_data(features, labels)

    model, accuracy, params, history = train_and_evaluate(X, y)

    print("\n🎯 Classical Baseline Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Total Parameters: {params:,}")

    # Save results
    results = {
        'accuracy': accuracy,
        'parameters': params,
        'model_path': MODEL_PATH
    }
    import json
    with open(os.path.join(RESULTS_DIR, 'classical_baseline.json'), 'w') as f:
        json.dump(results, f)

    print("✅ Done! Ready for quantum hybrid comparison.")

if __name__ == "__main__":
    main()
