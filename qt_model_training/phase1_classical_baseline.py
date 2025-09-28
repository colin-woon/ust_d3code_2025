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
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import glob
from pathlib import Path
import joblib

# Import our caching module
from data_cache import DataCache

# Configuration
DATA_DIR = "data/fake_audio"
RESULTS_DIR = "results"
CACHE_DIR = "cache"
MODEL_PATH = os.path.join(RESULTS_DIR, "classical_model.pth")

def setup_directories():
    """Create necessary directories for results and cache."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

def extract_features_and_labels():
    """
    Extract features and labels from audio files with caching support.
    Uses DataCache to avoid reprocessing unchanged audio files.
    """
    # Initialize cache
    cache = DataCache(DATA_DIR, CACHE_DIR)
    
    # Show cache status
    cache.print_cache_status()
    
    def _extract_features_impl():
        """Internal function that performs the actual feature extraction."""
        print("🎵 Extracting features from audio files...")

        real_files = glob.glob(f"{DATA_DIR}/Original_audios/*.wav")
        fake_files = glob.glob(f"{DATA_DIR}/Fake_audios/*.wav")

        if not real_files and not fake_files:
            print(f"❌ Error: No .wav files found in data directories.")
            print(f"   Please check the contents of:")
            print(f"   - {os.path.abspath(os.path.join(DATA_DIR, 'Original_audios'))}")
            print(f"   - {os.path.abspath(os.path.join(DATA_DIR, 'Fake_audios'))}")
            exit(1)

        all_features = []
        all_labels = []

        print(f"Found {len(real_files)} real and {len(fake_files)} fake audio files")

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

        print(f"🎯 Total extracted features: {len(all_features)}")
        return all_features, all_labels
    
    # Use cache to get or extract features
    return cache.get_or_extract_features(_extract_features_impl)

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

    # Convert to PyTorch tensors
    X = torch.FloatTensor(X)

    le = LabelEncoder()
    y = le.fit_transform(labels)
    y = torch.FloatTensor(y)

    # Save preprocessors
    joblib.dump(scaler, os.path.join(RESULTS_DIR, 'scaler.pkl'))
    joblib.dump(le, os.path.join(RESULTS_DIR, 'label_encoder.pkl'))

    return X, y, scaler, le

class ClassicalCNN(nn.Module):
    def __init__(self, input_size):
        super(ClassicalCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3)
        self.pool2 = nn.MaxPool1d(2)

        # Calculate the flattened size after convolution layers
        # This is a rough calculation, will be adjusted dynamically
        conv_output_size = self._get_conv_output_size(input_size)

        self.fc1 = nn.Linear(conv_output_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()

    def _get_conv_output_size(self, input_size):
        # Simulate forward pass to get the correct size
        x = torch.zeros(1, 1, input_size)
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        return x.view(1, -1).size(1)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc2(x))
        return x

def create_classical_model(input_size):
    return ClassicalCNN(input_size)

def train_and_evaluate(X, y):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Further split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    # Reshape data for Conv1D (batch_size, channels, sequence_length)
    X_train = X_train.unsqueeze(1)  # Add channel dimension
    X_val = X_val.unsqueeze(1)
    X_test = X_test.unsqueeze(1)

    # Move to device
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    # Create model
    model = create_classical_model(X.shape[1])
    model.to(device)

    # Print model summary
    print(f"Model architecture:")
    print(model)

    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters())

    # Training loop
    epochs = 50
    batch_size = 32
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    print("\nTraining started...")
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            predicted = (outputs > 0.5).float()
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)

                val_loss += loss.item()
                predicted = (outputs > 0.5).float()
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

        # Calculate averages
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}] - '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')

    # Final evaluation on test set
    model.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        for batch_X, batch_y in test_loader:
            outputs = model(batch_X).squeeze()
            predicted = (outputs > 0.5).float()
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()

    test_acc = test_correct / test_total

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())

    # Save model
    torch.save(model.state_dict(), MODEL_PATH)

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
        'model_path': MODEL_PATH,
        'history': history
    }
    import json
    with open(os.path.join(RESULTS_DIR, 'classical_baseline.json'), 'w') as f:
        json.dump(results, f)

    print("✅ Done! Ready for Phase 2.")

if __name__ == "__main__":
    main()
