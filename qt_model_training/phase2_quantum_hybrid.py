#!/usr/bin/env python3
"""
Phase 2: Train Quantum-Hybrid Model
====================================

This script:
1. Extracts features from audio files (Real/Fake)
2. Preprocesses the data (scaling, one-hot encoding)
3. Loads the classical baseline model
4. Creates a hybrid model by replacing the dense layers with a smaller dense + quantum circuit
5. Trains the hybrid model on the dataset
6. Saves the model and results

Usage: python phase2_quantum_hybrid.py
"""

import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import glob
from pathlib import Path
import joblib
import json
import pennylane as qml

# Import the ClassicalCNN class from the Phase 1 script
from phase1_classical_baseline import ClassicalCNN

# Import our caching module
from data_cache import DataCache

# Configuration
DATA_DIR = "data/fake_audio"
RESULTS_DIR = "results"
CACHE_DIR = "cache"
CLASSICAL_MODEL_PATH = os.path.join(RESULTS_DIR, "classical_model.pth")
HYBRID_MODEL_PATH = os.path.join(RESULTS_DIR, "quantum_hybrid_model.pth")
N_QUBITS = 4
N_LAYERS = 3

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

        real_files_path = os.path.join(DATA_DIR, "Original_audios")
        fake_files_path = os.path.join(DATA_DIR, "Fake_audios")

        if not os.path.exists(real_files_path) or not os.path.exists(fake_files_path):
            print(f"❌ Error: Data directories not found.")
            print(f"   Please make sure the following directories exist:")
            print(f"   - {os.path.abspath(real_files_path)}")
            print(f"   - {os.path.abspath(fake_files_path)}")
            print("   Please download the dataset and place it in the correct location.")
            exit(1) # Exit the script if data is not found

        real_files = glob.glob(os.path.join(real_files_path, "*.wav"))
        fake_files = glob.glob(os.path.join(fake_files_path, "*.wav"))

        if not real_files and not fake_files:
            print(f"❌ Error: No .wav files found in data directories.")
            print(f"   Please check the contents of:")
            print(f"   - {os.path.abspath(real_files_path)}")
            print(f"   - {os.path.abspath(fake_files_path)}")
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

        if not all_features:
            print("❌ Error: No features were extracted. The dataset might be empty or corrupted.")
            exit(1)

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

    # Use the scaler from Phase 1, don't fit it again
    scaler = joblib.load(os.path.join(RESULTS_DIR, 'scaler.pkl'))
    X = scaler.transform(df)

    # Convert to PyTorch tensors
    X = torch.FloatTensor(X)

    le = joblib.load(os.path.join(RESULTS_DIR, 'label_encoder.pkl'))
    y = le.transform(labels)
    y = torch.FloatTensor(y)

    return X, y, scaler, le

# ----------------- Quantum and Hybrid Model Definitions -----------------

# Define the quantum device
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def quantum_circuit(inputs, weights):
    """The quantum circuit that will be used as a layer."""
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))


class HybridModel(nn.Module):
    """
    A hybrid classical-quantum model.
    """
    def __init__(self, classical_model_path, input_size, n_qubits, n_layers):
        super(HybridModel, self).__init__()

        # Load the pre-trained classical model
        classical_model = ClassicalCNN(input_size)
        classical_model.load_state_dict(torch.load(classical_model_path))

        # Create the feature extractor from the classical model (conv layers)
        self.feature_extractor = nn.Sequential(
            classical_model.conv1,
            classical_model.relu,
            classical_model.pool1,
            classical_model.conv2,
            classical_model.relu,
            classical_model.pool2
        )
        self.feature_extractor.eval() # Set to evaluation mode

        # Determine the output size of the feature extractor
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, input_size)
            flattened_size = self.feature_extractor(dummy_input).view(1, -1).size(1)

        # A classical layer to connect the feature extractor to the quantum layer
        self.pre_quantum_dense = nn.Linear(flattened_size, n_qubits)
        self.relu = nn.ReLU()

        # The quantum layer
        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.quantum_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

    def forward(self, x):
        # Pass through the classical feature extractor
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)  # Flatten

        # Pass through the connecting dense layer
        x = self.pre_quantum_dense(x)
        x = self.relu(x)

        # Pass through the quantum layer
        # The output of TorchLayer is the expectation value, which is between -1 and 1.
        # We'll scale it to be between 0 and 1 to act like a probability.
        x = self.quantum_layer(x)
        x = (x + 1) / 2
        return x

def create_hybrid_model(input_shape):
    return HybridModel(CLASSICAL_MODEL_PATH, input_shape[0], N_QUBITS, N_LAYERS)

def train_and_evaluate(X, y):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    # Reshape data for Conv1D
    X_train = X_train.unsqueeze(1)
    X_val = X_val.unsqueeze(1)
    X_test = X_test.unsqueeze(1)

    # Move to device
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    # Create model
    model = create_hybrid_model((X.shape[1], 1))
    model.to(device)

    print("Model architecture:")
    print(model)

    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = 20
    batch_size = 32
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    print("\nTraining started...")
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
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

        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                predicted = (outputs > 0.5).float()
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')

    # Final evaluation
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X).squeeze()
            predicted = (outputs > 0.5).float()
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()

    test_acc = test_correct / test_total

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    torch.save(model.state_dict(), HYBRID_MODEL_PATH)

    return model, test_acc, total_params, history

def main():
    setup_directories()

    features, labels = extract_features_and_labels()
    X, y, scaler, le = prepare_data(features, labels)

    print("Final X shape:", X.shape)  # Should be (N, 42, 1)
    print("Final y shape:", y.shape)

    model, accuracy, params, history = train_and_evaluate(X, y)

    print("\n🎯 Quantum-Hybrid Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Total Parameters: {params:,}")

    # Save results
    results = {
        'accuracy': accuracy,
        'parameters': params,
        'model_path': HYBRID_MODEL_PATH,
        'history': history
    }
    with open(os.path.join(RESULTS_DIR, 'quantum_hybrid.json'), 'w') as f:
        json.dump(results, f)

    print("✅ Done! Ready for validation and comparison.")

if __name__ == "__main__":
    main()
