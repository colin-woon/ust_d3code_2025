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
from sklearn.preprocessing import LabelEncoder, StandardScaler
import glob
from pathlib import Path
import joblib
import concurrent.futures
from tqdm import tqdm
from sklearn.utils import resample

# --- Configuration ---
DATA_DIR = "data/train"
RESULTS_DIR = "results"
CACHE_DIR = "cache"
MODEL_PATH = os.path.join(RESULTS_DIR, "classical_model.pth")
FEATURES_CACHE_PATH = os.path.join(CACHE_DIR, "features_and_labels.joblib")
MAX_FILES_PER_CLASS = 1000 # Limit the number of files for quicker testing

def setup_directories():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

def process_file(file_path):
    """Processes a single audio file to extract features and a label."""
    try:
        audio, sr = librosa.load(file_path, sr=16000, mono=True)
        # Use the efficient feature extraction on the loaded audio
        segments = segment_and_extract_features(audio, sr)
        label = 'Real' if 'Original' in file_path else 'Fake'
        
        # Each segment is a feature dictionary, the label applies to all of them
        file_labels = [label] * len(segments)
        return segments, file_labels
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return [], []

def get_and_split_filepaths(data_dir, test_size=0.2, val_size=0.2):
    """Gets all file paths and splits them into train, val, and test sets."""
    real_files = glob.glob(f"{data_dir}/real/*.wav")
    fake_files = glob.glob(f"{data_dir}/fake/*.wav")

    # Balance and limit the dataset
    min_files = min(len(real_files), len(fake_files), MAX_FILES_PER_CLASS)
    real_files = resample(real_files, n_samples=min_files, random_state=42)
    fake_files = resample(fake_files, n_samples=min_files, random_state=42)
    
    all_files = real_files + fake_files
    labels = ['Real'] * len(real_files) + ['Fake'] * len(fake_files)
    
    # Split files into train and temp (test) sets
    train_files, test_files, train_labels, test_labels = train_test_split(
        all_files, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    # Split temp (test) set into validation and test sets
    val_files, test_files, val_labels, test_labels = train_test_split(
        test_files, test_labels, test_size=0.5, random_state=42, stratify=test_labels
    )
    
    return (train_files, train_labels), (val_files, val_labels), (test_files, test_labels)

def extract_features_and_labels_from_files(files):
    """Extracts features and labels from a list of audio files."""
    all_features = []
    all_labels = []
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_file, files), total=len(files), desc="Processing audio files"))
        for file_features, file_labels in results:
            all_features.extend(file_features)
            all_labels.extend(file_labels)
    return all_features, all_labels

def features_to_dataframe(features):
    """Converts a list of feature dictionaries to a Pandas DataFrame."""
    df = pd.concat([
        pd.DataFrame([f['mfcc_mean'] for f in features]),
        pd.DataFrame([f['mfcc_std'] for f in features]),
        pd.DataFrame([f['chroma'] for f in features]),
        pd.DataFrame([[f['spectral_centroid'], f['spectral_bandwidth'],
                      f['rolloff'], f['zero_crossing_rate']] for f in features],
                     columns=['sc', 'sb', 'rolloff', 'zcr'])
    ], axis=1)
    df.columns = df.columns.astype(str)
    return df

def segment_and_extract_features(audio, sr=16000, frame_duration=2.0, step_duration=0.25):
    """
    Efficiently extracts features from audio by processing the whole file once,
    then segmenting the feature matrices. This runs on the CPU.
    """
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=audio)

    hop_length = 512
    frames_per_segment = int(round(frame_duration * sr / hop_length))
    frames_per_step = int(round(step_duration * sr / hop_length))

    features = []
    total_frames = mfccs.shape[1]

    for i in range(0, total_frames - frames_per_segment + 1, frames_per_step):
        mfccs_segment = mfccs[:, i:i+frames_per_segment]
        chroma_segment = chroma[:, i:i+frames_per_segment]
        sc_segment = spectral_centroid[:, i:i+frames_per_segment]
        sb_segment = spectral_bandwidth[:, i:i+frames_per_segment]
        rolloff_segment = rolloff[:, i:i+frames_per_segment]
        zcr_segment = zero_crossing_rate[:, i:i+frames_per_segment]

        feature_dict = {
            'mfcc_mean': np.mean(mfccs_segment, axis=1),
            'mfcc_std': np.std(mfccs_segment, axis=1),
            'chroma': np.mean(chroma_segment, axis=1),
            'spectral_centroid': np.mean(sc_segment),
            'spectral_bandwidth': np.mean(sb_segment),
            'rolloff': np.mean(rolloff_segment),
            'zero_crossing_rate': np.mean(zcr_segment)
        }
        features.append(feature_dict)

    return features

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

def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test):
    # Setup device for training, which can still be MPS
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Training on device: {device}")
    
    # Reshape data for Conv1D (batch_size, channels, sequence_length)
    X_train = X_train.unsqueeze(1)
    X_val = X_val.unsqueeze(1)
    X_test = X_test.unsqueeze(1)

    # Move to device
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    # Create model
    model = create_classical_model(X_train.shape[2])
    model.to(device)

    # Print model summary
    print(f"Model architecture:")
    print(model)

    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters())

    # Training loop
    epochs = 20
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

    # 1. Get and split file paths
    (train_files, _), (val_files, _), (test_files, _) = get_and_split_filepaths(DATA_DIR)

    # 2. Extract features for each set
    print("Extracting training features and labels...")
    train_features, train_labels = extract_features_and_labels_from_files(train_files)
    print("Extracting validation features and labels...")
    val_features, val_labels = extract_features_and_labels_from_files(val_files)
    print("Extracting test features and labels...")
    test_features, test_labels = extract_features_and_labels_from_files(test_files)

    # 3. Convert features to DataFrame
    X_train_df = features_to_dataframe(train_features)
    X_val_df = features_to_dataframe(val_features)
    X_test_df = features_to_dataframe(test_features)
    
    # 4. Fit scaler on training data ONLY and transform all sets
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df)
    X_val = scaler.transform(X_val_df)
    X_test = scaler.transform(X_test_df)
    
    # 5. Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(train_labels)
    y_val = le.transform(val_labels)
    y_test = le.transform(test_labels)

    # 6. Convert to PyTorch Tensors
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    X_val = torch.FloatTensor(X_val)
    y_val = torch.FloatTensor(y_val)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)
    
    # Save scaler and encoder
    joblib.dump(scaler, os.path.join(RESULTS_DIR, 'scaler.pkl'))
    joblib.dump(le, os.path.join(RESULTS_DIR, 'label_encoder.pkl'))
    
    # Train and evaluate
    model, accuracy, params, history = train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test)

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
