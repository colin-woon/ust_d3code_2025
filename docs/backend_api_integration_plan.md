# Backend API Integration Plan for Quantum-Hybrid Audio Classification

This document outlines the steps to create a backend API that serves the trained quantum-hybrid model for audio deepfake detection. The model is a PyTorch-based `.pth` file.

## 1. Project Setup & Dependencies

The backend will be a Python web server. FastAPI is recommended for its performance and ease of use.

### 1.1. Directory Structure

```
backend/
├── api/
│   ├── __init__.py
│   ├── main.py             # FastAPI app definition
│   ├── endpoints/
│   │   ├── __init__.py
│   │   └── prediction.py   # Prediction endpoint logic
│   └── services/
│       ├── __init__.py
│       └── inference.py      # Model loading and prediction logic
├── models/                   # Copy model artifacts here
│   ├── classical_model.pth
│   ├── quantum_hybrid_model.pth
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── core/
│   ├── __init__.py
│   └── model_def.py        # Python class definitions for the models
├── requirements.txt
└── .env
```

### 1.2. Dependencies

The following libraries are required for **Python 3.12**. A `requirements.txt` file should be created.

```
fastapi
uvicorn
torch
torchaudio
librosa
numpy
pandas
scikit-learn
joblib
pennylane
python-multipart  # For file uploads in FastAPI
```

## 2. Model Loading

The inference service will be responsible for loading the model and associated artifacts into memory when the application starts.

-   **Copy Artifacts**: The trained model (`quantum_hybrid_model.pth`), the classical base model (`classical_model.pth`), the scaler (`scaler.pkl`), and the label encoder (`label_encoder.pkl`) should be copied from the `qt_model_training/results/` directory to the `backend/models/` directory.
-   **Model Classes**: The Python class definitions for `ClassicalCNN` and `HybridModel` must be available in the backend. These should be placed in `backend/core/model_def.py`.
-   **Loading Logic**:
    1.  Instantiate the `HybridModel`.
    2.  Load the saved state dictionary (`quantum_hybrid_model.pth`) into the model instance.
    3.  Set the model to evaluation mode (`model.eval()`).
    4.  Load the `scaler.pkl` and `label_encoder.pkl` using `joblib`.

## 3. Preprocessing Pipeline

The preprocessing logic must exactly match the one used during training. This logic will be implemented in `backend/api/services/inference.py`.

For an incoming audio file:
1.  **Load Audio**: Use `librosa.load(audio_file, sr=16000, mono=True)`.
2.  **Segment Audio**: Divide the audio into 2-second segments with a 0.25-second step.
3.  **Feature Extraction**: For each segment, calculate the following features using `librosa`:
    -   MFCCs (13 coefficients, mean & std)
    -   Chroma STFT (mean)
    -   Spectral Centroid (mean)
    -   Spectral Bandwidth (mean)
    -   Spectral Rolloff (mean)
    -   Zero Crossing Rate (mean)
4.  **Combine and Scale**:
    -   Concatenate the features for each segment into a single NumPy array.
    -   Use the loaded `StandardScaler` from `scaler.pkl` to transform the feature array.
5.  **Convert to Tensor**:
    -   Convert the scaled feature array to a PyTorch `FloatTensor`.
    -   Add a channel dimension for the convolutional layer using `.unsqueeze(1)`.

## 4. API Endpoint

A single endpoint `/predict` will be created to handle audio classification.

-   **File**: `backend/api/endpoints/prediction.py`
-   **Method**: `POST`
-   **Input**: An audio file (e.g., `.wav`, `.mp3`). The endpoint should accept `UploadFile`.
-   **Output**: A JSON response with the prediction. Since an audio file is processed in segments, we can decide on an aggregation strategy. A simple majority vote across segments is a good starting point.

**Example Request:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@/path/to/your/audio.wav"
```

**Example Response:**
```json
{
  "filename": "audio.wav",
  "prediction": "Fake",
  "confidence": {
    "fake_percentage": 78.5,
    "real_percentage": 21.5
  },
  "segment_predictions": ["Fake", "Fake", "Real", "Fake", "Fake"]
}
```

## 5. Inference Logic

This is the core prediction function that ties together preprocessing and model execution.

1.  The endpoint receives the audio file.
2.  It calls the preprocessing pipeline to get a batch of feature tensors (one for each segment).
3.  The batch of tensors is passed to the loaded `HybridModel`.
4.  The model outputs a tensor of probabilities. A threshold of `0.5` is applied to get predictions for each segment.
5.  The `LabelEncoder` is used to map the numeric predictions back to string labels ("Real", "Fake").
6.  The final prediction is determined by majority vote. Confidence scores can be calculated based on the proportion of segment predictions.
7.  The results are formatted into the JSON response.
