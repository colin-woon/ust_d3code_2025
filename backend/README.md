# QuantumBaes Backend API

Simple Flask backend for deepfake audio detection using PyTorch models.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Configure Your Models
Edit `config.yaml` and update the model paths:
```yaml
models:
  classical:
    path: "models/your_classical_model.pt"  # ← Change this
  quantum:
    path: "models/your_quantum_model.pt"    # ← Change this
```

### 3. Add Your Model Files
```bash
mkdir models
# Copy your .pt files to the models/ directory
cp /path/to/your/classical_model.pt models/
cp /path/to/your/quantum_model.pt models/
```

### 4. Run the Server
```bash
python app.py
```

The API will start on `http://localhost:5000`

## 📡 API Endpoints

### Health Check
```bash
curl http://localhost:5000/
```

### Single Model Prediction
```bash
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/classical
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/quantum
```

### Both Models (Comparison)
```bash
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/both
```

### List Models
```bash
curl http://localhost:5000/models
```

## 🔧 Configuration

All configuration is in `config.yaml`:

```yaml
models:
  classical:
    path: "models/classical_model.pt"  # Your classical model path
    name: "Shallow CNN / Logistic"     # Display name
    params: "1.2K"                     # Parameter count
    size: "0.8 MB"                     # Model size

  quantum:
    path: "models/quantum_model.pt"    # Your quantum model path
    name: "Variational Quantum Classifier"
    params: "420 (effective)"
    size: "0.25 MB (pruned)"

server:
  host: "0.0.0.0"
  port: 5000
  debug: true

audio:
  max_duration: 30      # Maximum audio length (seconds)
  sample_rate: 16000    # Target sample rate
```

## 🧠 Adding Your Model Logic

In `app.py`, find the `predict()` method in the `ModelWrapper` class:

```python
def predict(self, audio_features):
    if not self.is_loaded:
        # Mock prediction code here...

    try:
        with torch.no_grad():
            # TODO: Replace this with your actual model inference
            # This is where your teammate's model logic goes

            # Example:
            # input_tensor = torch.tensor(audio_features).float()
            # output = self.model(input_tensor)
            # confidence = torch.softmax(output, dim=1)[0][1].item()
            # prediction = "REAL" if confidence > 0.5 else "FAKE"

            return {
                'confidence': round(confidence * 100),
                'prediction': prediction,
                'mock': False
            }
    except Exception as e:
        # Error handling...
```

## 🎵 Audio Preprocessing

Update the `preprocess_audio()` function to match your model's input format:

```python
def preprocess_audio(audio_path):
    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000, duration=30)

    # Add your preprocessing here:
    # - Extract MFCC features
    # - Convert to mel-spectrogram
    # - Apply normalization
    # - Reshape for your model

    return processed_features
```

## 🐛 Troubleshooting

### Models Not Loading
- Check file paths in `config.yaml`
- Ensure `.pt` files exist in the `models/` directory
- Check console output for error messages

### Audio Processing Errors
- Supported formats: WAV, MP3, M4A, FLAC
- Maximum duration: 30 seconds (configurable)
- Files are temporarily saved to `/tmp/`

### CORS Issues
- The server includes CORS headers for frontend development
- For production, configure CORS properly

## 📊 Mock Mode

If model files aren't found, the API automatically switches to "mock mode" and returns random predictions. This is perfect for:
- Testing the API before models are ready
- Demo purposes
- Development without actual model files

Mock responses include `"mock": true` in the JSON response.
