# 🧠 PyTorch Model Integration Guide

**Super Simple Setup for 24-Hour Hackathon**

## 🚀 Quick Start (5 Minutes)

### 1. Run the Setup Script
```bash
./setup_backend.sh
```

### 2. Add Your Models
```bash
# Copy your teammate's .pt files
cp /path/to/your/classical_model.pt backend/models/
cp /path/to/your/quantum_model.pt backend/models/
```

### 3. Update Config (Optional)
Edit `backend/config.yaml` if your model files have different names:
```yaml
models:
  classical:
    path: "models/your_classical_model.pt"  # ← Update this
  quantum:
    path: "models/your_quantum_model.pt"    # ← Update this
```

### 4. Start Backend
```bash
cd backend
source venv/bin/activate
python app.py
```

### 5. Start Frontend
```bash
# In another terminal
npm run dev
```

**That's it! 🎉**

---

## 🔧 For Your Teammate (Model Training)

### Model Export Requirements:
```python
# Save your trained model
torch.save(model.state_dict(), "classical_model.pt")
torch.save(quantum_model.state_dict(), "quantum_model.pt")

# OR save the entire model
torch.save(model, "classical_model.pt")
```

### Expected Input/Output:
```python
# Your model should accept:
# - Audio features (numpy array or torch tensor)
# - Shape: (time_steps, features) or (batch, time_steps, features)

# Your model should return:
# - Confidence score (0-1)
# - Or raw logits that can be converted to confidence
```

---

## 🎯 Integration Points

### Where to Add Your Model Logic:

**File:** `backend/app.py`
**Function:** `ModelWrapper.predict()`
**Lines:** ~60-80

```python
def predict(self, audio_features):
    if not self.is_loaded:
        return mock_prediction()

    try:
        with torch.no_grad():
            # 👇 ADD YOUR MODEL LOGIC HERE 👇

            # Example:
            input_tensor = torch.tensor(audio_features).float()
            output = self.model(input_tensor)

            # Convert to confidence (0-100)
            if output.dim() > 1:
                confidence = torch.softmax(output, dim=1)[0][1].item()
            else:
                confidence = torch.sigmoid(output).item()

            prediction = "REAL" if confidence > 0.5 else "FAKE"

            # 👆 END OF YOUR MODEL LOGIC 👆

            return {
                'confidence': round(confidence * 100),
                'prediction': prediction,
                'mock': False
            }
    except Exception as e:
        return fallback_prediction()
```

### Audio Preprocessing:

**File:** `backend/app.py`
**Function:** `preprocess_audio()`
**Lines:** ~40-60

```python
def preprocess_audio(audio_path):
    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000, duration=30)

    # 👇 ADD YOUR PREPROCESSING HERE 👇

    # Examples:
    # mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    # mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr)
    # spectral_features = librosa.feature.spectral_centroid(y=audio, sr=sr)

    # Return features in the format your model expects
    return processed_features
```

---

## 🐛 Troubleshooting

### Backend Not Starting?
```bash
cd backend
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Models Not Loading?
- Check file paths in `config.yaml`
- Ensure `.pt` files exist in `backend/models/`
- Check console output for error messages

### Frontend Not Connecting?
- Ensure backend is running on `http://localhost:5000`
- Check browser console for CORS errors
- Try the health check: `curl http://localhost:5000/`

### Demo Mode?
If you see "(demo)" in the predictions, it means:
- Model files not found, OR
- Model loading failed, OR
- Backend not running

This is **totally fine** for development and demos!

---

## 📊 API Endpoints

### Health Check
```bash
curl http://localhost:5000/
```

### Single Model
```bash
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/classical
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/quantum
```

### Both Models
```bash
curl -X POST -F "audio=@test.wav" http://localhost:5000/predict/both
```

### Model Status
```bash
curl http://localhost:5000/models
```

---

## 🎨 Frontend Features

✅ **Automatic backend detection**
✅ **File upload with validation**
✅ **Demo mode when backend unavailable**
✅ **Real-time processing indicators**
✅ **Error handling and user feedback**
✅ **Processing time display**
✅ **Mock vs real prediction indicators**

---

## 📁 File Structure

```
├── backend/
│   ├── app.py              # Main Flask server
│   ├── config.yaml         # Model configuration
│   ├── requirements.txt    # Python dependencies
│   ├── models/            # Put your .pt files here
│   └── venv/              # Python virtual environment
├── src/
│   ├── services/
│   │   └── apiClient.ts   # Backend communication
│   ├── hooks/
│   │   └── useModel.ts    # Model state management
│   └── components/        # Updated UI components
└── setup_backend.sh       # One-click setup script
```

---

## 🏆 Hackathon Tips

1. **Start with demo mode** - Your UI works immediately
2. **Add models incrementally** - One at a time
3. **Test with real audio files** - Upload WAV/MP3 files
4. **Monitor the console** - Both frontend and backend logs
5. **Use the health endpoint** - Quick backend verification

---

## 🚨 Last-Minute Integration

If you get the models 1 hour before demo:

1. **Copy .pt files to `backend/models/`**
2. **Update paths in `config.yaml`**
3. **Restart backend: `python app.py`**
4. **Test with one audio file**

The frontend will automatically switch from demo to real predictions! 🎉
