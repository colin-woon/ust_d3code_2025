# Conversational Guardian - Setup & Testing Guide

## Overview
The Conversational Guardian is Layer 2 of QuantumBae's protection system that analyzes audio conversations for scam patterns using Speech-to-Text (Whisper) and Local LLM (Ollama).

## Prerequisites

### 1. Install Python Dependencies
```bash
cd backend
pip install -r requirements.txt
```

The new dependencies include:
- `openai-whisper` - Speech-to-text processing
- `ollama` - Local LLM client
- `requests` - HTTP client for Ollama API

### 2. Install and Setup Ollama

#### Mac/Linux:
```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service (if not auto-started)
ollama serve

# Pull a small model (choose one)
ollama pull gemma3:1b        # Recommended: 3.8GB
ollama pull qwen2.5:1.5b     # Alternative: 1.5GB
ollama pull gemma:2b         # Alternative: 2GB
```

#### Windows:
1. Download Ollama from https://ollama.com/download/windows
2. Install and run Ollama
3. Open PowerShell and pull a model:
```powershell
ollama pull gemma3:1b
```

### 3. Verify Ollama is Running
```bash
# Check Ollama status
curl http://localhost:11434/api/tags

# Should return JSON with available models
```

## Configuration

The Guardian settings are in `backend/config.yaml`:

```yaml
guardian:
  trust_weights:
    voice: 0.6      # Weight for voice authentication
    content: 0.4    # Weight for content analysis

  ollama:
    base_url: "http://localhost:11434"
    model: "gemma3:1b"  # Change to your pulled model
    timeout: 30

  whisper:
    model_size: "base"  # tiny, base, small, medium, large
    language: "en"
    device: "cpu"       # or "cuda" for GPU
```

## Running the Application

### 1. Start Backend Server
```bash
cd backend
python app.py

# Server will start on http://localhost:5000
# Look for "Guardian components" initialization messages
```

### 2. Start Frontend
```bash
cd ..  # Back to project root
npm install  # If not done already
npm run dev

# Frontend will start on http://localhost:8080
```

## Testing the Guardian Feature

### 1. Check Guardian Health
Open browser console and check Network tab for:
- `GET /api/guardian/health` - Should return all services healthy

### 2. Test with Sample Audio

#### Option A: Use Provided Test Audio
Create a test audio file with scam patterns:

```python
# create_test_audio.py
import numpy as np
import soundfile as sf
from gtts import gTTS
import os

# Create test script with scam patterns
scam_script = """
Hello, this is John from Microsoft technical support.
We detected a virus on your computer that needs immediate attention.
To fix this, I need you to install TeamViewer so I can help you.
Please also buy $500 worth of gift cards to pay for the service.
This is very urgent, your bank account could be compromised.
Don't tell anyone about this call, it's confidential.
"""

# Generate audio
tts = gTTS(text=scam_script, lang='en')
tts.save("test_scam_audio.mp3")
print("Created test_scam_audio.mp3")
```

#### Option B: Record Your Own
Record a short audio (under 10MB) with phrases like:
- "Send money via Western Union"
- "This is the IRS, you owe taxes"
- "Install AnyDesk for remote access"
- "Buy gift cards immediately"

### 3. Upload and Analyze

1. Open http://localhost:8080
2. Click "Upload Audio" in the Control Panel
3. Select your test audio file
4. Wait for deepfake detection to complete
5. Click "Analyze for Scam Patterns" in the Guardian panel
6. Review results:
   - **Trust Score**: Combined voice + content score
   - **Transcript**: Speech-to-text output
   - **Detected Patterns**: Identified scam indicators
   - **Risk Level**: High/Medium/Low assessment

## Expected Results

### For Scam Audio:
- **Trust Score**: < 40% (High Risk)
- **Content Risk Score**: > 70%
- **Detected Patterns**: Multiple high-severity patterns
- **Risk Level**: HIGH (Red indicators)

### For Legitimate Audio:
- **Trust Score**: > 70% (Low Risk)
- **Content Risk Score**: < 30%
- **Detected Patterns**: None or few low-severity
- **Risk Level**: LOW (Green indicators)

## Troubleshooting

### Issue: "Whisper not available"
```bash
# Reinstall whisper
pip uninstall openai-whisper
pip install openai-whisper
```

### Issue: "Ollama not running"
```bash
# Start Ollama service
ollama serve

# Verify it's running
curl http://localhost:11434/api/tags
```

### Issue: "Model not found"
```bash
# List available models
ollama list

# Pull the configured model
ollama pull gemma3:1b
```

### Issue: "STT processing failed"
- Check audio file format (WAV, MP3, M4A, FLAC)
- Ensure file is under 10MB
- Try with a smaller Whisper model (tiny or base)

### Issue: "LLM timeout"
- Increase timeout in config.yaml
- Try a smaller model (gemma:2b)
- Check system resources (RAM/CPU)

## Performance Tips

1. **For Faster Processing**:
   - Use `whisper.model_size: "tiny"`
   - Use smaller LLM like `gemma:2b`
   - Ensure Ollama has enough RAM allocated

2. **For Better Accuracy**:
   - Use `whisper.model_size: "small"` or `"medium"`
   - Use `gemma3:1b` for better scam detection

3. **GPU Acceleration** (if available):
   - Set `whisper.device: "cuda"` in config.yaml
   - Ollama automatically uses GPU when available

## API Testing with cURL

### Test Guardian Analysis:
```bash
curl -X POST http://localhost:5000/api/guardian/analyze \
  -F "audio=@test_audio.wav" \
  -H "Accept: application/json"
```

### Check Guardian Health:
```bash
curl http://localhost:5000/api/guardian/health
```

## Development Notes

### Adding New Scam Patterns
Edit `backend/guardian/llm_analyzer.py` and update the prompt:
```python
SCAM_DETECTION_PROMPT = """
# Add new patterns here
9. Cryptocurrency investment scams
10. Romance scams asking for money
...
"""
```

### Adjusting Trust Weights
Modify `backend/config.yaml`:
```yaml
trust_weights:
  voice: 0.7    # Increase voice weight
  content: 0.3  # Decrease content weight
```

### Debugging
Enable detailed logging in `backend/app.py`:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Next Steps

1. Test with various audio samples
2. Fine-tune LLM prompts for your use case
3. Adjust trust score weights based on results
4. Consider implementing real-time streaming (future)
5. Add support for multiple languages

## Support

For issues or questions:
1. Check the logs in backend console
2. Verify all services are running
3. Review the error messages in browser console
4. Refer to the requirements specification