# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

QuantumBaes is a quantum-hybrid AI application for deepfake audio detection with a two-layer protection system:

1. **Layer 1 - Deepfake Detection**: Quantum-hybrid AI models for detecting synthesized audio
2. **Layer 2 - Conversational Guardian**: Speech-to-text and LLM analysis for scam pattern detection

The project consists of four main components:

1. **Frontend**: React + TypeScript application with ShadCN UI components
2. **Backend**: Flask API serving PyTorch/PennyLane models and Guardian services
3. **Model Training**: Python scripts for training classical CNN and quantum-hybrid models
4. **Guardian System**: Whisper STT + Ollama LLM for conversational analysis

## Architecture

### Key Components

- **Frontend (/)**: React app providing UI for audio upload, model comparison, and visualization
  - Uses React Query for API calls and state management
  - Recharts for data visualization
  - ShadCN UI for consistent component styling
  - GSAP for enhanced animations

- **Backend (/backend)**: Flask server handling model inference and Guardian services
  - Loads PyTorch models from `backend/models/`
  - Processes audio using librosa for deepfake detection
  - Guardian components for STT (Whisper) and LLM analysis (Ollama)
  - Configuration managed via `backend/config.yaml`
  - Returns predictions with timing metrics

- **Training (/qt_model_training)**: Model development scripts
  - `phase1_classical_baseline.py`: Trains classical CNN
  - `phase2_quantum_hybrid.py`: Trains quantum-hybrid model with PennyLane
  - Outputs models to `qt_model_training/results/`

- **Guardian System (/backend/guardian)**: Layer 2 protection components
  - `stt_processor.py`: Whisper-based speech-to-text processing
  - `llm_analyzer.py`: Ollama LLM for scam pattern detection
  - `trust_calculator.py`: Combines voice authenticity and content analysis scores

### Model Integration Flow
1. Models are trained in `qt_model_training/` and saved to `qt_model_training/results/`
2. Trained models must be manually copied to `backend/models/`
3. Backend loads models and serves predictions via REST API
4. Frontend calls backend API endpoints for predictions

### Guardian Analysis Flow
1. Audio uploaded to frontend is sent to backend for deepfake detection
2. Same audio can be analyzed by Guardian system for scam patterns
3. Whisper processes audio to extract transcript
4. Ollama LLM analyzes transcript for scam indicators
5. Trust calculator combines voice authenticity score with content analysis
6. Results displayed in Guardian panel with risk assessment

## Development Commands

### Frontend Development
```bash
# Install dependencies
npm install

# Run development server (usually on port 8080)
npm run dev

# Build for production
npm run build

# Lint code
npm run lint

# Preview production build
npm run preview
```

### Backend Development
```bash
cd backend

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies (includes Guardian dependencies)
pip install -r requirements.txt

# Run Flask server (port 5000)
python app.py
```

### Guardian System Setup
```bash
# Install and setup Ollama (required for Guardian)
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve

# Pull a lightweight model (choose one)
ollama pull gemma3:1b        # Recommended: 3.8GB
ollama pull qwen2.5:1.5b     # Alternative: 1.5GB

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

### Configuration
Guardian settings are in `backend/config.yaml`:
- Adjust Ollama model and timeout settings
- Configure Whisper model size (tiny/base/small/medium/large)
- Set trust score weights for voice vs content analysis

### Model Training
```bash
cd qt_model_training

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train classical baseline
python phase1_classical_baseline.py

# Train quantum-hybrid model
python phase2_quantum_hybrid.py
```

### After Training Models
After training, manually copy model artifacts:
- Copy `*.pth`, `scaler.pkl`, `label_encoder.pkl` from `qt_model_training/results/` to `backend/models/`
- Copy `*.json` training history files from `qt_model_training/results/` to `backend/results/`

## API Endpoints

### Core Deepfake Detection
- `GET /api/health` - Health check
- `POST /api/predict/<model_name>` - Get prediction from specific model
- `POST /api/predict/both` - Get predictions from both models
- `GET /api/results/<filename>` - Get training history JSON

### Guardian System
- `GET /api/guardian/health` - Guardian component health check
- `POST /api/guardian/analyze` - Analyze audio for scam patterns (returns transcript + analysis)

## Key Technical Details

### Deepfake Detection
- **Audio Processing**: Uses librosa for MFCC feature extraction (13 coefficients)
- **Model Architecture**:
  - Classical: CNN with dense layers (~15K parameters)
  - Quantum: CNN + PennyLane quantum circuit (~3K parameters)

### Guardian System
- **Speech-to-Text**: OpenAI Whisper (configurable model sizes)
- **LLM Analysis**: Ollama with local models (gemma3:1b, qwen2.5:1.5b, etc.)
- **Trust Scoring**: Weighted combination of voice authenticity (60%) and content analysis (40%)
- **Supported Audio**: WAV, MP3, M4A, FLAC formats (under 10MB)

### Frontend Architecture
- **State Management**: React Query for server state, React hooks for local state
- **UI Components**: ShadCN UI built on Radix primitives
- **Animations**: GSAP for enhanced user interactions
- **Data Visualization**: Recharts for analysis results
- **CORS**: Enabled between frontend (port 8080) and backend (port 5000)

## Dependencies to Note

### Backend
- **Core ML**: PyTorch, PennyLane, librosa, scikit-learn
- **Web Framework**: Flask, Flask-CORS
- **Guardian**: openai-whisper, ollama, requests
- **Data Processing**: pandas, numpy, joblib
- **Configuration**: PyYAML, python-dotenv

### Frontend
- **React Ecosystem**: React 18, TypeScript, Vite
- **UI Framework**: ShadCN UI, Radix primitives, Tailwind CSS
- **State Management**: TanStack React Query
- **Animations**: GSAP, Framer Motion
- **Data Visualization**: Recharts
- **Form Handling**: React Hook Form, Zod validation

### System Requirements
- **Python Version**: 3.12+ required for backend and training
- **Node.js**: For frontend development
- **Ollama**: Required for Guardian LLM functionality
- **System Memory**: Minimum 8GB RAM recommended for LLM operations