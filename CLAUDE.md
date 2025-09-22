# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

QuantumBaes is a quantum-hybrid AI application for deepfake audio detection, demonstrating the efficiency of quantum machine learning compared to classical approaches. The project consists of three main components:

1. **Frontend**: React + TypeScript application with ShadCN UI components
2. **Backend**: Flask API serving PyTorch and PennyLane quantum models
3. **Model Training**: Python scripts for training classical CNN and quantum-hybrid models

## Architecture

### Key Components

- **Frontend (/)**: React app providing UI for audio upload, model comparison, and visualization
  - Uses React Query for API calls
  - Recharts for data visualization
  - ShadCN UI for consistent component styling

- **Backend (/backend)**: Flask server handling model inference
  - Loads PyTorch models from `backend/models/`
  - Processes audio using librosa
  - Returns predictions with timing metrics

- **Training (/qt_model_training)**: Model development scripts
  - `phase1_classical_baseline.py`: Trains classical CNN
  - `phase2_quantum_hybrid.py`: Trains quantum-hybrid model with PennyLane
  - Outputs models to `qt_model_training/results/`

### Model Integration Flow
1. Models are trained in `qt_model_training/` and saved to `qt_model_training/results/`
2. Trained models must be manually copied to `backend/models/`
3. Backend loads models and serves predictions via REST API
4. Frontend calls backend API endpoints for predictions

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

# Install dependencies
pip install -r requirements.txt

# Run Flask server (port 5000)
python app.py
```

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

- `GET /api/health` - Health check
- `POST /api/predict/<model_name>` - Get prediction from specific model
- `POST /api/predict/both` - Get predictions from both models
- `GET /api/results/<filename>` - Get training history JSON

## Key Technical Details

- **Audio Processing**: Uses librosa for MFCC feature extraction (13 coefficients)
- **Model Architecture**:
  - Classical: CNN with dense layers (~15K parameters)
  - Quantum: CNN + PennyLane quantum circuit (~3K parameters)
- **Frontend State**: Uses React Query for server state management
- **CORS**: Enabled between frontend (port 8080) and backend (port 5000)

## Dependencies to Note

- **Backend**: PyTorch, PennyLane, librosa, Flask, scikit-learn
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts
- **Python Version**: 3.12+ required for backend and training