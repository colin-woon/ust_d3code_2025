# AGENTS.md

## Commands
- **Frontend**: `npm run dev` (development), `npm run build` (build), `npm run lint` (lint)
- **Backend**: `cd backend && python app.py` (Flask server), `pip install -r requirements.txt` (dependencies) 
- **ML Training**: `cd qt_model_training && python phase1_classical_baseline.py` (classical), `python phase2_quantum_hybrid.py` (quantum)
- **Tests**: No test suite configured (add `npm test` or `python -m pytest` when implemented)

## Architecture
- **Frontend**: React/TypeScript with Vite, shadcn/ui components, Tailwind CSS in `/src`
- **Backend**: Flask API (`/backend/app.py`) with PyTorch models, CORS enabled, config in `config.yaml`
- **ML Training**: `/qt_model_training` with PyTorch/PennyLane, caching in `cache/`, models output to `results/`
- **Models**: Classical CNN and Quantum-Hybrid models, artifacts (scaler.pkl, label_encoder.pkl)
- **Data**: Audio processing with librosa (16kHz, 2s segments), MFCC/chroma/spectral features
- **APIs**: `/predict/<model_type>`, `/predict/both`, `/models` endpoints with file upload

## Code Style  
- **TypeScript**: Absolute imports `@/`, functional components, shadcn/ui patterns
- **Python**: snake_case, type hints, docstrings for ML functions, try/catch error handling
- **Files**: kebab-case components, PascalCase React components, secure_filename for uploads
- **Config**: YAML config files, environment-specific settings, path validation
- **Error Handling**: Proper exception catching, user-friendly error messages, cleanup temp files
