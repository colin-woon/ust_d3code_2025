# AGENTS.md

## Commands
- **Frontend**: `npm run dev` (development), `npm run build` (build), `npm run lint` (lint)
- **Backend**: `cd backend && python app.py` (Flask server), `pip install -r requirements.txt` (dependencies)
- **ML Training**: `cd qt_model_training && python phase1_classical_baseline.py` (train classical model)

## Architecture
- **Frontend**: React/TypeScript with Vite, shadcn/ui components, Tailwind CSS
- **Backend**: Flask API in `/backend` with torch/librosa for ML models
- **ML**: Quantum ML training in `/qt_model_training` using PyTorch, PennyLane, librosa
- **Structure**: `/src` (frontend), `/backend` (API), `/qt_model_training` (ML experiments)

## Code Style
- **TypeScript**: Absolute imports from `@/` for components/lib
- **Python**: Snake_case, type hints preferred, docstrings for ML functions
- **Components**: shadcn/ui patterns, functional components with hooks
- **Error Handling**: Try/catch in Python ML code, proper validation
- **Files**: kebab-case for components, PascalCase for React components
