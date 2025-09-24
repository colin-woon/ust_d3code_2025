# AGENTS.md

## Build/Test/Lint Commands

**Frontend (React + Vite + TypeScript):**
- `npm run dev` - Development server (port 8080)
- `npm run build` - Production build
- `npm run lint` - ESLint code checking
- `npm run preview` - Preview production build

**Backend (Flask + PyTorch/PennyLane):**
- `cd backend && python app.py` - Flask server (port 5000)
- `cd backend && python test_llm_scam_detection.py` - Run LLM scam detection tests
- `python create_test_audio.py --type scam --use-tts` - Generate test audio files

**Model Training:**
- `cd qt_model_training && python phase1_classical_baseline.py` - Train classical CNN
- `cd qt_model_training && python phase2_quantum_hybrid.py` - Train quantum-hybrid model

## Architecture

**QuantumBaes** - Quantum-hybrid AI deepfake audio detection with conversational scam analysis
- **Frontend** (`/src`): React + TypeScript, ShadCN UI, TanStack Query, GSAP animations
- **Backend** (`/backend`): Flask API, PyTorch models, Guardian system (Whisper STT + Ollama LLM)
- **Guardian** (`/backend/guardian`): Multi-layer scam detection (voice authenticity + content analysis)
- **Training** (`/qt_model_training`): Classical CNN + quantum-hybrid model training scripts

## Code Style & Conventions

- **Python**: Use type hints, dataclasses, enums; follow PEP 8
- **TypeScript**: Strict typing, functional components, custom hooks pattern
- **Imports**: Absolute paths for components; relative for utilities
- **Error Handling**: Comprehensive try/catch with logging
- **API**: RESTful endpoints (`/api/*`), CORS enabled between ports 8080↔5000
- **File Paths**: Always use absolute paths in tool calls
- **Dependencies**: Core ML (PyTorch, PennyLane), ShadCN UI, React Query, Ollama LLM integration
