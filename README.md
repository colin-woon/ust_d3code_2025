# QuantumBaes

> Quantum-hybrid deepfake audio detection and privacy-preserving conversational scam analysis — matching a classical CNN at **89.2% fewer trainable parameters** (`8,656` vs. `80,321`).

![Award](https://img.shields.io/badge/UST%20D3CODE%202025-Champion%20(Malaysia%20Regional)-gold)
![Scale](https://img.shields.io/badge/Global%20Hackathon-6%2C600%2B%20Teams%20%7C%2025%2C000%2B%20Participants-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![PennyLane](https://img.shields.io/badge/PennyLane-0.42-5C4EE5)
![React](https://img.shields.io/badge/React%2018-TypeScript%20%7C%20Vite-61DAFB)

Built by **Team Databaes** for **UST D3CODE 2025**, where QuantumBaes won **Champion (Malaysia Regional Winner)** out of a global competition spanning **6,600+ teams**, **25,000+ participants**, and **2,900+ colleges**.

---

## System Architecture

QuantumBaes pairs a **Layer 1 Quantum-Hybrid Voice Authenticator** (PyTorch + PennyLane) with a **Layer 2 Privacy-Preserving Conversational Guardian** (Whisper STT + local PII redaction via Ollama + multi-model scam ensemble) behind a unified Flask API and React/ShadCN dashboard.

```mermaid
flowchart TD
    UI["React + TypeScript Dashboard (src/pages/Index.tsx)"] -->|"POST /predict/both or /predict/:model"| API["Flask API Server (backend/app.py)"]
    UI -->|"POST /api/guardian/analyze"| API
    UI -->|"GET /training-history"| HIST["Training Artifacts (backend/results/*.json)"]

    API -->|"16kHz Mono + 2s/0.25s Sliding Windows"| FEAT["42-Dim Librosa Acoustic Features + StandardScaler"]
    FEAT -->|"Classical Branch"| CL["ClassicalCNN (backend/core/model_def.py - 80,321 params)"]
    FEAT -->|"Quantum-Hybrid Branch"| QH["HybridModel: Conv1d + 4-Qubit VQC (8,656 params)"]

    QH -->|"Voice Authenticity Score (weight 0.6)"| TRUST["Weighted Trust Calculator (backend/guardian/pipeline.py)"]

    API -->|"Layer 2 Audio"| STT["Whisper STT Processor (backend/guardian/stt_processor.py)"]
    STT -->|"Raw Transcript"| PII["Local PII Privacy Filter (Ollama gemma3:4b-it-qat / qwen3:4b + Regex)"]
    PII -->|"Sanitized Transcript Only"| ENS["Scam Ensemble Analyzer (backend/guardian/analyzer.py)"]
    ENS -->|"Local Ollama Models"| OLL["Ollama Local Ensemble (gemma3:4b-it-qat, qwen3:4b)"]
    ENS -->|"Cloud Fallback if Sanitized"| GEM["Gemini 2.5 Flash Structured Output"]
    OLL -->|"Content Risk Score (weight 0.4)"| TRUST
    GEM -->|"Content Risk Score (weight 0.4)"| TRUST
    TRUST -->|"Trust Score + Risk Level + Evidence"| UI
```

---

## Problem -> Solution -> Key Engineering Decisions

### Problem
Voice-cloning scams combine two attack vectors: **synthesized speech** that bypasses human recognition, and **social-engineering scripts** (urgency, authority impersonation, credential/payment harvesting). Classical deep learning detectors can classify synthetic audio accurately, yet parameter-heavy dense layers inflate model size and memory footprint for edge/on-device deployment. Meanwhile, sending raw call audio transcripts straight to cloud LLMs exposes callers' sensitive PII (names, card numbers, account details, phone numbers).

### Solution
QuantumBaes implements a two-layer defense pipeline with side-by-side live benchmarking:
1. **Layer 1 — Quantum-Hybrid Deepfake Audio Detection** (`qt_model_training/`, `backend/core/model_def.py`): Compresses the classifier head of a 1D CNN using a compact **4-qubit, 3-layer PennyLane variational quantum circuit** (`AngleEmbedding` + `BasicEntanglerLayers`), achieving **98.33%** test accuracy with **8,656 trainable parameters** compared to **98.03%** and **80,321 parameters** on the classical CNN baseline.
2. **Layer 2 — Privacy-Preserving Conversational Guardian** (`backend/guardian/`): Transcribes speech locally via Whisper, strips 16 PII categories locally via Ollama (`PrivacyFilter`) before any cloud fallback is permitted (`cloud_only_for_sanitized: true`), and fuses voice authenticity (`0.6` weight) with LLM content risk (`0.4` weight) into a unified trust score.

### Verified Model Benchmark (`backend/results/*.json`)

| Metric | Classical Baseline CNN | Quantum-Hybrid CNN | Difference |
|---|---:|---:|---|
| **Test Accuracy** | `98.03%` (`0.9803`) | `98.33%` (`0.9833`) | `+0.30 pp` |
| **Trainable Parameters** | `80,321` | `8,656` | **`-89.2%`** (`71,665` fewer) |
| **Checkpoint Size (`.pth`)** | `318 KB` (`0.31 MB`) | `38 KB` (`0.04 MB`) | **`-88.1%`** |
| **Classifier Head** | `Linear(576 -> 128 -> 1)` | `Linear(576 -> 4)` + 4-Qubit VQC (3 layers) | Dense bottleneck replaced by VQC |

*Metrics are read directly from [`backend/results/classical_baseline.json`](backend/results/classical_baseline.json) and [`backend/results/quantum_hybrid.json`](backend/results/quantum_hybrid.json) and served live to the UI via `GET /training-history`.*

### Key Engineering Decisions & Tradeoffs

1. **Shared Acoustic Front-End, Quantum Classifier Head (`backend/core/model_def.py`, `qt_model_training/phase2_quantum_hybrid.py`)**
   - Both models consume the exact same 42-feature vector per 2.0-second window (0.25s hop at 16 kHz mono): 13 MFCC means, 13 MFCC standard deviations, 12 chroma means, spectral centroid, spectral bandwidth, spectral rolloff, and zero-crossing rate, normalized via `StandardScaler` (`scaler.pkl`).
   - *Tradeoff:* Keeping the two-layer `Conv1d` feature extractor (`1 -> 32 -> 64`) frozen from Phase 1 stabilizes convergence and isolates the parameter reduction to the classifier head (`Linear(576, 128)` -> `Linear(128, 1)` vs. `Linear(576, 4)` + `qml.qnn.TorchLayer` with `weight_shapes=(3, 4)`). While PennyLane's `default.qubit` simulator adds CPU simulation overhead compared to pure PyTorch matrix multiplication, it validates the parameter efficiency of variational quantum layers.

2. **Single-Pass Preprocessing in Batch Comparison (`backend/app.py`)**
   - `POST /predict/both` extracts Librosa features and scales the tensor **once**, then runs both `classical` and `quantum` inference sequentially and reports separated `preprocessing_time`, `inference_time`, and `overhead_time` in milliseconds.
   - *Tradeoff:* Sharing preprocessing eliminates duplicate Librosa STFT/MFCC work and ensures an apples-to-apples latency comparison on identical segment tensors.

3. **Strict Local-First PII Sanitization Gate (`backend/guardian/privacy_filter.py`, `backend/guardian/pipeline.py`, `backend/guardian/analyzer.py`)**
   - `GuardianPipeline` enforces `STT -> PrivacyFilter -> EnsembleAnalyzer -> TrustMetrics`. Local Ollama models (`gemma3:4b-it-qat`, fallback `qwen3:4b`) plus regex patterns redact 16 PII types (`PIIType`). With `strict_mode: true` and `cloud_only_for_sanitized: true` in `backend/config.yaml`, raw transcripts are never routed to `gemini-2.5-flash`; cloud fallback only activates when PII sanitization succeeds and `GEMINI_API_KEY` is configured.
   - *Tradeoff:* Running local Whisper + Ollama PII detection adds latency versus calling a cloud API directly, so `config_manager.py` and `analyzer.py` support `LOCAL_ONLY` mode when no Gemini key is provided and tunable timeouts/consensus thresholds.

4. **Resilient Frontend with Live Telemetry & Graceful Demo Fallback (`src/pages/Index.tsx`, `src/services/apiClient.ts`, `src/components/VisualizationPanel.tsx`)**
   - The React + TypeScript dashboard checks backend health on mount, fetches actual epoch-by-epoch validation curves from `GET /training-history`, and streams per-segment deepfake confidence alongside Guardian trust scores, red flags, and legitimacy indicators (`src/components/GuardianPanel.tsx`). When the Flask server is offline, the UI stays explorable via deterministic demo mode.

---

## Project Structure

```text
QuantumBaes/
├── src/                               # React 18 + TypeScript + Vite + ShadCN UI frontend
│   ├── pages/Index.tsx                # Main comparison & Guardian dashboard
│   ├── components/
│   │   ├── ControlPanel.tsx           # Audio upload (.wav/.mp3) & demo trigger
│   │   ├── ModelPanel.tsx             # Classical vs. Quantum-Hybrid prediction cards
│   │   ├── GuardianPanel.tsx          # Conversational scam analysis & trust score UI
│   │   ├── VisualizationPanel.tsx     # Live training history, parameter bars & waveform
│   │   └── ui/                        # ShadCN UI primitives
│   ├── hooks/useModel.ts              # Inference state & health polling hook
│   └── services/apiClient.ts          # Typed client for Flask API (port 5000)
├── backend/                           # Flask inference & Guardian backend
│   ├── app.py                         # REST API (/predict/*, /training-history, /api/guardian/*)
│   ├── config.yaml                    # Model paths, trust weights (0.6/0.4), Ollama & Gemini config
│   ├── .env.example                   # Environment configuration template
│   ├── core/model_def.py              # ClassicalCNN & PennyLane HybridModel definitions
│   ├── guardian/                      # Layer 2 Conversational Guardian package
│   │   ├── pipeline.py                # Multi-stage STT -> Privacy -> Analysis orchestrator
│   │   ├── privacy_filter.py          # Local Ollama + regex PII detection & redaction
│   │   ├── analyzer.py                # Local-first / sanitized-cloud LLM ensemble
│   │   ├── stt_processor.py           # OpenAI Whisper transcription wrapper
│   │   ├── config_manager.py          # YAML + .env configuration loader
│   │   ├── monitor.py                 # Per-stage latency & metrics tracking
│   │   └── providers/                 # Ollama & Gemini 2.5 Flash provider adapters
│   ├── models/                        # Pre-trained weights (classical_model.pth, quantum_hybrid_model.pth, scaler/encoder)
│   ├── results/                       # Training logs (classical_baseline.json, quantum_hybrid.json)
│   └── test/                          # API & scam detection test scripts
├── qt_model_training/                 # Reproducible PyTorch + PennyLane training pipeline
│   ├── phase1_classical_baseline.py   # Trains ClassicalCNN & saves scaler/encoder + JSON metrics
│   ├── phase2_quantum_hybrid.py       # Trains 4-qubit HybridModel from Phase 1 conv backbone
│   ├── requirements.txt               # Pinned ML training dependencies
│   └── results/                       # Generated checkpoints & training history JSONs
├── docs/                              # Architecture specs & integration plans
├── setup_backend.sh                   # Quick backend venv & dependency setup script
├── GUARDIAN_SETUP.md                  # Detailed Ollama + Whisper setup guide
└── package.json                       # Frontend dependencies & scripts
```

---

## Quick Start / Local Setup

Pre-trained model checkpoints (`backend/models/`) and training history logs (`backend/results/`) are included in the repository so you can run inference immediately without retraining.

### Prerequisites
- **Python 3.12+** and `pip`
- **Node.js 18+** and `npm`
- *(Optional for Layer 2 Guardian)* [Ollama](https://ollama.com/) running locally (`ollama serve`) with `gemma3:4b-it-qat` / `qwen3:4b`, and/or a Google Gemini API key.

### 1. Clone the Repository
```bash
git clone https://github.com/jquan18/QuantumBaes.git
cd QuantumBaes
```

### 2. Configure Environment & Start Backend (`http://localhost:5000`)
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Optional: copy env template for Layer 2 Guardian (Gemini fallback / privacy tuning)
cp .env.example .env

# Optional: install Gemini SDK if enabling cloud fallback
# pip install -r requirements_gemini.txt

python app.py
```

### 3. Start Frontend (`http://localhost:8080`)
Open a new terminal in the repository root:
```bash
npm install
npm run dev
```
Open `http://localhost:8080` to upload `.wav`/`.mp3` audio, run side-by-side Classical vs. Quantum-Hybrid predictions, inspect training curves, and test Conversational Guardian analysis.

### 4. (Optional) Retrain Models from Scratch
Place `.wav` files in `qt_model_training/data/fake_audio/Original_audios/` and `qt_model_training/data/fake_audio/Fake_audios/`, then run:
```bash
cd qt_model_training
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python phase1_classical_baseline.py
python phase2_quantum_hybrid.py
```
Copy the resulting `.pth`, `.pkl`, and `.json` artifacts from `qt_model_training/results/` to `backend/models/` and `backend/results/`.

---

## Environment Variables (`backend/.env.example`)

Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` to customize Layer 2 Guardian behavior (Layer 1 deepfake detection works with zero environment variables):

| Variable | Default / Example | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | `your_gemini_api_key_here` | Optional Gemini 2.5 Flash key for sanitized cloud fallback |
| `PRIVACY_FILTER_ENABLED` | `true` | Enables local PII redaction before cloud analysis |
| `PRIVACY_PRIMARY_MODEL` | `gemma3:4b-it-qat` | Primary local Ollama model for PII detection |
| `PRIVACY_FALLBACK_MODEL` | `qwen3:4b` | Fallback local Ollama model for PII detection |
| `PRIVACY_STRICT_MODE` | `true` | Blocks cloud routing if privacy filtering fails |
| `PIPELINE_PREFER_CLOUD` | `true` | Enables cloud fallback after local ensemble / low consensus |
| `PIPELINE_CLOUD_ONLY_FOR_SANITIZED` | `true` | Enforces that only PII-redacted text reaches cloud APIs |
| `PIPELINE_MAX_LOCAL_ATTEMPTS` | `2` | Maximum local Ollama retry attempts before fallback |
| `PERFORMANCE_MONITORING` | `true` | Tracks per-stage latencies via `/api/guardian/performance` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server endpoint (uncomment to override) |
| `FLASK_DEBUG` | `true` | Enables Flask debug mode during local development |
| `FLASK_ENV` | `development` | Flask runtime environment flag |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check and loaded model status (`classical`, `quantum`) |
| `GET` | `/models` | Configured model metadata (parameter labels, sizes, paths) |
| `GET` | `/training-history` | Epoch-by-epoch train/val loss & accuracy from `backend/results/*.json` |
| `POST` | `/predict/<model_type>` | Run single-model inference (`classical` or `quantum`) on uploaded audio |
| `POST` | `/predict/both` | Run both models on shared preprocessed segments with timing breakdown |
| `POST` | `/api/guardian/analyze` | Full Layer 1 + Layer 2 pipeline (Deepfake + Whisper + PII Filter + Scam LLM) |
| `POST` | `/api/guardian/analyze-text` | Direct text scam-pattern analysis endpoint |
| `GET` | `/api/guardian/health` | Detailed Guardian pipeline, Ollama, and Gemini readiness check |

---

## Team & Credits

- **Team Databaes** — **UST D3CODE 2025 Champion (Malaysia Regional Winner)**
  - **Chin Jun Quan** ([@jquan18](https://github.com/jquan18)) — Flask API backend, Guardian privacy-preserving pipeline & system integration (2-person build).
  - **Colin Woon** ([@colin-woon](https://github.com/colin-woon)) — Quantum-hybrid & classical ML pipeline, frontend integration & UI (upstream repo: [`colin-woon/ust_d3code_2025`](https://github.com/colin-woon/ust_d3code_2025)).
- **UST Malaysia Mentors** — Rohan Chowdhary, Kother Badushah, and Ts. Seelan Arumugam (MAPM).
