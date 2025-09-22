# Feature Document: On-Device Conversational Guardian
**Version:** 2.0  
**Date:** September 22, 2025  
**Status:** In Scope for Initial Prototype  

## 1. Overview
The On-Device Conversational Guardian is Layer 2 of QuantumBae's dual-layer protection system. It analyzes conversation content to detect manipulation, fraud, and scam tactics through real-time speech-to-text conversion and pattern analysis. The system runs locally on the user's device, ensuring complete privacy while providing explainable "Trust Scores" that combine voice authenticity and content analysis.

## 2. User Goal & Story
**Goal:** Quickly determine if a conversation contains potential verbal scam tactics through real-time or batch analysis.

**User Story:**  
*"As a user concerned about a phone call, I want to upload an audio recording or analyze a live conversation so that I can get a clear Trust Score indicating whether the conversation contained suspicious language, with specific explanations of what was detected."*

## 3. System Architecture & Operation Modes

### 3.1. Edge-Local Architecture
The system supports three operation modes for maximum flexibility:

**Mode A: Local Backend (Default for Prototype)**
- Flask services run locally on user's machine
- Voice authenticity service (existing QT-CNN deepfake detection)  
- Conversational guardian service (new STT + analysis)
- React UI connects via localhost REST/WebSocket
- No data leaves the device

**Mode B: Browser-Only (Future Enhancement)**
- WebAudio capture with Web Workers
- STT via whisper.cpp WebAssembly or Vosk WASM
- Local LLM via WebLLM with WebGPU acceleration
- Requires feature detection with fallback to Mode A

**Mode C: Demo Server (Opt-in)**
- For low-powered devices or demonstrations
- Privacy trade-offs clearly documented and user-consented

### 3.2. Data Flow Pipeline
**Audio Capture:** 16kHz mono PCM in 1-2s chunks with 250ms stride alignment  
**Stream 1 (Existing):** Deepfake detection using existing feature extraction  
**Stream 2 (New):** Conversational analysis with STT → Pattern Detection → Trust Score

## 4. Functional Requirements

### 4.1. Speech-to-Text Processing
- **Input:** Audio chunks (1-2 seconds) with Voice Activity Detection
- **Engine:** whisper.cpp (local) for prototype, with browser WASM as future option
- **Output:** `TranscriptChunk` objects with timing, confidence scores
- **Latency Target:** <1.5 seconds end-to-end processing

### 4.2. Content Analysis Engine
**Phase 1: Rule-Based Detection (Prototype)**
Pattern library detecting:
- **Urgency/Pressure:** "act now", "limited time", "keep this secret"
- **Money Movement:** "gift cards", "wire transfer", "crypto wallet", "send OTP"  
- **Authority Impersonation:** "IRS", "Social Security", "bank fraud department"
- **Distress/Ransom:** "your [relative] is in trouble", "pay bail"
- **Remote Control:** "install TeamViewer", "screen-share banking"

**Phase 2: LLM Augmentation (Optional)**
- Local LLM (Phi-3-mini, Qwen2.5-1.5B, Gemma 2B) via Ollama or WebGPU
- Prompt template: "Identify scam indicators, rate 0-1, cite evidence"
- Blended with rule-based scoring

### 4.3. Trust Score Calculation
**Formula:** `Composite Trust Score = 0.6 × Voice Auth Score + 0.4 × (1 - Content Risk Score)`

**Voice Auth Score:** `1 - deepfake_probability` (from Layer 1, temporally smoothed)  
**Content Risk Score:** `max(weighted_rule_scores, llm_score) × stt_confidence_factor`

**Risk Thresholds:**
- **≤0.4:** High Risk (Red) - Strong scam indicators detected
- **0.4-0.7:** Caution (Amber) - Some suspicious patterns found  
- **≥0.7:** Low Risk (Green) - Minimal or no risk indicators

## 5. API Specifications

### 5.1. WebSocket Streaming (Preferred)
**Endpoint:** `/ws/guardian`  
**Events Emitted:**
- `TranscriptChunk`: Real-time transcript segments
- `GuardianEvent`: Pattern detection alerts with evidence
- `TrustScoreState`: Updated composite scores

### 5.2. REST Endpoints (Fallback)
```
POST /guardian/analyze
Input: { transcript_window: string, chunks: TranscriptChunk[], stt_avg_conf: number }
Output: { events: GuardianEvent[], content_risk_score: number }

POST /trustscore/update  
Input: { voice_auth_score: number, content_risk_score: number }
Output: TrustScoreState
```

### 5.3. Data Structures
**TranscriptChunk:**
```typescript
{
  id: string,
  start_sec: number,
  end_sec: number, 
  text: string,
  stt_confidence: number // 0-1
}
```

**GuardianEvent:**
```typescript
{
  id: string,
  rule_id: string | "llm",
  severity: "info" | "warn" | "high",
  message: string,
  span: {start_sec: number, end_sec: number},
  evidence: string[],
  score: number // 0-1
}
```

## 6. UI/UX Requirements

### 6.1. Enhanced Dashboard Layout


### 6.2. New Components Required
- **Guardian Panel:** Live transcript with highlighted risk spans
- **Trust Score Dial:** Real-time score with trend indicator  
- **Event Feed:** Chronological list of pattern detections
- **Privacy Controls:** Mode selection and engine status

## 7. Implementation Roadmap

### Phase 0: Architecture Alignment (0.5 days)
- Update documentation to reflect edge-local architecture
- Add operation mode configuration
- Implement privacy mode controls in UI

### Phase 1: STT Integration (2-3 days) 
- Integrate whisper.cpp with Flask backend
- Implement WebSocket streaming for TranscriptChunk
- Add VAD and audio chunking pipeline

### Phase 2: Rule-Based Guardian (2-3 days)
- Implement pattern detection library  
- Build content risk scoring engine
- Create GuardianEvent emission system

### Phase 3: UI Integration (1-2 days)
- Build Guardian Panel components
- Add real-time transcript display
- Implement Trust Score visualization

### Phase 4: LLM Enhancement (3-5 days, Optional)
- Integrate local LLM via Ollama
- Implement prompt templates and response parsing
- Blend rule-based and LLM scoring

## 8. Technical Constraints & Mitigations

**Privacy:** Default to local-only processing with explicit opt-in for demo modes  
**Performance:** Target <1.5s latency with chunked processing and caching  
**Resource Usage:** Expose CPU/GPU indicators with "rules-only" fallback mode  
**Accuracy:** Start with high-precision rules, expand gradually based on feedback  

## 9. Success Metrics
- Real-time transcript appears within 1-2s latency
- Rule-based pattern detection with highlighted evidence spans  
- Trust Score updates every 500ms-1s combining both analysis layers
- Zero external network dependencies in default mode
- Clear explanations for all risk assessments

## 10. Alignment with Existing Codebase

### 10.1. Integration Points
- **Backend:** Extend existing Flask app.py with new endpoints
- **Audio Processing:** Leverage existing librosa pipeline for preprocessing
- **Frontend:** Add new components alongside existing ModelPanel structure
- **API:** Build on existing apiClient.ts service layer

### 10.2. Preserved Architecture
- Maintains existing quantum-hybrid vs classical model comparison
- Keeps current React/TypeScript frontend structure
- Utilizes existing glass-card UI design patterns
- Builds on current backend health checking and error handling

### 10.3. New Dependencies Required
- **whisper.cpp** Python bindings for STT
- **Flask-SocketIO** for WebSocket streaming
- **Pattern matching library** (e.g., regex, Aho-Corasick)
- **Optional:** Ollama for local LLM integration
