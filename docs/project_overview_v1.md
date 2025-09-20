### Quantum-Trained Convolutional Neural Network for Deepfake Audio Detection

**QuantumBae** is a cutting-edge web application designed to tackle the growing threat of deepfake audio and vocal scams. It uses a novel Quantum-Trained Convolutional Neural Network (QT-CNN) to provide real-time protection through two key layers:

1. **Voice Authentication**: Checks if a speaker’s voice is real or a synthetic deepfake.
2. **Content Analysis**: Monitors conversations for scam indicators like manipulative language.

The core innovation is the QT-CNN, trained with quantum methods to create a small, efficient model that runs on your device, ensuring privacy by keeping voice and conversation data local.

### The Challenge: Losing Trust in Voices

Deepfake audio, powered by AI, lets scammers clone voices for fraud or disinformation. They also use tactics like urgency or distress to trick people, making a simple voice check insufficient.

### Our Solution: A Dual-Layer, Private Guardian

QuantumBae offers a complete security system for both the speaker’s identity and their words.

- **Layer 1: Quantum-Trained Voice Authentication**: The QT-CNN analyzes voice features to spot deepfakes. Quantum training makes it 70% smaller than classical models, ideal for on-device use.
- **Layer 2: On-Device Content Analysis**: A local Large Language Model (LLM) transcribes and scans conversations for red flags like coercion or scam patterns.

Everything runs locally, protecting your privacy.

### Key Features

- **Quantum-Trained Detection Model**: The QT-CNN verifies voices with high accuracy and a tiny footprint.
- **On-Device Conversational Guardian**: The local LLM adds a second layer by detecting suspicious language.
- **Ultimate Privacy**: No data leaves your device—voice and conversations stay secure.
- **Real-Time Dual Alerts**: Analyzes audio with a short delay, flagging "Deepfake Voice Detected" or "Suspicious Language Detected."
- **Web-Based Accessibility**: Works in any modern browser for easy access.

### System Architecture & Methods

QuantumBae uses a dual-stream analysis pipeline in the browser.

1. **Audio Capture**:
   - A simple interface lets you start a call or record audio using Web Audio APIs.

2. **Stream 1: Voice Authenticity Analysis (QT-CNN)**:
   - **Feature Extraction**: Pulls key audio traits (e.g., MFCCs, Spectral Centroid).
   - **Deepfake Detection**: The QT-CNN, pre-trained on the DEEP-VOICE dataset, decides if the voice is real or fake.
   - **QT-CNN Methods**:
     - **Quantum-Train Phase**: Uses quantum circuits (Ry gates, CNOT gates) to optimize parameters offline, reducing them by mapping classical NN parameters to a quantum state. This involves a quantum-to-classical mapping function (Gγ) that adjusts weights dynamically.
     - **Detection Phase**: Runs the trained model on classical hardware (e.g., GPUs) for real-time classification.

3. **Stream 2: Content & Intent Analysis (Local LLM)**:
   - **Real-time Transcription**: Converts audio to text with an on-device Speech-to-Text engine.
   - **Red Flag Detection**: The LLM (e.g., quantized Gemma or Phi-3) flags scam patterns.

4. **Unified User Alerts**:
   - Results from both streams show up in the UI with clear warnings.

### Project Goals & Vision

**For the Hackathon / Initial Prototype**:
- Build a web app with two analysis streams.
- Deploy the QT-CNN for on-device deepfake detection.
- Add a lightweight LLM for basic content analysis.
- Create a UI showing alerts from both systems.

**Future Vision**: Turn QuantumBae into a full "communications guardian" that instantly protects against identity fraud and verbal manipulation, making private, advanced security available to all.

<xaiArtifact artifact_id="8f600863-6791-422c-bd42-bd9a3cceff35" artifact_version_id="9df2a07a-9e4a-4bcd-9114-1af2e75ac500" title="QuantumBae_Overview.md" contentType="text/markdown">

# Quantum-Trained Convolutional Neural Network for Deepfake Audio Detection

## QuantumBae Overview

**QuantumBae** is a cutting-edge web application designed to tackle the growing threat of deepfake audio and vocal scams. It uses a novel Quantum-Trained Convolutional Neural Network (QT-CNN) to provide real-time protection through two key layers:

1. **Voice Authentication**: Checks if a speaker’s voice is real or a synthetic deepfake.
2. **Content Analysis**: Monitors conversations for scam indicators like manipulative language.

The core innovation is the QT-CNN, trained with quantum methods to create a small, efficient model that runs on your device, ensuring privacy by keeping voice and conversation data local.

## The Challenge: Losing Trust in Voices

Deepfake audio, powered by AI, lets scammers clone voices for fraud or disinformation. They also use tactics like urgency or distress to trick people, making a simple voice check insufficient.

## Our Solution: A Dual-Layer, Private Guardian

QuantumBae offers a complete security system for both the speaker’s identity and their words.

- **Layer 1: Quantum-Trained Voice Authentication**: The QT-CNN analyzes voice features to spot deepfakes. Quantum training makes it 70% smaller than classical models, ideal for on-device use.
- **Layer 2: On-Device Content Analysis**: A local Large Language Model (LLM) transcribes and scans conversations for red flags like coercion or scam patterns.

Everything runs locally, protecting your privacy.

## Key Features

- **Quantum-Trained Detection Model**: The QT-CNN verifies voices with high accuracy and a tiny footprint.
- **On-Device Conversational Guardian**: The local LLM adds a second layer by detecting suspicious language.
- **Ultimate Privacy**: No data leaves your device—voice and conversations stay secure.
- **Real-Time Dual Alerts**: Analyzes audio with a short delay, flagging "Deepfake Voice Detected" or "Suspicious Language Detected."
- **Web-Based Accessibility**: Works in any modern browser for easy access.

## System Architecture & Methods

QuantumBae uses a dual-stream analysis pipeline in the browser.

1. **Audio Capture**:
   - A simple interface lets you start a call or record audio using Web Audio APIs.

2. **Stream 1: Voice Authenticity Analysis (QT-CNN)**:
   - **Feature Extraction**: Pulls key audio traits (e.g., MFCCs, Spectral Centroid).
   - **Deepfake Detection**: The QT-CNN, pre-trained on the DEEP-VOICE dataset, decides if the voice is real or fake.
   - **QT-CNN Methods**:
     - **Quantum-Train Phase**: Uses quantum circuits (Ry gates, CNOT gates) to optimize parameters offline, reducing them by mapping classical NN parameters to a quantum state. This involves a quantum-to-classical mapping function (Gγ) that adjusts weights dynamically.
     - **Detection Phase**: Runs the trained model on classical hardware (e.g., GPUs) for real-time classification.

3. **Stream 2: Content & Intent Analysis (Local LLM)**:
   - **Real-time Transcription**: Converts audio to text with an on-device Speech-to-Text engine.
   - **Red Flag Detection**: The LLM (e.g., quantized Gemma or Phi-3) flags scam patterns.

4. **Unified User Alerts**:
   - Results from both streams show up in the UI with clear warnings.

## Project Goals & Vision

### For the Hackathon / Initial Prototype
- Build a web app with two analysis streams.
- Deploy the QT-CNN for on-device deepfake detection.
- Add a lightweight LLM for basic content analysis.
- Create a UI showing alerts from both systems.

### Future Vision
Turn QuantumBae into a full "communications guardian" that instantly protects against identity fraud and verbal manipulation, making private, advanced security available to all.

</xaiArtifact>
