#!/usr/bin/env python3
"""
QuantumBaes Backend API
Simple Flask server for deepfake audio detection using PyTorch models.

Usage:
1. Put your .pt model files in the models/ directory
2. Update config.yaml with the correct model paths
3. Run: python app.py
"""

import os
import yaml
import torch
import librosa
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import time
import traceback
import pandas as pd
from core.model_def import HybridModel, ClassicalCNN # Add this
import joblib # Add this
import json # Add this

# Guardian imports
from guardian import (
    create_stt_processor,
    create_llm_analyzer,
    create_trust_calculator
)

# Global guardian components (lazy initialized)
guardian_components = {
    'stt_processor': None,
    'llm_analyzer': None,
    'trust_calculator': None
}

# Load configuration
def load_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

config = load_config()

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Allow frontend to connect

# Global model storage
models = {}

class ModelWrapper:
    """Simple wrapper for PyTorch models"""
    def __init__(self, model_path, model_name, model_type):
        self.model_path = model_path
        self.model_name = model_name
        self.model_type = model_type # To know which model class to use
        self.model = None
        self.is_loaded = False
        self.scaler = None
        self.label_encoder = None

    def load(self):
        """Load the PyTorch model"""
        try:
            input_size = 42  # This is based on the feature extraction process

            if self.model_type == 'quantum':
                n_qubits = 4
                n_layers = 3
                classical_model_path = config['models']['classical']['path']
                self.model = HybridModel(classical_model_path, input_size, n_qubits, n_layers)
                self.model.load_state_dict(torch.load(self.model_path, map_location='cpu'))

            elif self.model_type == 'classical':
                self.model = ClassicalCNN(input_size)
                self.model.load_state_dict(torch.load(self.model_path, map_location='cpu'))

            else:
                raise ValueError(f"Unknown model type for loading: {self.model_type}")

            self.model.eval()

            # Load the scaler and encoder
            self.scaler = joblib.load(config['artifacts']['scaler_path'])
            self.label_encoder = joblib.load(config['artifacts']['encoder_path'])

            self.is_loaded = True
            print(f"✅ [{self.model_type}] {self.model_name} and artifacts loaded successfully")

        except Exception as e:
            print(f"❌ Error loading {self.model_name}: {str(e)}")
            traceback.print_exc()
            self.is_loaded = False

    def predict(self, audio_features):
        """Run prediction on audio features"""
        if not self.is_loaded:
            # Return mock prediction if model not loaded
            confidence = np.random.uniform(0.82, 0.95)
            prediction = "REAL" if confidence > 0.85 else "FAKE"
            return {
                'prediction': prediction,
                'confidence': {'fake_percentage': round((1-confidence)*100, 2), 'real_percentage': round(confidence*100, 2)},
                'mock': True
            }

        try:
            with torch.no_grad():
                outputs = self.model(audio_features).squeeze()
                predicted_segments = (outputs > 0.5).int().cpu().numpy()
                segment_labels = self.label_encoder.inverse_transform(predicted_segments)

                if len(segment_labels) == 0:
                     return {'prediction': 'Uncertain', 'confidence': 0, 'details': 'No segments processed'}

                unique, counts = np.unique(segment_labels, return_counts=True)
                prediction_counts = dict(zip(unique, counts))
                final_prediction = max(prediction_counts, key=prediction_counts.get)

                total_segments = len(segment_labels)
                fake_segments = prediction_counts.get('Fake', 0)
                real_segments = prediction_counts.get('Real', 0)

                confidence = {
                    'fake_percentage': round((fake_segments / total_segments) * 100, 2),
                    'real_percentage': round((real_segments / total_segments) * 100, 2),
                }

                return {
                    'prediction': final_prediction,
                    'confidence': confidence,
                    'segment_predictions': segment_labels.tolist(),
                    'mock': False
                }

        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            traceback.print_exc()
            return {'prediction': 'Error', 'mock': True, 'error': str(e)}

def segment_and_extract_features_for_inference(audio, sr=16000):
    """Extracts features from audio segments, mirrors training script."""
    segment_samples = int(2.0 * sr)
    step_samples = int(0.25 * sr)
    segments = [audio[i:i+segment_samples] for i in range(0, len(audio) - segment_samples + 1, step_samples)]
    features = []

    for segment in segments:
        if len(segment) < segment_samples:
            continue

        mfccs = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=segment, sr=sr)
        spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=segment, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y=segment)

        feature_dict = {
            'mfcc_mean': np.mean(mfccs, axis=1), 'mfcc_std': np.std(mfccs, axis=1),
            'chroma': np.mean(chroma, axis=1), 'spectral_centroid': np.mean(spectral_centroid),
            'spectral_bandwidth': np.mean(spectral_bandwidth), 'rolloff': np.mean(rolloff),
            'zero_crossing_rate': np.mean(zero_crossing_rate)
        }
        features.append(feature_dict)
    return features

def preprocess_audio(audio_path, scaler):
    """Preprocesses a single audio file for inference exactly like the training script."""
    try:
        audio, sr = librosa.load(
            audio_path, sr=config['audio'].get('sample_rate', 16000), mono=True
        )
        features = segment_and_extract_features_for_inference(audio, sr)

        if not features:
            print("Warning: No features extracted from audio file.")
            return None

        df = pd.concat([
            pd.DataFrame([f['mfcc_mean'] for f in features]),
            pd.DataFrame([f['mfcc_std'] for f in features]),
            pd.DataFrame([f['chroma'] for f in features]),
            pd.DataFrame([[f['spectral_centroid'], f['spectral_bandwidth'],
                          f['rolloff'], f['zero_crossing_rate']] for f in features])
        ], axis=1)

        X = scaler.transform(df)
        X_tensor = torch.FloatTensor(X).unsqueeze(1)
        return X_tensor

    except Exception as e:
        print(f"Error preprocessing audio: {str(e)}")
        traceback.print_exc()
        return None

# Initialize models
def initialize_models():
    """Load all models from config."""
    print("🚀 Initializing QuantumBaes models...")
    for model_type, model_config in config['models'].items():
        model_path = model_config['path']
        model_name = model_config['name']
        models[model_type] = ModelWrapper(model_path, model_name, model_type)
        models[model_type].load()
    print(f"📊 Loaded {len(models)} models")

# API Routes
@app.route('/')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'QuantumBaes Backend API',
        'models_loaded': {k: v.is_loaded for k, v in models.items()}
    })

@app.route('/predict/<model_type>', methods=['POST'])
def predict(model_type):
    """Predict deepfake for audio file"""
    start_time = time.time()

    if model_type not in models:
        return jsonify({'error': f'Model type "{model_type}" not found'}), 400

    try:
        # Check if file was uploaded
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save uploaded file temporarily
        filename = secure_filename(audio_file.filename)
        temp_path = f'/tmp/{filename}'
        audio_file.save(temp_path)

        model_wrapper = models[model_type]
        if not model_wrapper.is_loaded:
            return jsonify({'error': f'Model "{model_type}" is not loaded'}), 500

        audio_tensor = preprocess_audio(temp_path, model_wrapper.scaler)
        if audio_tensor is None:
            return jsonify({'error': 'Failed to process audio file'}), 400

        result = model_wrapper.predict(audio_tensor)

        # Add timing info
        processing_time = round((time.time() - start_time) * 1000)  # ms
        result['processing_time'] = processing_time
        result['model_type'] = model_type
        result['model_name'] = config['models'][model_type]['name']

        # Cleanup temp file
        os.remove(temp_path)

        return jsonify(result)

    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@app.route('/predict/both', methods=['POST'])
def predict_both():
    """Run both classical and quantum models on the same audio"""
    overall_start_time = time.time()

    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save uploaded file temporarily
        filename = secure_filename(audio_file.filename)
        temp_path = f'/tmp/{filename}'
        audio_file.save(temp_path)

        preprocessing_start_time = time.time()

        # Preprocess audio once using the scaler from the first available loaded model
        # (Since both models use the same scaler, we can pick either)
        primary_model_type = 'quantum' if 'quantum' in models else 'classical'
        if primary_model_type not in models or not models[primary_model_type].is_loaded:
             return jsonify({'error': 'No models are loaded to perform preprocessing'}), 500

        scaler = models[primary_model_type].scaler
        audio_tensor = preprocess_audio(temp_path, scaler)

        if audio_tensor is None:
            os.remove(temp_path)
            return jsonify({'error': 'Failed to process audio file'}), 400

        preprocessing_time = round((time.time() - preprocessing_start_time) * 1000)

        # Run both models on the single preprocessed tensor
        model_results = {}
        total_inference_time = 0
        
        for model_type in ['classical', 'quantum']:
            if model_type in models:
                model_start_time = time.time()
                model_wrapper = models[model_type]
                
                # Skip if model is not loaded
                if not model_wrapper.is_loaded: 
                    model_results[model_type] = {
                        'prediction': 'Model not loaded',
                        'confidence': {'fake_percentage': 0, 'real_percentage': 0},
                        'processing_time': 0,
                        'model_name': config['models'][model_type]['name'],
                        'status': 'not_loaded',
                        'mock': True
                    }
                    continue

                result = model_wrapper.predict(audio_tensor)
                
                # Calculate and add individual processing time
                model_processing_time = round((time.time() - model_start_time) * 1000)
                total_inference_time += model_processing_time
                
                result['processing_time'] = model_processing_time
                result['model_name'] = config['models'][model_type]['name']
                result['status'] = 'completed'
                model_results[model_type] = result

        # Calculate total processing time
        total_processing_time = round((time.time() - overall_start_time) * 1000)

        # Enhanced response structure with comprehensive timing
        response = {
            'models': model_results,
            'timing': {
                'total_time': total_processing_time,
                'preprocessing_time': preprocessing_time,
                'inference_time': total_inference_time,
                'overhead_time': total_processing_time - preprocessing_time - total_inference_time
            },
            'metadata': {
                'filename': filename,
                'models_run': len([k for k, v in model_results.items() if v.get('status') == 'completed']),
                'timestamp': int(time.time())
            }
        }

        # Cleanup temp file
        os.remove(temp_path)
        return jsonify(response)

    except Exception as e:
        print(f"Error in batch prediction: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@app.route('/models')
def list_models():
    """List available models and their status"""
    model_info = {}
    for model_type, model_wrapper in models.items():
        model_config = config['models'][model_type]
        model_info[model_type] = {
            'name': model_config['name'],
            'params': model_config['params'],
            'size': model_config['size'],
            'path': model_config['path'],
            'loaded': model_wrapper.is_loaded,
            'exists': os.path.exists(model_wrapper.model_path)
        }
    return jsonify(model_info)

@app.route('/api/guardian/analyze', methods=['POST'])
def analyze_conversation():
    """
    Analyze conversation for scam patterns using STT and LLM.
    Combines with voice authentication score for composite trust score.
    """
    overall_start_time = time.time()

    try:
        # Validate audio file
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save uploaded file temporarily
        filename = secure_filename(audio_file.filename)
        temp_path = f'/tmp/guardian_{filename}'
        audio_file.save(temp_path)

        # Initialize guardian components if needed
        if guardian_components['stt_processor'] is None:
            try:
                guardian_components['stt_processor'] = create_stt_processor(config)
                guardian_components['llm_analyzer'] = create_llm_analyzer(config)
                guardian_components['trust_calculator'] = create_trust_calculator(config)
            except Exception as e:
                os.remove(temp_path)
                return jsonify({
                    'error': 'Failed to initialize guardian components',
                    'details': str(e)
                }), 500

        # Step 1: Speech-to-Text
        stt_start = time.time()
        try:
            transcript_data, stt_time = guardian_components['stt_processor'].process_audio(temp_path)
        except Exception as e:
            os.remove(temp_path)
            return jsonify({
                'error': 'Speech-to-text processing failed',
                'details': str(e)
            }), 500

        # Step 2: Get voice authentication score from deepfake model
        voice_start = time.time()
        voice_auth_score = 0.5  # Default

        try:
            # Use quantum model for voice authentication if available
            if 'quantum' in models and models['quantum'].is_loaded:
                audio_tensor = preprocess_audio(temp_path, models['quantum'].scaler)
                if audio_tensor is not None:
                    voice_result = models['quantum'].predict(audio_tensor)
                    # Convert to voice auth score (higher = more authentic)
                    voice_auth_score = voice_result['confidence']['real_percentage'] / 100.0
        except Exception as e:
            print(f"Warning: Failed to get voice auth score: {str(e)}")
            # Continue with default score

        voice_time = time.time() - voice_start

        # Step 3: LLM Analysis
        llm_start = time.time()
        try:
            llm_analysis, llm_time = guardian_components['llm_analyzer'].analyze_transcript(
                transcript_data['text']
            )
        except Exception as e:
            # LLM failed, but we can still return STT results
            llm_analysis = {
                'risk_score': 0.5,
                'patterns': [],
                'error': str(e)
            }
            llm_time = time.time() - llm_start

        # Step 4: Calculate Trust Score
        trust_result = guardian_components['trust_calculator'].calculate_trust_score(
            voice_auth_score=voice_auth_score,
            content_risk_score=llm_analysis['risk_score']
        )

        # Clean up temp file
        os.remove(temp_path)

        # Prepare response
        total_time = time.time() - overall_start_time

        response = {
            'transcript': transcript_data['text'],
            'transcript_segments': transcript_data.get('segments', []),
            'trust_score': trust_result['trust_score'],
            'voice_auth_score': voice_auth_score,
            'content_risk_score': llm_analysis['risk_score'],
            'risk_level': trust_result['risk_level'],
            'explanation': trust_result['explanation'],
            'detected_patterns': llm_analysis.get('patterns', []),
            'processing_time': {
                'stt_time': round(stt_time * 1000),  # ms
                'voice_auth_time': round(voice_time * 1000),  # ms
                'llm_time': round(llm_time * 1000),  # ms
                'total_time': round(total_time * 1000)  # ms
            },
            'metadata': {
                'filename': filename,
                'stt_confidence': transcript_data.get('confidence', 0),
                'language': transcript_data.get('language', 'en'),
                'timestamp': int(time.time())
            }
        }

        return jsonify(response)

    except Exception as e:
        print(f"Error in guardian analysis: {str(e)}")
        traceback.print_exc()
        # Clean up temp file if it exists
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({
            'error': 'Guardian analysis failed',
            'details': str(e)
        }), 500


@app.route('/api/guardian/health', methods=['GET'])
def guardian_health():
    """Check health of guardian services (Ollama, Whisper)."""
    health_status = {
        'whisper': False,
        'ollama': False,
        'trust_calculator': False
    }

    try:
        # Check Whisper
        if guardian_components['stt_processor'] is None:
            guardian_components['stt_processor'] = create_stt_processor(config)
        health_status['whisper'] = True
    except Exception as e:
        health_status['whisper_error'] = str(e)

    try:
        # Check Ollama
        if guardian_components['llm_analyzer'] is None:
            guardian_components['llm_analyzer'] = create_llm_analyzer(config)
        health_status['ollama'] = guardian_components['llm_analyzer'].check_health()
    except Exception as e:
        health_status['ollama_error'] = str(e)

    try:
        # Check Trust Calculator
        if guardian_components['trust_calculator'] is None:
            guardian_components['trust_calculator'] = create_trust_calculator(config)
        health_status['trust_calculator'] = True
    except Exception as e:
        health_status['trust_calculator_error'] = str(e)

    # Overall health
    health_status['healthy'] = all([
        health_status['whisper'],
        health_status['ollama'],
        health_status['trust_calculator']
    ])

    return jsonify(health_status), 200 if health_status['healthy'] else 503


@app.route('/training-history')
def training_history():
    """Load training history from result files."""
    try:
        # Define paths to the results files
        # Note: In production, these paths should be managed more robustly
        classical_path = 'results/classical_baseline.json'
        quantum_path = 'results/quantum_hybrid.json'

        history_data = {}

        # Load classical history
        if os.path.exists(classical_path):
            with open(classical_path, 'r') as f:
                classical_results = json.load(f)
                if 'history' in classical_results:
                    history_data['classical'] = classical_results['history']

        # Load quantum history
        if os.path.exists(quantum_path):
            with open(quantum_path, 'r') as f:
                quantum_results = json.load(f)
                if 'history' in quantum_results:
                    history_data['quantum'] = quantum_results['history']

        if not history_data:
            return jsonify({'error': 'Training history not found. Please re-run training scripts.'}), 404

        return jsonify(history_data)

    except Exception as e:
        print(f"Error loading training history: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': 'Internal server error while loading history'}), 500

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Initialize models
    initialize_models()

    # Start server
    host = config['server']['host']
    port = config['server']['port']
    debug = config['server']['debug']

    print(f"🌟 QuantumBaes Backend starting on http://{host}:{port}")
    print(f"📝 Update model paths in config.yaml")
    print(f"📁 Place your .pt files in the models/ directory")

    app.run(host=host, port=port, debug=debug)
