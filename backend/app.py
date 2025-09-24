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
from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename
import time
import traceback
import pandas as pd
from core.model_def import HybridModel, ClassicalCNN # Add this
import joblib # Add this
import json # Add this
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Guardian imports - Enhanced system
from guardian import (
    create_guardian_system,
    get_performance_monitor,
    record_analysis_metrics
)
import uuid

# Global guardian components (lazy initialized)
guardian_components = {
    'stt_processor': None,
    'llm_analyzer': None,
    'trust_calculator': None,
    'performance_monitor': None,
    'enhanced': False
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

        # Initialize guardian components if needed (use enhanced system)
        if guardian_components['stt_processor'] is None:
            try:
                system = create_guardian_system(config)
                guardian_components.update(system)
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
    """Enhanced health check for guardian services with detailed diagnostics."""
    try:
        # Initialize guardian system if needed
        if guardian_components['stt_processor'] is None:
            try:
                system = create_guardian_system(config)
                guardian_components.update(system)
            except Exception as e:
                return jsonify({
                    'status': 'error',
                    'error': 'Failed to initialize guardian system',
                    'details': str(e)
                }), 500

        health_status = {
            'status': 'healthy',
            'enhanced_mode': guardian_components['enhanced'],
            'components': {}
        }

        # Check STT Processor
        try:
            health_status['components']['stt_processor'] = {
                'status': 'healthy',
                'available': True
            }
        except Exception as e:
            health_status['components']['stt_processor'] = {
                'status': 'error',
                'available': False,
                'error': str(e)
            }

        # Check LLM Analyzer
        try:
            if hasattr(guardian_components['llm_analyzer'], 'check_health'):
                llm_health = guardian_components['llm_analyzer'].check_health()
                if isinstance(llm_health, dict):
                    health_status['components']['llm_analyzer'] = llm_health
                else:
                    health_status['components']['llm_analyzer'] = {
                        'status': 'healthy' if llm_health else 'error',
                        'available': llm_health
                    }
            else:
                health_status['components']['llm_analyzer'] = {
                    'status': 'healthy',
                    'available': True,
                    'note': 'Legacy analyzer (no detailed health check)'
                }
        except Exception as e:
            health_status['components']['llm_analyzer'] = {
                'status': 'error',
                'available': False,
                'error': str(e)
            }

        # Check Trust Calculator
        try:
            health_status['components']['trust_calculator'] = {
                'status': 'healthy',
                'available': True,
                'type': 'enhanced' if guardian_components['enhanced'] else 'legacy'
            }
        except Exception as e:
            health_status['components']['trust_calculator'] = {
                'status': 'error',
                'available': False,
                'error': str(e)
            }

        # Overall health assessment
        component_statuses = [comp.get('status') for comp in health_status['components'].values()]
        if 'error' in component_statuses:
            health_status['status'] = 'degraded'
            status_code = 503
        else:
            health_status['status'] = 'healthy'
            status_code = 200

        return jsonify(health_status), status_code

    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': 'Health check failed',
            'details': str(e)
        }), 500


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

@app.route('/api/guardian/performance', methods=['GET'])
def guardian_performance():
    """Get performance metrics and system statistics."""
    try:
        performance_monitor = get_performance_monitor()
        summary = performance_monitor.get_performance_summary()
        return jsonify(summary)
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': 'Failed to get performance metrics',
            'details': str(e)
        }), 500


@app.route('/api/guardian/performance/export', methods=['GET'])
def export_performance_metrics():
    """Export performance metrics as JSON."""
    try:
        performance_monitor = get_performance_monitor()
        metrics_json = performance_monitor.export_metrics('json')

        return Response(
            metrics_json,
            mimetype='application/json',
            headers={'Content-Disposition': 'attachment; filename=guardian_metrics.json'}
        )
    except Exception as e:
        return jsonify({
            'error': 'Failed to export metrics',
            'details': str(e)
        }), 500


@app.route('/api/guardian/performance/clear', methods=['POST'])
def clear_performance_metrics():
    """Clear all performance metrics (admin function)."""
    try:
        performance_monitor = get_performance_monitor()
        performance_monitor.clear_metrics()
        return jsonify({'status': 'success', 'message': 'Performance metrics cleared'})
    except Exception as e:
        return jsonify({
            'error': 'Failed to clear metrics',
            'details': str(e)
        }), 500


@app.route('/api/guardian/analyze-text', methods=['POST'])
def analyze_text():
    """
    Direct text analysis endpoint for testing LLM scam detection.
    Bypasses STT and voice authentication, focuses on content analysis only.
    """
    overall_start_time = time.time()
    session_id = str(uuid.uuid4())

    try:
        # Get JSON payload
        if not request.is_json:
            return jsonify({'error': 'Content-Type must be application/json'}), 400
        
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Request body must contain JSON data'}), 400

        # Extract text
        text = data.get('text', '').strip()
        if not text:
            return jsonify({'error': 'Missing "text" field in request body'}), 400

        if len(text) < 10:
            return jsonify({'error': 'Text too short for analysis (minimum 10 characters)'}), 400

        # Initialize guardian system if needed
        if guardian_components['llm_analyzer'] is None:
            try:
                system = create_guardian_system(config)
                guardian_components.update(system)
                logger.info(f"Guardian system initialized - Enhanced: {system['enhanced']}")
            except Exception as e:
                return jsonify({
                    'error': 'Failed to initialize guardian system',
                    'details': str(e),
                    'session_id': session_id
                }), 500

        # Perform LLM analysis
        llm_start = time.time()
        try:
            llm_analysis, llm_time = guardian_components['llm_analyzer'].analyze_transcript(text)
            
            # Extract key metrics
            risk_score = llm_analysis.get('risk_score', 0.0)
            patterns = llm_analysis.get('patterns', [])
            confidence = llm_analysis.get('confidence', 0.5)
            uncertainty = llm_analysis.get('uncertainty', 0.0)
            consensus_score = llm_analysis.get('consensus_score', 1.0)
            models_used = llm_analysis.get('models_used', [])
            
        except Exception as e:
            logger.error(f"LLM analysis failed: {str(e)}")
            llm_analysis = {
                'risk_score': 0.0,
                'patterns': [],
                'confidence': 0.0,
                'uncertainty': 1.0,
                'consensus_score': 0.0,
                'models_used': [],
                'error': str(e)
            }
            risk_score = 0.0
            patterns = []
            confidence = 0.0
            uncertainty = 1.0
            consensus_score = 0.0
            models_used = []
            llm_time = time.time() - llm_start

        # Calculate total processing time
        total_time = time.time() - overall_start_time

        # Record metrics for performance monitoring
        try:
            record_analysis_metrics(
                session_id=session_id,
                total_time=total_time,
                stt_time=0.0,  # No STT in text-only endpoint
                llm_time=llm_time,
                trust_calc_time=0.0,  # No trust calculation in text-only endpoint
                voice_auth_time=0.0,  # No voice authentication
                transcript_length=len(text),
                models_used=models_used,
                ensemble_enabled=guardian_components['enhanced'],
                risk_score=risk_score,
                confidence=confidence,
                uncertainty=uncertainty,
                consensus_score=consensus_score,
                pattern_count=len(patterns),
                high_severity_patterns=len([p for p in patterns if p.get('severity') == 'high']),
                error_occurred='error' in llm_analysis
            )
        except Exception as e:
            logger.warning(f"Failed to record metrics: {str(e)}")

        # Prepare response
        response = {
            'text': text,
            'risk_score': risk_score,
            'patterns': patterns,
            'processing_time': {
                'llm_time': round(llm_time * 1000),  # ms
                'total_time': round(total_time * 1000)  # ms
            },
            'metadata': {
                'session_id': session_id,
                'timestamp': int(time.time()),
                'enhanced_analysis': guardian_components['enhanced'],
                'text_length': len(text)
            }
        }

        # Add enhanced metrics if available
        if guardian_components['enhanced']:
            response.update({
                'confidence': confidence,
                'uncertainty': uncertainty,
                'consensus_score': consensus_score,
                'models_used': models_used,
                'model_details': llm_analysis.get('model_details', []),
                'decision_rationale': llm_analysis.get('decision_rationale', ''),
                'reasoning': llm_analysis.get('reasoning', ''),
                'red_flags': llm_analysis.get('red_flags', []),
                'legitimacy_indicators': llm_analysis.get('legitimacy_indicators', [])
            })

        # Include error information if analysis failed
        if 'error' in llm_analysis:
            response['analysis_error'] = llm_analysis['error']

        return jsonify(response)

    except Exception as e:
        logger.error(f"Error in analyze-text endpoint: {str(e)}")
        traceback.print_exc()

        # Record failed analysis
        try:
            record_analysis_metrics(
                session_id=session_id,
                total_time=time.time() - overall_start_time,
                stt_time=0, llm_time=0, trust_calc_time=0, voice_auth_time=0,
                transcript_length=0, models_used=[], 
                ensemble_enabled=guardian_components.get('enhanced', False),
                risk_score=0, confidence=0, uncertainty=0, consensus_score=0,
                pattern_count=0, high_severity_patterns=0,
                error_occurred=True, error_type="analyze_text_failure"
            )
        except:
            pass  # Don't fail the error response if metrics recording fails

        return jsonify({
            'error': 'Text analysis failed',
            'details': str(e),
            'session_id': session_id
        }), 500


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
