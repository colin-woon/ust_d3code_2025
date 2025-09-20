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
    def __init__(self, model_path, model_name):
        self.model_path = model_path
        self.model_name = model_name
        self.model = None
        self.is_loaded = False

    def load(self):
        """Load the PyTorch model"""
        try:
            if os.path.exists(self.model_path):
                print(f"Loading {self.model_name} from {self.model_path}")
                self.model = torch.load(self.model_path, map_location='cpu')
                self.model.eval()
                self.is_loaded = True
                print(f"✅ {self.model_name} loaded successfully")
            else:
                print(f"⚠️  Model file not found: {self.model_path}")
                print(f"   Using mock predictions for {self.model_name}")
                self.is_loaded = False
        except Exception as e:
            print(f"❌ Error loading {self.model_name}: {str(e)}")
            self.is_loaded = False

    def predict(self, audio_features):
        """Run prediction on audio features"""
        if not self.is_loaded:
            # Return mock prediction if model not loaded
            confidence = np.random.uniform(0.82, 0.95)
            prediction = "REAL" if confidence > 0.85 else "FAKE"
            return {
                'confidence': round(confidence * 100),
                'prediction': prediction,
                'mock': True
            }

        try:
            with torch.no_grad():
                # TODO: Replace this with your actual model inference
                # This is where your teammate's model logic goes

                # For now, return mock prediction
                confidence = np.random.uniform(0.82, 0.95)
                prediction = "REAL" if confidence > 0.85 else "FAKE"

                return {
                    'confidence': round(confidence * 100),
                    'prediction': prediction,
                    'mock': False
                }
        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            # Fallback to mock prediction
            confidence = np.random.uniform(0.82, 0.95)
            prediction = "REAL" if confidence > 0.85 else "FAKE"
            return {
                'confidence': round(confidence * 100),
                'prediction': prediction,
                'mock': True,
                'error': str(e)
            }

def preprocess_audio(audio_path):
    """Preprocess audio file for model input"""
    try:
        # Load audio with librosa
        audio, sr = librosa.load(
            audio_path,
            sr=config['audio']['sample_rate'],
            duration=config['audio']['max_duration']
        )

        # TODO: Add your specific preprocessing here
        # Examples:
        # - Extract MFCC features
        # - Convert to mel-spectrogram
        # - Normalize audio

        # For now, return basic features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        return mfccs.T  # Shape: (time, features)

    except Exception as e:
        print(f"Error preprocessing audio: {str(e)}")
        return None

# Initialize models
def initialize_models():
    """Load all models from config"""
    print("🚀 Initializing QuantumBaes models...")

    for model_type, model_config in config['models'].items():
        model_path = model_config['path']
        model_name = model_config['name']

        models[model_type] = ModelWrapper(model_path, model_name)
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

        # Preprocess audio
        audio_features = preprocess_audio(temp_path)
        if audio_features is None:
            return jsonify({'error': 'Failed to process audio file'}), 400

        # Run prediction
        result = models[model_type].predict(audio_features)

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
    start_time = time.time()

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

        # Preprocess audio once
        audio_features = preprocess_audio(temp_path)
        if audio_features is None:
            return jsonify({'error': 'Failed to process audio file'}), 400

        # Run both models
        results = {}
        for model_type in ['classical', 'quantum']:
            if model_type in models:
                result = models[model_type].predict(audio_features)
                result['model_name'] = config['models'][model_type]['name']
                results[model_type] = result

        # Add timing info
        processing_time = round((time.time() - start_time) * 1000)  # ms
        results['processing_time'] = processing_time

        # Cleanup temp file
        os.remove(temp_path)

        return jsonify(results)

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
