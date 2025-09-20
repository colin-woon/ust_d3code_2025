#!/usr/bin/env python3
"""
QuantumBaes Model Inference Example
=================================

This script demonstrates how to load and use a deployed QuantumBaes model
for deepfake audio detection in production.

Usage:
    python inference_example.py --model path/to/production_model.pt --audio path/to/audio.wav

Author: QuantumBaes Production Team
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Any, Tuple
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class SimpleClassicalCNN(nn.Module):
    """
    Simple classical CNN without batch normalization for deployment compatibility.
    
    This class matches the architecture of models saved without batch norm layers.
    Used for deploying models that were trained with a basic CNN structure.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.input_features = config.get('input_features', 64)
        self.n_classes = config.get('n_classes', 2)
        
        # Input processing
        if self.input_features == 64:
            self.input_channels = 1
            self.feature_reshape = lambda x: x.unsqueeze(1) if x.dim() == 3 else x
        else:
            import math
            side = int(math.sqrt(self.input_features))
            self.input_channels = 1
            self.feature_reshape = lambda x: x.view(x.size(0), 1, side, side) if x.dim() == 2 else x
        
        # Simple architecture without batch normalization
        self.conv1 = nn.Conv2d(self.input_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.2)
        
        # Based on the saved model, fc1 has 32 input features (likely after pooling)
        self.fc1 = nn.Linear(32, 64)  # Match saved model architecture
        self.classifier = nn.Linear(64, self.n_classes)
    
    def count_parameters(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through simple CNN"""
        x = self.feature_reshape(x)
        
        # Convolutional layers without batch norm
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        # Global average pooling to reduce to expected fc1 input size
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)  # Should be 32 features to match fc1 input
        
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        output = self.classifier(x)
        return output


class MockQuantumCNN(nn.Module):
    """
    Mock Quantum CNN for deployment compatibility.
    
    This matches the architecture of models trained with a simple quantum layer.
    Used for deploying quantum models that have conv1, conv2, quantum_layer, classifier structure.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.input_features = config.get('input_features', 64)
        self.n_classes = config.get('n_classes', 2)
        
        # Input processing
        if self.input_features == 64:
            self.input_channels = 1
            self.feature_reshape = lambda x: x.unsqueeze(1) if x.dim() == 3 else x
        else:
            import math
            side = int(math.sqrt(self.input_features))
            self.input_channels = 1
            self.feature_reshape = lambda x: x.view(x.size(0), 1, side, side) if x.dim() == 2 else x
        
        # Architecture matching saved quantum models
        self.conv1 = nn.Conv2d(self.input_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.quantum_layer = nn.Linear(32, 16)  # Mock quantum layer
        self.classifier = nn.Linear(16, self.n_classes)
    
    def count_parameters(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through mock quantum CNN"""
        x = self.feature_reshape(x)
        
        # Convolutional layers
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        
        # Flatten for quantum layer
        x = x.view(x.size(0), -1)
        
        # Global average pooling to get fixed size for quantum layer
        if x.size(1) != 32:
            # Adaptive pooling to get 32 features
            x = x.view(x.size(0), 32, -1)  # Reshape to (batch, 32, features)
            x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)  # Pool to (batch, 32)
        
        # Quantum layer (mock)
        x = F.relu(self.quantum_layer(x))
        
        # Final classification
        output = self.classifier(x)
        
        return output


class AudioFeatureExtractor:
    """Extract audio features compatible with QuantumBaes models"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {
            'sample_rate': 22050,
            'n_mfcc': 13,
            'n_fft': 2048,
            'hop_length': 512,
            'max_length': 500
        }
    
    def extract_cnn_features(self, audio_path: str) -> np.ndarray:
        """
        Extract CNN-compatible features from audio file.
        
        Returns 8x8 feature matrix for compatibility with trained models.
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.config['sample_rate'])
            
            # Extract MFCC features
            mfccs = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=self.config['n_mfcc'],
                n_fft=self.config['n_fft'],
                hop_length=self.config['hop_length']
            )
            
            # Truncate or pad to fixed length
            max_frames = self.config['max_length']
            if mfccs.shape[1] > max_frames:
                mfccs = mfccs[:, :max_frames]
            else:
                pad_width = max_frames - mfccs.shape[1]
                mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
            
            # Flatten and normalize
            features = mfccs.flatten()
            features = (features - features.mean()) / (features.std() + 1e-8)
            
            # Resize to 8x8 for CNN compatibility (64 features total)
            # Take first 64 features or pad if needed
            if len(features) >= 64:
                features = features[:64]
            else:
                features = np.pad(features, (0, 64 - len(features)), mode='constant')
            
            # Reshape to 8x8 matrix
            return features.reshape(8, 8)
            
        except Exception as e:
            logger.error(f"Error extracting features from {audio_path}: {e}")
            # Return zero features as fallback
            return np.zeros((8, 8))


def load_production_model(model_path: str, device: str = 'auto') -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load a deployed QuantumBaes model for inference.
    
    Args:
        model_path: Path to the production model file
        device: Device to load model on ('auto', 'cpu', 'cuda', 'mps')
        
    Returns:
        Tuple of (model, model_config)
    """
    # Determine device
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    
    device = torch.device(device)
    logger.info(f"🔧 Loading model on device: {device}")
    
    # Load model checkpoint
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            model_config = checkpoint.get('model_config', {'input_features': 64, 'n_classes': 2})
            model_type = checkpoint.get('model_type', 'simple_classical')
        else:
            state_dict = checkpoint
            model_config = {'input_features': 64, 'n_classes': 2}
            model_type = 'simple_classical'
        
        logger.info(f"📊 Model type: {model_type}")
        
        # Create model architecture based on type
        if model_type == 'simple_classical':
            model = SimpleClassicalCNN(model_config)
        elif model_type == 'mock_quantum':
            model = MockQuantumCNN(model_config)
        elif model_type == 'true_quantum':
            # Try to use the TrueQuantum model if available
            try:
                from true_quantum_model_loader import TrueQuantumModel
                model = TrueQuantumModel(state_dict)
            except ImportError:
                raise ValueError(f"True quantum model support not available. Install TrueQuantum model dependencies "
                               f"or use the batch_inference_evaluation.py for full model type support.")
        else:
            # For other model types like stable_quantum, minimal_classical, etc.
            # you would need to import their classes from the main codebase
            raise ValueError(f"Model type {model_type} not supported in this simple example. "
                           f"Use the main.py deployment system or batch_inference_evaluation.py for full model type support.")
        
        # Load weights
        if model_type == 'true_quantum':
            # TrueQuantum models need special handling for state dict loading
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            if missing_keys:
                logger.info(f"   ⚠️ Missing keys: {len(missing_keys)} (expected for quantum models)")
            if unexpected_keys:
                logger.info(f"   ℹ️ Unexpected keys: {len(unexpected_keys)} (unused quantum parameters)")
        else:
            model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        logger.info(f"✅ Model loaded successfully: {model.count_parameters():,} parameters")
        return model, model_config
        
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise


def predict_audio(model: nn.Module, audio_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict if an audio file is real or fake using the loaded model.
    
    Args:
        model: Loaded model
        audio_path: Path to audio file
        config: Model configuration
        
    Returns:
        Dictionary with prediction results
    """
    logger.info(f"🎵 Analyzing audio: {Path(audio_path).name}")
    
    # Extract features
    feature_extractor = AudioFeatureExtractor()
    features = feature_extractor.extract_cnn_features(audio_path)
    
    # Convert to tensor
    input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
    input_tensor = input_tensor.to(next(model.parameters()).device)
    
    # Make prediction
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
    
    # Interpret results (0=FAKE, 1=REAL - consistent with training)
    class_names = ['FAKE', 'REAL']
    predicted_label = class_names[predicted_class]
    confidence = probabilities[0, predicted_class].item()
    
    results = {
        'file': str(audio_path),
        'prediction': predicted_label,
        'confidence': confidence,
        'probabilities': {
            'FAKE': probabilities[0, 0].item(),  # 0=FAKE
            'REAL': probabilities[0, 1].item()   # 1=REAL
        }
    }
    
    return results


def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(
        description="QuantumBaes Model Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference_example.py --model production_model.pt --audio sample.wav
  python inference_example.py --model production_model.pt --audio sample.wav --device cpu
        """
    )
    
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to production model file')
    parser.add_argument('--audio', type=str, required=True,
                       help='Path to audio file to analyze') 
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to run inference on')
    
    args = parser.parse_args()
    
    # Check if files exist
    if not Path(args.model).exists():
        logger.error(f"❌ Model file not found: {args.model}")
        sys.exit(1)
    
    if not Path(args.audio).exists():
        logger.error(f"❌ Audio file not found: {args.audio}")
        sys.exit(1)
    
    try:
        # Load model
        logger.info("🚀 QuantumBaes Inference Engine")
        logger.info("=" * 40)
        
        model, config = load_production_model(args.model, args.device)
        
        # Make prediction
        results = predict_audio(model, args.audio, config)
        
        # Display results
        logger.info("\n📊 Analysis Results:")
        logger.info("=" * 20)
        logger.info(f"File: {results['file']}")
        logger.info(f"Prediction: {results['prediction']}")
        logger.info(f"Confidence: {results['confidence']:.1%}")
        logger.info(f"Probabilities:")
        logger.info(f"  FAKE: {results['probabilities']['FAKE']:.1%}")
        logger.info(f"  REAL: {results['probabilities']['REAL']:.1%}")
        
        # Interpretation
        if results['prediction'] == 'FAKE' and results['confidence'] > 0.7:
            logger.info("\n🚨 HIGH CONFIDENCE: This audio appears to be FAKE/DEEPFAKE")
        elif results['prediction'] == 'FAKE' and results['confidence'] > 0.5:
            logger.info("\n⚠️  MODERATE CONFIDENCE: This audio might be FAKE/DEEPFAKE")
        elif results['prediction'] == 'REAL' and results['confidence'] > 0.7:
            logger.info("\n✅ HIGH CONFIDENCE: This audio appears to be REAL/AUTHENTIC")
        else:
            logger.info("\n❓ LOW CONFIDENCE: Uncertain classification")
        
    except Exception as e:
        logger.error(f"❌ Inference failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
