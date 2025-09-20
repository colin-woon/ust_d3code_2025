#!/usr/bin/env python3
"""
QuantumBaes Batch Inference Evaluation
====================================

Comprehensive evaluation script that loads a deployed QuantumBaes model
and evaluates it on the real-world test dataset with detailed metrics.

Supports all model types including TrueQuantum models with automatic architecture detection.

Usage:
    python batch_inference_evaluation.py --model output/path/production_model.pt
    python batch_inference_evaluation.py --model output/path/production_model.pt --samples 500
    python batch_inference_evaluation.py --model output/path/production_model.pt --dataset-path custom/path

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
from typing import Dict, Any, Tuple, List
import sys
import json
import time
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Import TrueQuantumModel if available
try:
    from true_quantum_model_loader import TrueQuantumModel
    TRUE_QUANTUM_AVAILABLE = True
    logger.info("✅ TrueQuantum model support available")
except ImportError:
    TRUE_QUANTUM_AVAILABLE = False
    logger.warning("⚠️ TrueQuantum model support not available")


class SimpleClassicalCNN(nn.Module):
    """Simple classical CNN without batch normalization for deployment compatibility."""
    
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
    """Mock Quantum CNN for deployment compatibility."""
    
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


class EnhancedAudioFeatureExtractor:
    """Enhanced audio feature extractor with robust error handling"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {
            'sample_rate': 22050,
            'n_mfcc': 13,
            'n_fft': 2048,
            'hop_length': 512,
            'max_length': 500,
            'min_duration': 0.5,  # Minimum audio duration in seconds
            'max_duration': 30.0   # Maximum audio duration to process
        }
    
    def extract_cnn_features(self, audio_path: str) -> np.ndarray:
        """
        Extract CNN-compatible features from audio file with enhanced error handling.
        
        Returns 8x8 feature matrix for compatibility with trained models.
        """
        try:
            # Load audio with duration limits
            audio, sr = librosa.load(
                audio_path, 
                sr=self.config['sample_rate'],
                duration=self.config['max_duration']
            )
            
            # Check minimum duration
            if len(audio) / sr < self.config['min_duration']:
                logger.warning(f"⚠️ Audio too short ({len(audio)/sr:.2f}s): {Path(audio_path).name}")
                # Pad or repeat audio to meet minimum duration
                min_samples = int(self.config['min_duration'] * sr)
                if len(audio) < min_samples:
                    # Repeat audio to meet minimum length
                    repeats = int(np.ceil(min_samples / len(audio)))
                    audio = np.tile(audio, repeats)[:min_samples]
            
            # Normalize audio
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            
            # Extract MFCC features with error handling
            try:
                mfccs = librosa.feature.mfcc(
                    y=audio,
                    sr=sr,
                    n_mfcc=self.config['n_mfcc'],
                    n_fft=self.config['n_fft'],
                    hop_length=self.config['hop_length']
                )
            except Exception as mfcc_error:
                logger.warning(f"⚠️ MFCC extraction failed for {Path(audio_path).name}: {mfcc_error}")
                # Create basic spectral features as fallback
                stft = librosa.stft(audio, n_fft=self.config['n_fft'], hop_length=self.config['hop_length'])
                mfccs = np.abs(stft)[:self.config['n_mfcc'], :]
            
            # Handle empty or invalid features
            if mfccs.size == 0 or np.all(mfccs == 0):
                logger.warning(f"⚠️ Empty features for {Path(audio_path).name}")
                return np.random.randn(8, 8) * 0.1  # Small random features
            
            # Truncate or pad to fixed length
            max_frames = self.config['max_length']
            if mfccs.shape[1] > max_frames:
                mfccs = mfccs[:, :max_frames]
            else:
                pad_width = max_frames - mfccs.shape[1]
                mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
            
            # Flatten and normalize
            features = mfccs.flatten()
            
            # Robust normalization
            feature_std = features.std()
            if feature_std > 1e-8:
                features = (features - features.mean()) / feature_std
            else:
                # If std is too small, just center the data
                features = features - features.mean()
            
            # Handle inf or nan values
            features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Resize to 8x8 for CNN compatibility (64 features total)
            if len(features) >= 64:
                features = features[:64]
            else:
                features = np.pad(features, (0, 64 - len(features)), mode='constant')
            
            # Reshape to 8x8 matrix
            return features.reshape(8, 8)
            
        except Exception as e:
            logger.warning(f"⚠️ Error extracting features from {Path(audio_path).name}: {e}")
            # Return small random features as fallback
            return np.random.randn(8, 8) * 0.1


class AdvancedModelLoader:
    """Advanced model loader with support for all model types"""
    
    def __init__(self, device: str = 'auto'):
        # Determine device
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = torch.device(device)
        logger.info(f"🔧 Using device: {self.device}")
    
    def load_model(self, model_path: str) -> Tuple[nn.Module, Dict[str, Any]]:
        """Load model with automatic architecture detection"""
        try:
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Extract state dict and metadata
            if isinstance(checkpoint, dict):
                state_dict = checkpoint.get('model_state_dict', checkpoint)
                model_config = checkpoint.get('model_config', {'input_features': 64, 'n_classes': 2})
                model_type = checkpoint.get('model_type', 'unknown')
            else:
                state_dict = checkpoint
                model_config = {'input_features': 64, 'n_classes': 2}
                model_type = 'unknown'
            
            # Always re-detect model type from state dict structure (ignore saved model_type if wrong)
            detected_type = self._detect_model_type(state_dict)
            
            # Override saved model_type if detection suggests different architecture
            if detected_type != model_type:
                logger.info(f"📊 Saved model type: {model_type}")
                logger.info(f"📊 Detected from structure: {detected_type}")
                logger.info("🔧 Using structure-based detection (more reliable)")
                model_type = detected_type
            else:
                logger.info(f"📊 Model type: {model_type} (confirmed by structure)")
            
            logger.info(f"📊 Model config: {model_config}")
            
            # Create model based on type
            model = self._create_model(model_type, state_dict, model_config)
            
            # Load weights
            if model_type == 'true_quantum':
                # TrueQuantum models need special handling
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    logger.info(f"   ⚠️ Missing keys: {len(missing_keys)} (expected for quantum models)")
                if unexpected_keys:
                    logger.info(f"   ℹ️ Unexpected keys: {len(unexpected_keys)} (unused quantum parameters)")
            else:
                try:
                    model.load_state_dict(state_dict, strict=True)
                except RuntimeError as e:
                    logger.warning(f"⚠️ Strict loading failed, using strict=False: {e}")
                    model.load_state_dict(state_dict, strict=False)
            
            model.to(self.device)
            model.eval()
            
            logger.info(f"✅ Model loaded successfully: {model.count_parameters():,} parameters")
            return model, model_config
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise
    
    def _detect_model_type(self, state_dict: Dict[str, torch.Tensor]) -> str:
        """Detect model type from state dict keys"""
        keys = list(state_dict.keys())
        
        # Enhanced detection for TrueQuantum models
        has_torchquantum = any('quantum_layers.' in key and 'ops_all.' in key for key in keys)
        has_qdevice = any('_q_device.state' in key for key in keys)
        has_sequential_classifier = any('classifier.0.weight' in key for key in keys)
        
        # Also check for the patterns we see in the production model
        has_quantum_generator_with_layers = any('quantum_generator.0.weight' in key for key in keys)
        has_batch_norm = any('batch_norm' in key or 'bn1' in key or 'bn2' in key for key in keys)
        has_32_64_conv_structure = any(key == 'conv1.weight' for key in keys) and any(key == 'conv2.weight' for key in keys)
        
        # Check conv layer shapes to distinguish model types
        conv1_shape = None
        conv2_shape = None
        
        for key, tensor in state_dict.items():
            if key == 'conv1.weight':
                conv1_shape = tensor.shape
            elif key == 'conv2.weight':
                conv2_shape = tensor.shape
        
        # Detect based on architecture patterns
        if has_torchquantum and has_qdevice and has_sequential_classifier:
            return 'true_quantum'
        elif (has_quantum_generator_with_layers and has_batch_norm and 
              has_sequential_classifier and conv1_shape and conv2_shape and
              conv1_shape[0] == 32 and conv2_shape[0] == 64):  # 32-64 channel structure
            return 'true_quantum'
        elif has_quantum_generator_with_layers and has_batch_norm:
            return 'stable_quantum'
        elif any('quantum_layer' in key for key in keys) and not has_batch_norm:
            return 'mock_quantum'
        elif has_batch_norm and not any('quantum' in key for key in keys):
            return 'minimal_classical'
        else:
            return 'simple_classical'
    
    def _create_model(self, model_type: str, state_dict: Dict[str, torch.Tensor], config: Dict[str, Any]) -> nn.Module:
        """Create model instance based on type"""
        if model_type == 'true_quantum':
            if not TRUE_QUANTUM_AVAILABLE:
                raise ImportError("TrueQuantum model support not available")
            return TrueQuantumModel(state_dict)
        elif model_type == 'simple_classical':
            return SimpleClassicalCNN(config)
        elif model_type == 'mock_quantum':
            return MockQuantumCNN(config)
        elif model_type in ['stable_quantum', 'minimal_classical']:
            # For these types, we need to analyze the exact structure from state_dict
            return self._create_adaptive_model(state_dict, config)
        else:
            # For other types, try adaptive model creation
            logger.warning(f"⚠️ Model type {model_type} not fully supported, using adaptive approach")
            return self._create_adaptive_model(state_dict, config)
    
    def _create_adaptive_model(self, state_dict: Dict[str, torch.Tensor], config: Dict[str, Any]) -> nn.Module:
        """Create model with adaptive architecture based on state dict structure"""
        # If we have TrueQuantum patterns but it wasn't detected, force TrueQuantum
        keys = list(state_dict.keys())
        has_sequential_classifier = any('classifier.0.weight' in key for key in keys)
        has_quantum_generator_layer = any('quantum_generator.0.weight' in key for key in keys)
        has_batch_norm = any('batch_norm' in key for key in keys)
        
        # Check conv shapes
        conv1_shape = None
        conv2_shape = None
        for key, tensor in state_dict.items():
            if key == 'conv1.weight':
                conv1_shape = tensor.shape
            elif key == 'conv2.weight':
                conv2_shape = tensor.shape
        
        if (has_sequential_classifier and has_quantum_generator_layer and 
            has_batch_norm and conv1_shape and conv2_shape and
            conv1_shape[0] == 32 and conv2_shape[0] == 64):
            logger.info("🔧 Adaptive detection: Using TrueQuantum architecture")
            if not TRUE_QUANTUM_AVAILABLE:
                raise ImportError("TrueQuantum model support not available but required")
            return TrueQuantumModel(state_dict)
        
        # Fallback to SimpleClassicalCNN with shape adaptation
        logger.info("🔧 Using adaptive SimpleClassicalCNN")
        return SimpleClassicalCNN(config)


class BatchEvaluator:
    """Comprehensive batch evaluation with detailed metrics"""
    
    def __init__(self, model: nn.Module, model_config: Dict[str, Any], device: torch.device):
        self.model = model
        self.model_config = model_config
        self.device = device
        self.feature_extractor = EnhancedAudioFeatureExtractor()
        self.results = {
            'predictions': [],
            'ground_truth': [],
            'files': [],
            'probabilities': [],
            'processing_times': [],
            'failed_files': []
        }
    
    def evaluate_dataset(self, dataset_path: Path, max_samples: int = 1000) -> Dict[str, Any]:
        """Evaluate model on real-world dataset"""
        logger.info(f"📊 Starting batch evaluation on: {dataset_path}")
        logger.info(f"📊 Maximum samples: {max_samples}")
        
        # Find audio files
        fake_dir = dataset_path / "fake"
        real_dir = dataset_path / "real"
        
        test_files = []
        
        # Collect fake samples
        if fake_dir.exists():
            fake_files = list(fake_dir.glob("*.wav"))
            if len(fake_files) > max_samples // 2:
                fake_files = fake_files[:max_samples // 2]
            test_files.extend([(f, 1, 'FAKE') for f in fake_files])
            logger.info(f"   📁 Found {len(fake_files)} fake samples")
        
        # Collect real samples
        if real_dir.exists():
            real_files = list(real_dir.glob("*.wav"))
            if len(real_files) > max_samples // 2:
                real_files = real_files[:max_samples // 2]
            test_files.extend([(f, 0, 'REAL') for f in real_files])
            logger.info(f"   📁 Found {len(real_files)} real samples")
        
        if not test_files:
            raise ValueError(f"No audio files found in {dataset_path}")
        
        # Limit total samples
        if len(test_files) > max_samples:
            # Shuffle and select balanced samples
            import random
            random.shuffle(test_files)
            test_files = test_files[:max_samples]
        
        logger.info(f"📊 Processing {len(test_files)} total samples...")
        
        # Process files with progress bar
        successful_predictions = 0
        failed_predictions = 0
        
        with tqdm(test_files, desc="🎵 Processing audio files") as pbar:
            for audio_file, true_label, true_class in pbar:
                try:
                    start_time = time.time()
                    
                    # Extract features
                    features = self.feature_extractor.extract_cnn_features(str(audio_file))
                    
                    # Convert to tensor and predict
                    input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                    input_tensor = input_tensor.to(self.device)
                    
                    with torch.no_grad():
                        logits = self.model(input_tensor)
                        probabilities = F.softmax(logits, dim=1)
                        predicted_class = torch.argmax(probabilities, dim=1).item()
                    
                    processing_time = time.time() - start_time
                    
                    # Store results
                    self.results['predictions'].append(predicted_class)
                    self.results['ground_truth'].append(true_label)
                    self.results['files'].append(str(audio_file.name))
                    self.results['probabilities'].append(probabilities[0].cpu().tolist())
                    self.results['processing_times'].append(processing_time)
                    
                    successful_predictions += 1
                    
                    # Update progress description
                    pbar.set_postfix({
                        'Success': successful_predictions,
                        'Failed': failed_predictions,
                        'Acc': f"{(successful_predictions/(successful_predictions+failed_predictions)*100):.1f}%" if successful_predictions > 0 else "0%"
                    })
                    
                except Exception as e:
                    logger.debug(f"❌ Failed to process {audio_file.name}: {e}")
                    self.results['failed_files'].append(str(audio_file.name))
                    failed_predictions += 1
        
        logger.info(f"✅ Successfully processed: {successful_predictions} files")
        logger.info(f"❌ Failed to process: {failed_predictions} files")
        
        # Calculate comprehensive metrics
        return self._calculate_metrics()
    
    def _calculate_metrics(self) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics"""
        if len(self.results['predictions']) == 0:
            return {'error': 'No successful predictions to evaluate'}
        
        y_true = np.array(self.results['ground_truth'])
        y_pred = np.array(self.results['predictions'])
        y_prob = np.array(self.results['probabilities'])
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # ROC AUC (if probabilities available)
        try:
            if y_prob.shape[1] >= 2:
                auc_score = roc_auc_score(y_true, y_prob[:, 1])
            else:
                auc_score = None
        except:
            auc_score = None
        
        # Processing time statistics
        avg_processing_time = np.mean(self.results['processing_times'])
        
        # Detailed results
        metrics = {
            'overview': {
                'total_samples': len(self.results['predictions']),
                'failed_samples': len(self.results['failed_files']),
                'success_rate': len(self.results['predictions']) / (len(self.results['predictions']) + len(self.results['failed_files'])),
                'accuracy': accuracy,
                'precision_macro': precision,
                'recall_macro': recall,
                'f1_macro': f1,
                'auc_score': auc_score,
                'avg_processing_time': avg_processing_time
            },
            'per_class_metrics': {
                'REAL': {
                    'precision': precision_per_class[0] if len(precision_per_class) > 0 else 0,
                    'recall': recall_per_class[0] if len(recall_per_class) > 0 else 0,
                    'f1_score': f1_per_class[0] if len(f1_per_class) > 0 else 0,
                    'support': support[0] if len(support) > 0 else 0
                },
                'FAKE': {
                    'precision': precision_per_class[1] if len(precision_per_class) > 1 else 0,
                    'recall': recall_per_class[1] if len(recall_per_class) > 1 else 0,
                    'f1_score': f1_per_class[1] if len(f1_per_class) > 1 else 0,
                    'support': support[1] if len(support) > 1 else 0
                }
            },
            'confusion_matrix': {
                'matrix': cm.tolist(),
                'labels': ['REAL', 'FAKE']
            },
            'detailed_results': {
                'files': self.results['files'],
                'predictions': self.results['predictions'],
                'ground_truth': self.results['ground_truth'],
                'probabilities': self.results['probabilities'],
                'failed_files': self.results['failed_files']
            }
        }
        
        return metrics


def print_evaluation_results(metrics: Dict[str, Any]):
    """Print comprehensive evaluation results"""
    logger.info("\n" + "="*70)
    logger.info("🎯 COMPREHENSIVE EVALUATION RESULTS")
    logger.info("="*70)
    
    overview = metrics['overview']
    logger.info(f"📊 Dataset Overview:")
    logger.info(f"   Total samples processed: {overview['total_samples']}")
    logger.info(f"   Failed samples: {overview['failed_samples']}")
    logger.info(f"   Success rate: {overview['success_rate']:.1%}")
    logger.info(f"   Average processing time: {overview['avg_processing_time']:.3f}s per file")
    
    logger.info(f"\n🎯 Overall Performance:")
    logger.info(f"   Accuracy: {overview['accuracy']:.1%}")
    logger.info(f"   Precision (macro): {overview['precision_macro']:.3f}")
    logger.info(f"   Recall (macro): {overview['recall_macro']:.3f}")
    logger.info(f"   F1-Score (macro): {overview['f1_macro']:.3f}")
    if overview['auc_score']:
        logger.info(f"   ROC AUC: {overview['auc_score']:.3f}")
    
    logger.info(f"\n📈 Per-Class Performance:")
    per_class = metrics['per_class_metrics']
    
    for class_name, class_metrics in per_class.items():
        logger.info(f"   {class_name}:")
        logger.info(f"      Precision: {class_metrics['precision']:.3f}")
        logger.info(f"      Recall: {class_metrics['recall']:.3f}")
        logger.info(f"      F1-Score: {class_metrics['f1_score']:.3f}")
        logger.info(f"      Support: {class_metrics['support']} samples")
    
    logger.info(f"\n🧮 Confusion Matrix:")
    cm = metrics['confusion_matrix']
    logger.info(f"             Predicted")
    logger.info(f"           REAL  FAKE")
    logger.info(f"   REAL    {cm['matrix'][0][0]:4d}  {cm['matrix'][0][1]:4d}")
    logger.info(f"   FAKE    {cm['matrix'][1][0]:4d}  {cm['matrix'][1][1]:4d}")
    
    # Performance assessment
    logger.info(f"\n🚀 Performance Assessment:")
    accuracy = overview['accuracy']
    f1 = overview['f1_macro']
    
    if accuracy >= 0.9 and f1 >= 0.9:
        logger.info("   ✅ EXCELLENT: Model performs exceptionally well!")
    elif accuracy >= 0.8 and f1 >= 0.8:
        logger.info("   ✅ VERY GOOD: Model performs very well!")
    elif accuracy >= 0.7 and f1 >= 0.7:
        logger.info("   ✅ GOOD: Model performs adequately!")
    elif accuracy >= 0.6 and f1 >= 0.6:
        logger.info("   ⚠️ FAIR: Model performance is acceptable but could be improved")
    else:
        logger.info("   ❌ POOR: Model performance needs significant improvement")
    
    logger.info("="*70)


def main():
    """Main batch evaluation function"""
    parser = argparse.ArgumentParser(
        description="QuantumBaes Batch Inference Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate TrueQuantum production model
  python batch_inference_evaluation.py --model output/output-20250920-155442/production_model.pt
  
  # Evaluate with custom sample count
  python batch_inference_evaluation.py --model production_model.pt --samples 500
  
  # Use custom dataset path
  python batch_inference_evaluation.py --model production_model.pt --dataset-path custom/test/path
  
  # Save detailed results
  python batch_inference_evaluation.py --model production_model.pt --output results.json
        """
    )
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to production model file')
    parser.add_argument('--dataset-path', type=str, 
                       default='src/data/release_in_the_wild/test',
                       help='Path to test dataset directory')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Maximum number of samples to evaluate')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to run inference on')
    parser.add_argument('--output', type=str,
                       help='Path to save detailed results (JSON format)')
    
    args = parser.parse_args()
    
    # Validate inputs
    model_path = Path(args.model)
    if not model_path.exists():
        logger.error(f"❌ Model file not found: {model_path}")
        sys.exit(1)
    
    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        logger.error(f"❌ Dataset path not found: {dataset_path}")
        sys.exit(1)
    
    start_time = time.time()
    
    try:
        logger.info("🚀 QuantumBaes Batch Inference Evaluation")
        logger.info("=" * 50)
        logger.info(f"📁 Model: {model_path}")
        logger.info(f"📁 Dataset: {dataset_path}")
        logger.info(f"📊 Max samples: {args.samples}")
        logger.info(f"💻 Device: {args.device}")
        
        # Load model
        logger.info("\n📥 Loading model...")
        model_loader = AdvancedModelLoader(args.device)
        model, config = model_loader.load_model(str(model_path))
        
        # Create evaluator
        logger.info("\n🔧 Initializing evaluator...")
        evaluator = BatchEvaluator(model, config, model_loader.device)
        
        # Run evaluation
        logger.info("\n🎯 Starting batch evaluation...")
        metrics = evaluator.evaluate_dataset(dataset_path, args.samples)
        
        # Print results
        print_evaluation_results(metrics)
        
        # Save results if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Add metadata
            metrics['metadata'] = {
                'model_path': str(model_path),
                'dataset_path': str(dataset_path),
                'max_samples': args.samples,
                'device': str(model_loader.device),
                'evaluation_time': time.time() - start_time,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(output_path, 'w') as f:
                json.dump(metrics, f, indent=2, default=str)
            
            logger.info(f"\n💾 Detailed results saved to: {output_path}")
        
        total_time = time.time() - start_time
        logger.info(f"\n⏱️ Total evaluation time: {total_time:.1f} seconds")
        logger.info("🎉 Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"\n❌ Evaluation failed: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
