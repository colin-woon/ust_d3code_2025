#!/usr/bin/env python3
"""
QuantumBaes Batch Inference Evaluation
====================================

Comprehensive evaluation script that loads a deployed QuantumBaes model
and evaluates it on the real-world test dataset with detailed metrics.

Supports all model types including TrueQuantum models with automatic architecture detection.
Features cached feature extraction for dramatically faster evaluation on repeated runs.

Usage:
    # Basic evaluation
    python batch_inference_evaluation.py --model output/path/production_model.pt
    
    # Use cached features (recommended for speed)
    python batch_inference_evaluation.py --model output/path/production_model.pt --auto-cache
    
    # Use specific cache file
    python batch_inference_evaluation.py --model production_model.pt --feature-cache output/feature_cache/features_test.pt
    
    # Custom configurations
    python batch_inference_evaluation.py --model output/path/production_model.pt --samples 500 --auto-cache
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
from typing import Dict, Any, Tuple, List, Optional
import sys
import json
import time
import pickle
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, roc_auc_score,
    balanced_accuracy_score
)
import warnings
warnings.filterwarnings('ignore')

# Ensure core modules are importable (match training environment)
sys.path.insert(0, str(Path(__file__).parent / "core"))
from core.data.features import AudioFeatureExtractor

# Configure logging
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


class TrainingCompatibleFeatureExtractor:
    """Feature extractor aligned with training pipeline (16x16 at 16kHz)."""

    def __init__(self, config: Dict[str, Any] = None):
        # Match training defaults from core.data.features.DEFAULT_FEATURE_CONFIG
        self.cfg = config or {
            'sample_rate': 16000,
            'n_mfcc': 40,
            'n_fft': 2048,
            'hop_length': 512,
            'max_length': 400,
            'extract_spectral': True,
            'extract_chroma': True,
            'extract_contrast': True,
            'extract_rms': True,
        }
        self.extractor = AudioFeatureExtractor(self.cfg)

    def extract_cnn_features(self, audio_path: str) -> np.ndarray:
        try:
            # Load audio (limit to 30s, 16kHz to match training)
            audio, sr = librosa.load(audio_path, sr=self.cfg['sample_rate'], duration=30.0)
            if audio.size == 0:
                return np.zeros((16, 16), dtype=np.float32)

            # Normalize amplitude as in training
            max_abs = np.max(np.abs(audio))
            if max_abs > 0:
                audio = audio / max_abs

            # Use training extractor to produce 16x16 features
            features_16x16 = self.extractor.extract_cnn_features(audio, sr)
            # Safety: replace NaN/inf
            features_16x16 = np.nan_to_num(features_16x16, nan=0.0, posinf=0.0, neginf=0.0)
            return features_16x16.astype(np.float32)
        except Exception as e:
            logger.warning(f"⚠️ Error extracting features from {Path(audio_path).name}: {e}")
            return np.zeros((16, 16), dtype=np.float32)


class CachedFeatureExtractor:
    """Feature extractor that can load from cached files or fallback to real-time extraction."""

    def __init__(self, cache_path: Optional[str] = None, config: Dict[str, Any] = None):
        """
        Initialize cached feature extractor.
        
        Args:
            cache_path: Path to cached features (.pkl or .pt file)
            config: Configuration dictionary for fallback extraction
        """
        self.cache_path = cache_path
        self.cache = None
        self.file_to_index_map = {}
        self.fallback_extractor = None
        
        # Initialize fallback extractor
        if config is not None:
            self.fallback_extractor = TrainingCompatibleFeatureExtractor(config)
        
        # Load cache if provided
        if cache_path:
            self._load_cache()
    
    def _load_cache(self):
        """Load feature cache from disk."""
        cache_path = Path(self.cache_path)
        
        if not cache_path.exists():
            logger.warning(f"⚠️ Cache file not found: {cache_path}")
            return
        
        try:
            start_time = time.time()
            
            if cache_path.suffix == '.pt':
                # Load PyTorch format (faster)
                logger.info(f"📥 Loading optimized feature cache from {cache_path}")
                cache_data = torch.load(cache_path, map_location='cpu')
            elif cache_path.suffix == '.pkl':
                # Load pickle format (legacy)
                logger.info(f"📥 Loading legacy feature cache from {cache_path}")
                with open(cache_path, 'rb') as f:
                    cache_data = pickle.load(f)
            else:
                logger.error(f"❌ Unsupported cache format: {cache_path.suffix}")
                return
            
            # Handle different cache formats
            if isinstance(cache_data, dict):
                if all(isinstance(k, int) for k in cache_data.keys()):
                    # Index-based cache (from training dataset)
                    self.cache = cache_data
                    logger.info(f"✅ Loaded index-based cache: {len(cache_data)} features")
                elif all(isinstance(k, str) for k in cache_data.keys()):
                    # File path-based cache (from precompute script)
                    self.cache = {}
                    for rel_path, features in cache_data.items():
                        # Convert relative paths to just filenames for matching
                        filename = Path(rel_path).name
                        if isinstance(features, torch.Tensor):
                            self.cache[filename] = features.cpu()
                        else:
                            self.cache[filename] = torch.tensor(features, dtype=torch.float32)
                    logger.info(f"✅ Loaded path-based cache: {len(self.cache)} features")
                else:
                    logger.error(f"❌ Unknown cache key format")
                    return
            else:
                logger.error(f"❌ Expected dict cache format, got {type(cache_data)}")
                return
            
            load_time = time.time() - start_time
            logger.info(f"⚡ Cache loaded in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ Failed to load cache: {e}")
            self.cache = None
    
    def extract_cnn_features(self, audio_path: str) -> np.ndarray:
        """
        Extract features from cache or fallback to real-time extraction.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Feature array (16x16 for CNN)
        """
        # Try to get from cache first
        if self.cache is not None:
            filename = Path(audio_path).name
            
            # Try exact filename match
            if filename in self.cache:
                features = self.cache[filename]
                if isinstance(features, torch.Tensor):
                    return features.detach().cpu().numpy()
                else:
                    return np.array(features, dtype=np.float32)
            
            # Try without extension (some caches might store without extensions)
            filename_no_ext = Path(audio_path).stem
            if filename_no_ext in self.cache:
                features = self.cache[filename_no_ext]
                if isinstance(features, torch.Tensor):
                    return features.detach().cpu().numpy()
                else:
                    return np.array(features, dtype=np.float32)
        
        # Fallback to real-time extraction
        if self.fallback_extractor:
            logger.debug(f"📂 Cache miss for {Path(audio_path).name}, using fallback extraction")
            return self.fallback_extractor.extract_cnn_features(audio_path)
        else:
            logger.warning(f"⚠️ No fallback extractor available for {Path(audio_path).name}")
            return np.zeros((16, 16), dtype=np.float32)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about the loaded cache."""
        if self.cache is None:
            return {'loaded': False}
        
        return {
            'loaded': True,
            'total_features': len(self.cache),
            'cache_keys_sample': list(list(self.cache.keys())[:5]),  # Show first 5 keys as example
            'feature_shape': next(iter(self.cache.values())).shape if self.cache else None
        }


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
    
    def __init__(self, model: nn.Module, model_config: Dict[str, Any], device: torch.device, 
                 feature_cache_path: Optional[str] = None):
        self.model = model
        self.model_config = model_config
        self.device = device
        
        # Initialize feature extractor (cached or standard)
        if feature_cache_path:
            logger.info(f"🗂️ Using cached feature extraction from: {feature_cache_path}")
            self.feature_extractor = CachedFeatureExtractor(
                cache_path=feature_cache_path,
                config={
                    'sample_rate': 16000,
                    'n_mfcc': 40,
                    'n_fft': 2048,
                    'hop_length': 512,
                    'max_length': 400,
                    'extract_spectral': True,
                    'extract_chroma': True,
                    'extract_contrast': True,
                    'extract_rms': True,
                }
            )
            
            # Log cache statistics
            cache_stats = self.feature_extractor.get_cache_stats()
            if cache_stats['loaded']:
                logger.info(f"✅ Cache loaded: {cache_stats['total_features']} features")
                if cache_stats.get('feature_shape'):
                    logger.info(f"   📏 Feature shape: {cache_stats['feature_shape']}")
                if cache_stats.get('cache_keys_sample'):
                    logger.info(f"   📝 Sample keys: {cache_stats['cache_keys_sample']}")
            else:
                logger.warning("⚠️ Cache not loaded, falling back to real-time extraction")
        else:
            logger.info("🎵 Using real-time feature extraction")
            self.feature_extractor = TrainingCompatibleFeatureExtractor()
        
        self.results = {
            'predictions': [],
            'ground_truth': [],
            'files': [],
            'probabilities': [],
            'logits': [],
            'processing_times': [],
            'failed_files': []
        }
        
        # Bias correction settings
        self.calibrate = False
        self.optimize_threshold = False
        self.inference_threshold = None
    
    def evaluate_dataset(self, dataset_path: Path, max_samples: int = 1000) -> Dict[str, Any]:
        """Evaluate model on real-world dataset"""
        logger.info(f"📊 Starting batch evaluation on: {dataset_path}")
        logger.info(f"📊 Maximum samples: {max_samples}")
        
        # Find audio files
        fake_dir = dataset_path / "fake"
        real_dir = dataset_path / "real"
        
        test_files = []
        
        # Collect fake samples (FAKE=0 to match training LabelEncoder order)
        if fake_dir.exists():
            fake_files = list(fake_dir.glob("*.wav"))
            if len(fake_files) > max_samples // 2:
                fake_files = fake_files[:max_samples // 2]
            test_files.extend([(f, 0, 'FAKE') for f in fake_files])
            logger.info(f"   📁 Found {len(fake_files)} fake samples")
        
        # Collect real samples (REAL=1)
        if real_dir.exists():
            real_files = list(real_dir.glob("*.wav"))
            if len(real_files) > max_samples // 2:
                real_files = real_files[:max_samples // 2]
            test_files.extend([(f, 1, 'REAL') for f in real_files])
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
                        
                        # Store raw logits for calibration
                        logits_np = logits[0].detach().cpu().tolist()
                        self.results['logits'].append(logits_np)
                        
                        # Apply threshold if specified
                        prob = probabilities[0]
                        p_fake = prob[0].item()  # Probability of FAKE (class 0)
                        
                        if self.inference_threshold is not None:
                            predicted_class = 0 if p_fake >= self.inference_threshold else 1
                        else:
                            predicted_class = torch.argmax(prob, dim=0).item()
                    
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
    
    def _temperature_scale(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        """Find optimal temperature for probability calibration using grid search"""
        temperatures = np.linspace(0.5, 5.0, 20)
        best_T, best_nll = 1.0, float('inf')
        
        for T in temperatures:
            try:
                scaled_logits = torch.tensor(logits / T, dtype=torch.float32)
                log_probs = F.log_softmax(scaled_logits, dim=1)
                nll = -log_probs[range(len(scaled_logits)), torch.tensor(y_true)].mean().item()
                
                if nll < best_nll:
                    best_nll, best_T = nll, T
            except Exception:
                continue
                
        logger.info(f"🌡️ Optimal temperature: {best_T:.3f} (NLL: {best_nll:.4f})")
        return best_T
    
    def _threshold_sweep(self, y_true: np.ndarray, p_fake: np.ndarray) -> Dict[str, Any]:
        """Find optimal thresholds for different metrics"""
        thresholds = np.linspace(0.05, 0.95, 19)
        best_results = {
            'by_balanced_accuracy': {'threshold': 0.5, 'score': 0.0, 'metrics': {}},
            'by_f1_macro': {'threshold': 0.5, 'score': 0.0, 'metrics': {}},
            'by_f1_real': {'threshold': 0.5, 'score': 0.0, 'metrics': {}}
        }
        
        for t in thresholds:
            y_pred = np.where(p_fake >= t, 0, 1)  # 0=FAKE, 1=REAL
            
            # Calculate metrics
            bal_acc = balanced_accuracy_score(y_true, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average=None, zero_division=0
            )
            macro_f1 = f1.mean()
            
            # Store detailed metrics for this threshold
            threshold_metrics = {
                'balanced_accuracy': bal_acc,
                'macro_f1': macro_f1,
                'fake_precision': precision[0] if len(precision) > 0 else 0,
                'fake_recall': recall[0] if len(recall) > 0 else 0,
                'fake_f1': f1[0] if len(f1) > 0 else 0,
                'real_precision': precision[1] if len(precision) > 1 else 0,
                'real_recall': recall[1] if len(recall) > 1 else 0,
                'real_f1': f1[1] if len(f1) > 1 else 0
            }
            
            # Update best results
            if bal_acc > best_results['by_balanced_accuracy']['score']:
                best_results['by_balanced_accuracy'] = {
                    'threshold': t, 'score': bal_acc, 'metrics': threshold_metrics
                }
            
            if macro_f1 > best_results['by_f1_macro']['score']:
                best_results['by_f1_macro'] = {
                    'threshold': t, 'score': macro_f1, 'metrics': threshold_metrics
                }
            
            if len(f1) > 1 and f1[1] > best_results['by_f1_real']['score']:
                best_results['by_f1_real'] = {
                    'threshold': t, 'score': f1[1], 'metrics': threshold_metrics
                }
        
        return best_results
    
    def _calculate_metrics(self) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics with bias correction analysis"""
        if len(self.results['predictions']) == 0:
            return {'error': 'No successful predictions to evaluate'}
        
        y_true = np.array(self.results['ground_truth'])
        y_pred = np.array(self.results['predictions'])
        y_prob = np.array(self.results['probabilities'])
        logits = np.array(self.results['logits']) if self.results['logits'] else None
        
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
                # Compute AUC with FAKE as positive class (align with label 0)
                y_true_fake = 1 - y_true  # FAKE=1, REAL=0 for roc_auc
                auc_score = roc_auc_score(y_true_fake, y_prob[:, 0])
            else:
                auc_score = None
        except Exception:
            auc_score = None
        
        # Processing time statistics
        avg_processing_time = np.mean(self.results['processing_times'])
        
        # Bias correction analysis
        analysis = {}
        calibrated_probs = y_prob.copy()
        
        # Temperature scaling (if enabled and logits available)
        if self.calibrate and logits is not None and logits.size > 0:
            try:
                T = self._temperature_scale(logits, y_true)
                scaled_logits = torch.tensor(logits / T, dtype=torch.float32)
                calibrated_probs = F.softmax(scaled_logits, dim=1).numpy()
                analysis['temperature_scaling'] = {
                    'temperature': float(T),
                    'applied': True
                }
                logger.info(f"🌡️ Applied temperature scaling: T={T:.3f}")
            except Exception as e:
                logger.warning(f"Temperature scaling failed: {e}")
                analysis['temperature_scaling'] = {'applied': False, 'error': str(e)}
        
        # Threshold optimization (if enabled)
        if self.optimize_threshold:
            try:
                p_fake = calibrated_probs[:, 0]  # Probability of FAKE (class 0)
                threshold_results = self._threshold_sweep(y_true, p_fake)
                analysis['threshold_optimization'] = threshold_results
                
                # Log recommendations
                best_bal = threshold_results['by_balanced_accuracy']
                best_f1 = threshold_results['by_f1_macro']
                best_real = threshold_results['by_f1_real']
                
                logger.info(f"🎯 Threshold Optimization Results:")
                logger.info(f"   Best Balanced Accuracy: τ={best_bal['threshold']:.3f} → {best_bal['score']:.1%}")
                logger.info(f"   Best Macro F1: τ={best_f1['threshold']:.3f} → {best_f1['score']:.3f}")
                logger.info(f"   Best REAL F1: τ={best_real['threshold']:.3f} → {best_real['score']:.3f}")
                
            except Exception as e:
                logger.warning(f"Threshold optimization failed: {e}")
                analysis['threshold_optimization'] = {'error': str(e)}
        
        # Calculate additional fairness metrics
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
        
        # Detailed results
        metrics = {
            'overview': {
                'total_samples': len(self.results['predictions']),
                'failed_samples': len(self.results['failed_files']),
                'success_rate': len(self.results['predictions']) / (len(self.results['predictions']) + len(self.results['failed_files'])),
                'accuracy': accuracy,
                'balanced_accuracy': balanced_acc,
                'precision_macro': precision,
                'recall_macro': recall,
                'f1_macro': f1,
                'auc_score': auc_score,
                'avg_processing_time': avg_processing_time,
                'bias_analysis': {
                    'fake_prediction_rate': (y_pred == 0).mean(),
                    'real_prediction_rate': (y_pred == 1).mean(),
                    'severe_bias_detected': (y_pred == 0).mean() > 0.95 or (y_pred == 1).mean() > 0.95
                }
            },
            'per_class_metrics': {
                'FAKE': {
                    'precision': precision_per_class[0] if len(precision_per_class) > 0 else 0,
                    'recall': recall_per_class[0] if len(recall_per_class) > 0 else 0,
                    'f1_score': f1_per_class[0] if len(f1_per_class) > 0 else 0,
                    'support': support[0] if len(support) > 0 else 0
                },
                'REAL': {
                    'precision': precision_per_class[1] if len(precision_per_class) > 1 else 0,
                    'recall': recall_per_class[1] if len(recall_per_class) > 1 else 0,
                    'f1_score': f1_per_class[1] if len(f1_per_class) > 1 else 0,
                    'support': support[1] if len(support) > 1 else 0
                }
            },
            'confusion_matrix': {
                'matrix': cm.tolist(),
                'labels': ['FAKE', 'REAL']
            },
            'detailed_results': {
                'files': self.results['files'],
                'predictions': self.results['predictions'],
                'ground_truth': self.results['ground_truth'],
                'probabilities': self.results['probabilities'],
                'failed_files': self.results['failed_files']
            },
            'bias_correction_analysis': analysis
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
    logger.info(f"   Balanced Accuracy: {overview['balanced_accuracy']:.1%}")
    logger.info(f"   Precision (macro): {overview['precision_macro']:.3f}")
    logger.info(f"   Recall (macro): {overview['recall_macro']:.3f}")
    logger.info(f"   F1-Score (macro): {overview['f1_macro']:.3f}")
    if overview['auc_score']:
        logger.info(f"   ROC AUC: {overview['auc_score']:.3f}")
    
    # Bias detection warning
    bias_info = overview.get('bias_analysis', {})
    if bias_info.get('severe_bias_detected', False):
        fake_rate = bias_info.get('fake_prediction_rate', 0)
        real_rate = bias_info.get('real_prediction_rate', 0)
        logger.info(f"\n⚠️ SEVERE BIAS DETECTED:")
        logger.info(f"   FAKE prediction rate: {fake_rate:.1%}")
        logger.info(f"   REAL prediction rate: {real_rate:.1%}")
        logger.info(f"   🔧 Consider using --optimize-threshold or --calibrate")
    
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
    labels = cm.get('labels', ['FAKE', 'REAL'])
    matrix = cm['matrix']
    # Rows: true labels in order of labels; Columns: predicted labels in same order
    header = f"           {labels[0]:>5} {labels[1]:>5}"
    row0 = f"   {labels[0]:<5}  {matrix[0][0]:4d}  {matrix[0][1]:4d}"
    row1 = f"   {labels[1]:<5}  {matrix[1][0]:4d}  {matrix[1][1]:4d}"
    logger.info("             Predicted")
    logger.info(header)
    logger.info(row0)
    logger.info(row1)
    
    # Bias correction recommendations
    if 'bias_correction_analysis' in metrics:
        analysis = metrics['bias_correction_analysis']
        
        if 'threshold_optimization' in analysis:
            logger.info(f"\n🎯 Bias Correction Recommendations:")
            thresh_opt = analysis['threshold_optimization']
            
            if 'by_balanced_accuracy' in thresh_opt:
                best_bal = thresh_opt['by_balanced_accuracy']
                logger.info(f"   Recommended threshold (balanced accuracy): {best_bal['threshold']:.3f}")
                logger.info(f"   Expected balanced accuracy: {best_bal['score']:.1%}")
                
                if 'metrics' in best_bal:
                    m = best_bal['metrics']
                    logger.info(f"   Expected REAL recall: {m.get('real_recall', 0):.1%}")
                    logger.info(f"   Expected FAKE recall: {m.get('fake_recall', 0):.1%}")
            
            logger.info(f"\n💡 Usage: --threshold {thresh_opt['by_balanced_accuracy']['threshold']:.3f}")
        
        if analysis.get('temperature_scaling', {}).get('applied', False):
            temp = analysis['temperature_scaling']['temperature']
            logger.info(f"\n🌡️ Temperature scaling applied: T={temp:.3f}")
    
    # Performance assessment
    logger.info(f"\n🚀 Performance Assessment:")
    accuracy = overview['accuracy']
    balanced_acc = overview['balanced_accuracy']
    f1 = overview['f1_macro']
    
    # Use balanced accuracy for fairer assessment
    primary_metric = balanced_acc
    
    if primary_metric >= 0.9 and f1 >= 0.9:
        logger.info("   ✅ EXCELLENT: Model performs exceptionally well!")
    elif primary_metric >= 0.8 and f1 >= 0.8:
        logger.info("   ✅ VERY GOOD: Model performs very well!")
    elif primary_metric >= 0.7 and f1 >= 0.7:
        logger.info("   ✅ GOOD: Model performs adequately!")
    elif primary_metric >= 0.6 and f1 >= 0.6:
        logger.info("   ⚠️ FAIR: Model performance is acceptable but could be improved")
    else:
        logger.info("   ❌ POOR: Model performance needs significant improvement")
        
        # Additional guidance for poor performance
        if bias_info.get('severe_bias_detected', False):
            logger.info("   🔧 BIAS DETECTED: Try threshold optimization to improve performance")
    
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
  
  # Use cached features for faster evaluation
  python batch_inference_evaluation.py --model production_model.pt --auto-cache
  
  # Use specific cache file
  python batch_inference_evaluation.py --model production_model.pt --feature-cache output/feature_cache/features_test.pt
  
  # Evaluate with custom sample count
  python batch_inference_evaluation.py --model production_model.pt --samples 500 --auto-cache
  
  # Use custom dataset path
  python batch_inference_evaluation.py --model production_model.pt --dataset-path custom/test/path
  
  # Save detailed results
  python batch_inference_evaluation.py --model production_model.pt --output results.json --auto-cache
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
    parser.add_argument('--threshold', type=float, default=None,
                       help='Probability threshold for FAKE class (0..1). If set, overrides argmax.')
    parser.add_argument('--optimize-threshold', action='store_true',
                       help='Grid-search the best threshold on the evaluation set.')
    parser.add_argument('--calibrate', action='store_true',
                       help='Apply temperature scaling on logits before thresholding.')
    parser.add_argument('--feature-cache', type=str, default=None,
                       help='Path to cached features file (.pkl or .pt format)')
    parser.add_argument('--auto-cache', action='store_true',
                       help='Automatically look for cached features in output/feature_cache/')
    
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
        
        # Determine feature cache path
        feature_cache_path = None
        
        if args.feature_cache:
            # Explicit cache path provided
            cache_path = Path(args.feature_cache)
            if cache_path.exists():
                feature_cache_path = str(cache_path)
                logger.info(f"🗂️ Using explicit cache: {feature_cache_path}")
            else:
                logger.warning(f"⚠️ Cache file not found: {cache_path}")
        
        elif args.auto_cache:
            # Auto-detect cache files
            cache_dir = Path("output/feature_cache")
            if cache_dir.exists():
                # Look for different cache files (prioritize .pt over .pkl)
                cache_candidates = [
                    cache_dir / "features_test.pt",
                    cache_dir / "features_test.pkl", 
                    cache_dir / "features_val.pt",
                    cache_dir / "features_val.pkl",
                    cache_dir / "features_train.pt",
                    cache_dir / "features_train.pkl",
                    cache_dir / "features_cache.pkl"  # Legacy from precompute script
                ]
                
                for candidate in cache_candidates:
                    if candidate.exists():
                        feature_cache_path = str(candidate)
                        logger.info(f"🔍 Auto-detected cache: {feature_cache_path}")
                        break
                
                if not feature_cache_path:
                    logger.info("📂 No cached features found in output/feature_cache/")
            else:
                logger.info("📂 Cache directory not found: output/feature_cache/")
        
        # Load model
        logger.info("\n📥 Loading model...")
        model_loader = AdvancedModelLoader(args.device)
        model, config = model_loader.load_model(str(model_path))
        
        # Create evaluator with cache support
        logger.info("\n🔧 Initializing evaluator...")
        evaluator = BatchEvaluator(model, config, model_loader.device, feature_cache_path)
        
        # Configure bias correction settings
        evaluator.calibrate = bool(args.calibrate)
        evaluator.optimize_threshold = bool(args.optimize_threshold)
        evaluator.inference_threshold = args.threshold
        
        if args.threshold is not None:
            logger.info(f"🎯 Using custom threshold: {args.threshold:.3f}")
        if args.calibrate:
            logger.info(f"🌡️ Temperature scaling enabled")
        if args.optimize_threshold:
            logger.info(f"🔍 Threshold optimization enabled")
        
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
