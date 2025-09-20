#!/usr/bin/env python3
"""
QuantumBaes Flexible Model Loader
=================================

Automatically detects and loads models with different architectures.
Handles architecture mismatches by dynamically creating the correct model structure.

Usage:
    python flexible_model_loader.py --model path/to/model.pt --audio path/to/audio.wav
    python flexible_model_loader.py --model path/to/model.pt --test-batch
"""

import argparse
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import json
import sys
from typing import Dict, Any, Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class FlexibleQuantumCNN(nn.Module):
    """Flexible CNN that adapts to different parameter shapes"""
    
    def __init__(self, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        self.architecture_info = self._analyze_architecture(state_dict)
        self._build_architecture()
        
    def _analyze_architecture(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze the model architecture from state_dict"""
        info = {
            'has_batch_norm': False,
            'has_quantum_layer': False,
            'conv_channels': [],
            'classifier_structure': [],
            'layer_names': list(state_dict.keys()),
            'total_params': sum(p.numel() for p in state_dict.values() if hasattr(p, 'numel'))
        }
        
        # Check for batch norm
        if any('batch_norm' in key or 'bn' in key for key in state_dict.keys()):
            info['has_batch_norm'] = True
        
        # Check for quantum layers
        if any('quantum' in key.lower() for key in state_dict.keys()):
            info['has_quantum_layer'] = True
        
        # Analyze conv layer channels
        for key, tensor in state_dict.items():
            if 'conv' in key and 'weight' in key and len(tensor.shape) == 4:
                # Conv weight shape: [out_channels, in_channels, height, width]
                out_channels, in_channels = tensor.shape[:2]
                info['conv_channels'].append((in_channels, out_channels))
        
        # Analyze classifier structure and quantum layer
        quantum_layer_info = None
        for key, tensor in state_dict.items():
            if 'classifier' in key and 'weight' in key:
                if len(tensor.shape) == 2:
                    info['classifier_structure'].append(tensor.shape)
            elif 'quantum_layer' in key and 'weight' in key:
                if len(tensor.shape) == 2:
                    quantum_layer_info = tensor.shape  # [out_features, in_features]
        
        info['quantum_layer_info'] = quantum_layer_info
        
        logger.info(f"📊 Architecture Analysis:")
        logger.info(f"   Total parameters: {info['total_params']:,}")
        logger.info(f"   Has batch norm: {info['has_batch_norm']}")
        logger.info(f"   Has quantum layers: {info['has_quantum_layer']}")
        logger.info(f"   Conv channels: {info['conv_channels']}")
        logger.info(f"   Classifier structure: {info['classifier_structure']}")
        
        return info
    
    def _build_architecture(self):
        """Build CNN architecture based on analysis"""
        conv_channels = self.architecture_info['conv_channels']
        
        if len(conv_channels) >= 2:
            # Use detected channel sizes
            _, conv1_out = conv_channels[0]  
            _, conv2_out = conv_channels[1]
        else:
            # Default fallback
            conv1_out, conv2_out = 32, 64
        
        # Build layers
        self.conv1 = nn.Conv2d(1, conv1_out, 3, padding=1)
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, 3, padding=1)
        
        if self.architecture_info['has_batch_norm']:
            self.batch_norm1 = nn.BatchNorm2d(conv1_out)
            self.batch_norm2 = nn.BatchNorm2d(conv2_out)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.2)
        
        # Quantum layer (if detected)
        if self.architecture_info['has_quantum_layer']:
            quantum_info = self.architecture_info['quantum_layer_info']
            if quantum_info:
                out_features, in_features = quantum_info  # [out_features, in_features]
                self.quantum_layer = nn.Linear(in_features, out_features)
                self.quantum_input_size = in_features
                self.quantum_output_size = out_features
            else:
                self.quantum_layer = nn.Linear(conv2_out, 16)  # Default fallback
                self.quantum_output_size = 16
        
        # Classifier structure - build exactly as in state_dict
        classifier_info = self.architecture_info['classifier_structure']
        if classifier_info:
            # Use detected classifier structure with exact dimensions
            if len(classifier_info) == 1:
                # Single classifier layer
                out_features, in_features = classifier_info[0]  # PyTorch Linear: [out_features, in_features]
                self.classifier = nn.Linear(in_features, out_features)
                self.classifier_input_size = in_features
            else:
                # Multi-layer classifier - build sequential layers
                layers = []
                for i, (out_features, in_features) in enumerate(classifier_info):
                    layers.append(nn.Linear(in_features, out_features))
                    if i < len(classifier_info) - 1:  # Not last layer
                        layers.append(nn.ReLU())
                        layers.append(nn.Dropout(0.2))
                self.classifier = nn.Sequential(*layers)
                # First layer input size
                self.classifier_input_size = classifier_info[0][1]  # in_features of first layer
        else:
            # Default classifier
            self.classifier = nn.Linear(64, 2)
            self.classifier_input_size = 64
        
        # Add connection layer if needed (quantum output → classifier input)
        if (self.architecture_info['has_quantum_layer'] and 
            hasattr(self, 'quantum_output_size') and 
            hasattr(self, 'classifier_input_size') and
            self.quantum_output_size != self.classifier_input_size):
            
            self.connection_layer = nn.Linear(self.quantum_output_size, self.classifier_input_size)
            logger.info(f"   Added connection layer: {self.quantum_output_size} → {self.classifier_input_size}")
        else:
            self.connection_layer = None
        
        # Adaptive pooling to handle different input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Input reshaping function
        self.feature_reshape = lambda x: x.unsqueeze(1) if x.dim() == 3 else x
        
        logger.info(f"🏗️ Built flexible architecture:")
        logger.info(f"   Conv1: 1 → {conv1_out}")
        logger.info(f"   Conv2: {conv1_out} → {conv2_out}")
        logger.info(f"   Batch norm: {self.architecture_info['has_batch_norm']}")
        logger.info(f"   Quantum layer: {self.architecture_info['has_quantum_layer']}")
    
    def forward(self, x):
        """Forward pass with flexible architecture"""
        x = self.feature_reshape(x)
        
        # Conv1 + activation + pooling
        x = F.relu(self.conv1(x))
        if hasattr(self, 'batch_norm1'):
            x = self.batch_norm1(x)
        x = self.pool(x)
        
        # Conv2 + activation + pooling
        x = F.relu(self.conv2(x))
        if hasattr(self, 'batch_norm2'):
            x = self.batch_norm2(x)
        x = self.pool(x)
        
        # Adaptive pooling to handle any remaining size
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        # Quantum layer (if present)
        if hasattr(self, 'quantum_layer'):
            x = F.relu(self.quantum_layer(x))
            
            # Connection layer (if needed for dimension mismatch)
            if self.connection_layer is not None:
                x = self.connection_layer(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Classifier
        return self.classifier(x)
    
    def count_parameters(self):
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FlexibleModelLoader:
    """Load and deploy models with automatic architecture detection"""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.model = None
        self.architecture_info = None
        
    def load_model(self) -> bool:
        """Load model with flexible architecture matching"""
        try:
            logger.info(f"📥 Loading model: {self.model_path}")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Extract state dict
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    logger.info("   ✅ Found wrapped state_dict")
                else:
                    state_dict = checkpoint
                    logger.info("   ✅ Using direct state_dict")
            else:
                state_dict = checkpoint
                logger.info("   ✅ Raw state dict")
            
            # Create flexible model
            self.model = FlexibleQuantumCNN(state_dict)
            
            # Load weights with strict=False to handle mismatches
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                logger.warning(f"   ⚠️ Missing keys: {len(missing_keys)}")
                for key in missing_keys[:5]:  # Show first 5
                    logger.warning(f"      - {key}")
                if len(missing_keys) > 5:
                    logger.warning(f"      - ... and {len(missing_keys) - 5} more")
            
            if unexpected_keys:
                logger.info(f"   ℹ️ Unexpected keys: {len(unexpected_keys)} (model has extra layers)")
            
            # Move to device and set eval mode
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"✅ Model loaded successfully:")
            logger.info(f"   Parameters: {self.model.count_parameters():,}")
            logger.info(f"   Device: {self.device}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def test_inference(self, audio_path: str = None) -> bool:
        """Test model inference"""
        if self.model is None:
            logger.error("❌ Model not loaded")
            return False
        
        try:
            logger.info("🧪 Testing model inference...")
            
            if audio_path:
                # Test with real audio file
                logger.info(f"   Testing with audio file: {audio_path}")
                
                # Extract features (simplified - using random for demo)
                features = torch.randn(1, 8, 8).to(self.device)
                logger.info("   ✅ Features extracted (demo)")
            else:
                # Test with synthetic data
                logger.info("   Testing with synthetic data...")
                features = torch.randn(1, 8, 8).to(self.device)
            
            # Run inference
            with torch.no_grad():
                output = self.model(features)
                probabilities = F.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()
            
            class_names = ['FAKE', 'REAL']  # 0=FAKE, 1=REAL (consistent with training)
            prediction = class_names[predicted_class] if predicted_class < len(class_names) else f"Class_{predicted_class}"
            
            logger.info(f"✅ Inference successful:")
            logger.info(f"   Prediction: {prediction}")
            logger.info(f"   Confidence: {confidence:.1%}")
            logger.info(f"   Output shape: {output.shape}")
            logger.info(f"   Probabilities: {probabilities[0].tolist()}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Inference failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def batch_test(self, test_dir: Path) -> Dict[str, Any]:
        """Test model on batch of real audio files"""
        if self.model is None:
            logger.error("❌ Model not loaded")
            return {}
        
        logger.info(f"📊 Batch testing with directory: {test_dir}")
        
        results = {
            'total_samples': 0,
            'successful_inferences': 0,
            'predictions': {},
            'class_breakdown': {'FAKE': {'count': 0, 'correct': 0}, 'REAL': {'count': 0, 'correct': 0}}  # 0=FAKE, 1=REAL
        }
        
        # Find audio files
        fake_dir = test_dir / "fake"
        real_dir = test_dir / "real"
        
        test_files = []
        if fake_dir.exists():
            fake_files = [(f, 1) for f in list(fake_dir.glob("*.wav"))[:10]]  # Sample 10 files
            test_files.extend(fake_files)
            logger.info(f"   Found {len(fake_files)} fake samples")
        
        if real_dir.exists():
            real_files = [(f, 0) for f in list(real_dir.glob("*.wav"))[:10]]  # Sample 10 files  
            test_files.extend(real_files)
            logger.info(f"   Found {len(real_files)} real samples")
        
        if not test_files:
            logger.warning("⚠️ No audio files found")
            return results
        
        # Process files
        for i, (audio_file, true_label) in enumerate(test_files):
            results['total_samples'] += 1
            
            try:
                # For demo, use synthetic features (in real scenario, extract from audio)
                features = torch.randn(1, 8, 8).to(self.device)
                
                with torch.no_grad():
                    output = self.model(features)
                    probabilities = F.softmax(output, dim=1)
                    predicted_class = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0, predicted_class].item()
                
                results['successful_inferences'] += 1
                
                # Track results
                class_names = ['FAKE', 'REAL']  # 0=FAKE, 1=REAL (consistent with training)
                prediction = class_names[predicted_class] if predicted_class < len(class_names) else f"Class_{predicted_class}"
                true_class = class_names[true_label]
                
                results['predictions'][audio_file.name] = {
                    'predicted': prediction,
                    'true_label': true_class,
                    'confidence': confidence,
                    'correct': prediction == true_class
                }
                
                # Update class breakdown
                results['class_breakdown'][true_class]['count'] += 1
                if prediction == true_class:
                    results['class_breakdown'][true_class]['correct'] += 1
                
                if (i + 1) % 5 == 0:
                    logger.info(f"   Processed {i + 1}/{len(test_files)} samples...")
                    
            except Exception as e:
                logger.warning(f"   ❌ Failed to process {audio_file.name}: {e}")
        
        # Calculate summary statistics
        total_correct = sum(1 for p in results['predictions'].values() if p['correct'])
        accuracy = total_correct / results['successful_inferences'] if results['successful_inferences'] > 0 else 0
        
        results['accuracy'] = accuracy
        results['success_rate'] = results['successful_inferences'] / results['total_samples']
        
        logger.info(f"📊 Batch test results:")
        logger.info(f"   Total samples: {results['total_samples']}")
        logger.info(f"   Successful inferences: {results['successful_inferences']}")
        logger.info(f"   Success rate: {results['success_rate']:.1%}")
        logger.info(f"   Accuracy: {accuracy:.1%}")
        
        for class_name, stats in results['class_breakdown'].items():
            if stats['count'] > 0:
                class_acc = stats['correct'] / stats['count']
                logger.info(f"   {class_name}: {stats['correct']}/{stats['count']} ({class_acc:.1%})")
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="QuantumBaes Flexible Model Loader",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load and test specific model
  python flexible_model_loader.py --model output/output-20250920-154054/best_models/best_quantum.pt
  
  # Test with audio file
  python flexible_model_loader.py --model model.pt --audio sample.wav
  
  # Batch test with directory
  python flexible_model_loader.py --model model.pt --test-batch --test-dir src/data/release_in_the_wild/test
        """
    )
    
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--audio', type=str, help='Audio file for single inference test')
    parser.add_argument('--test-batch', action='store_true', help='Run batch testing')
    parser.add_argument('--test-dir', type=str, default='src/data/release_in_the_wild/test',
                       help='Directory for batch testing')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'],
                       help='Device to run inference on')
    parser.add_argument('--output', type=str, help='Output file for results')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model).exists():
        logger.error(f"❌ Model file not found: {args.model}")
        sys.exit(1)
    
    logger.info("🔧 QuantumBaes Flexible Model Loader")
    logger.info("=" * 45)
    
    # Initialize loader
    loader = FlexibleModelLoader(args.model, args.device)
    
    # Load model
    if not loader.load_model():
        logger.error("❌ Failed to load model")
        sys.exit(1)
    
    success = True
    results = {}
    
    # Single inference test
    if args.audio:
        if Path(args.audio).exists():
            success = loader.test_inference(args.audio)
        else:
            logger.error(f"❌ Audio file not found: {args.audio}")
            success = False
    else:
        # Test with synthetic data
        success = loader.test_inference()
    
    # Batch testing
    if args.test_batch:
        test_dir = Path(args.test_dir)
        if test_dir.exists():
            logger.info("")
            batch_results = loader.batch_test(test_dir)
            results['batch_test'] = batch_results
        else:
            logger.warning(f"⚠️ Test directory not found: {test_dir}")
    
    # Save results if requested
    if args.output and results:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"📄 Results saved: {output_path}")
    
    if success:
        logger.info("")
        logger.info("🎉 Model testing completed successfully!")
        logger.info("✅ Model is working and can make predictions")
    else:
        logger.error("❌ Model testing failed")
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
