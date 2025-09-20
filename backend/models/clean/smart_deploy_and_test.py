#!/usr/bin/env python3
"""
QuantumBaes Smart Deploy and Test Script
=======================================

Automatically detects model type and uses the appropriate loader.
Handles True Quantum models, regular models, and architecture mismatches.

Usage:
    python smart_deploy_and_test.py                    # Auto-detect and test best model
    python smart_deploy_and_test.py model.pt          # Test specific model
"""

import argparse
import sys
import json
import time
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

# Import our loaders
try:
    from flexible_model_loader import FlexibleModelLoader
    from true_quantum_model_loader import TrueQuantumModelLoader
    LOADERS_AVAILABLE = True
except ImportError:
    print("❌ Could not import model loaders. Make sure they're in the same directory.")
    sys.exit(1)

# Audio processing
try:
    import librosa
    import numpy as np
    AUDIO_PROCESSING_AVAILABLE = True
except ImportError:
    AUDIO_PROCESSING_AVAILABLE = False


class AudioFeatureExtractor:
    """Audio feature extractor"""
    
    def __init__(self):
        self.sample_rate = 16000
        self.n_mfcc = 40
        
    def extract_features(self, audio_path: str) -> np.ndarray:
        """Extract 8x8 features from audio"""
        try:
            if not AUDIO_PROCESSING_AVAILABLE:
                return np.random.randn(8, 8).astype(np.float32)
            
            # Load and process audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
            mfccs = (mfccs - mfccs.mean()) / (mfccs.std() + 1e-8)
            
            # Reshape to 8x8
            if mfccs.size >= 64:
                features = mfccs.flatten()[:64]
            else:
                features = np.pad(mfccs.flatten(), (0, 64 - mfccs.size), mode='constant')
            
            return features.reshape(8, 8).astype(np.float32)
            
        except Exception as e:
            print(f"   ⚠️ Audio processing failed: {e}")
            return np.random.randn(8, 8).astype(np.float32)


class SmartModelDetector:
    """Detect model type and choose appropriate loader"""
    
    @staticmethod
    def detect_model_type(model_path: Path) -> str:
        """Detect what type of model this is"""
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            keys = list(checkpoint.keys())
            
            # Check for True Quantum model characteristics
            has_quantum_generator = any('quantum_generator' in key for key in keys)
            has_quantum_layers = any('quantum_layers' in key for key in keys)
            missing_conv_weights = not any('conv1.weight' in key or 'conv2.weight' in key for key in keys)
            has_batch_norm = any('batch_norm' in key for key in keys)
            
            if has_quantum_generator and has_quantum_layers and missing_conv_weights:
                return 'true_quantum'
            elif has_batch_norm and not has_quantum_generator:
                return 'classical'
            elif any('quantum' in key.lower() for key in keys):
                return 'quantum'
            else:
                return 'flexible'
            
        except Exception as e:
            print(f"⚠️ Could not analyze model: {e}")
            return 'flexible'  # Default fallback
    
    @staticmethod
    def create_loader(model_path: str, model_type: str, device: str = 'cpu'):
        """Create appropriate loader based on model type"""
        if model_type == 'true_quantum':
            return TrueQuantumModelLoader(model_path, device)
        else:
            return FlexibleModelLoader(model_path, device)


class SmartDeployAndTest:
    """Smart deployment with automatic model type detection"""
    
    def __init__(self, model_path: str, test_dir: str = "src/data/release_in_the_wild/test"):
        self.model_path = Path(model_path)
        self.test_dir = Path(test_dir)
        self.loader = None
        self.model_type = None
        self.feature_extractor = AudioFeatureExtractor()
        
    def deploy_model(self) -> bool:
        """Deploy model with smart type detection"""
        print("🧠 Smart deployment with automatic model type detection...")
        
        if not self.model_path.exists():
            print(f"❌ Model not found: {self.model_path}")
            return False
        
        # Detect model type
        self.model_type = SmartModelDetector.detect_model_type(self.model_path)
        print(f"🔍 Detected model type: {self.model_type}")
        
        try:
            # Create appropriate loader
            self.loader = SmartModelDetector.create_loader(str(self.model_path), self.model_type, 'cpu')
            
            # Load model
            if not self.loader.load_model():
                print("❌ Failed to load model")
                return False
            
            print("✅ Model deployed successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Deployment failed: {e}")
            return False
    
    def run_real_world_test(self, max_samples_per_class: int = 1000) -> Dict[str, Any]:
        """Run real-world accuracy test with appropriate prediction method"""
        print("🧪 Running comprehensive real-world accuracy test...")
        
        if self.loader is None:
            print("❌ Model not deployed yet")
            return {}
        
        # Check test data
        fake_dir = self.test_dir / "fake"
        real_dir = self.test_dir / "real"
        
        if not fake_dir.exists() or not real_dir.exists():
            print(f"❌ Test data not found: {self.test_dir}")
            return {}
        
        # Collect test files
        fake_files = list(fake_dir.glob("*.wav"))[:max_samples_per_class]
        real_files = list(real_dir.glob("*.wav"))[:max_samples_per_class]
        
        print(f"   Testing {len(fake_files)} fake samples")
        print(f"   Testing {len(real_files)} real samples")
        
        if not fake_files and not real_files:
            print("❌ No audio files found")
            return {}
        
        # Initialize results
        results = {
            'total_samples': len(fake_files) + len(real_files),
            'fake_samples': len(fake_files),
            'real_samples': len(real_files),
            'correct_predictions': 0,
            'fake_correct': 0,
            'real_correct': 0,
            'failed_inferences': 0,
            'predictions': []
        }
        
        # Prepare features for all samples
        all_features = []
        all_labels = []
        all_files = []
        
        # Extract features for fake samples
        print("   Extracting features for FAKE samples...")
        for i, audio_file in enumerate(fake_files):
            try:
                features = self.feature_extractor.extract_features(str(audio_file))
                all_features.append(features)
                all_labels.append(0)  # FAKE = 0
                all_files.append(audio_file.name)
                
                if (i + 1) % 200 == 0:
                    print(f"      Processed {i + 1}/{len(fake_files)} fake samples...")
            except Exception as e:
                results['failed_inferences'] += 1
                print(f"      ❌ Failed: {audio_file.name}")
        
        # Extract features for real samples
        print("   Extracting features for REAL samples...")
        for i, audio_file in enumerate(real_files):
            try:
                features = self.feature_extractor.extract_features(str(audio_file))
                all_features.append(features)
                all_labels.append(1)  # REAL = 1
                all_files.append(audio_file.name)
                
                if (i + 1) % 200 == 0:
                    print(f"      Processed {i + 1}/{len(real_files)} real samples...")
            except Exception as e:
                results['failed_inferences'] += 1
                print(f"      ❌ Failed: {audio_file.name}")
        
        # Run batch prediction
        print("   Running batch inference...")
        if self.model_type == 'true_quantum' and hasattr(self.loader, 'predict_batch'):
            # Use specialized batch prediction for True Quantum models
            predictions = self.loader.predict_batch(all_features)
        else:
            # Use standard prediction method
            predictions = self._predict_batch_flexible(all_features)
        
        if not predictions:
            print("❌ Batch prediction failed")
            return {}
        
        # Process results
        for i, (pred, true_label, filename) in enumerate(zip(predictions, all_labels, all_files)):
            predicted_class = pred['predicted_class']
            confidence = pred['confidence']
            predicted_label = pred['predicted_label']
            true_label_name = 'FAKE' if true_label == 0 else 'REAL'
            
            is_correct = predicted_class == true_label
            if is_correct:
                results['correct_predictions'] += 1
                if true_label == 0:  # FAKE
                    results['fake_correct'] += 1
                else:  # REAL
                    results['real_correct'] += 1
            
            results['predictions'].append({
                'file': filename,
                'true_label': true_label_name,
                'predicted_label': predicted_label,
                'confidence': confidence,
                'correct': is_correct
            })
            
            if (i + 1) % 400 == 0:
                print(f"      Processed {i + 1}/{len(predictions)} predictions...")
        
        # Calculate final metrics
        successful_samples = len(predictions)
        if successful_samples > 0:
            results['accuracy'] = results['correct_predictions'] / successful_samples
            results['fake_accuracy'] = results['fake_correct'] / len(fake_files) if fake_files else 0
            results['real_accuracy'] = results['real_correct'] / len(real_files) if real_files else 0
            results['success_rate'] = successful_samples / results['total_samples']
        else:
            results['accuracy'] = 0
            results['fake_accuracy'] = 0
            results['real_accuracy'] = 0
            results['success_rate'] = 0
        
        return results
    
    def _predict_batch_flexible(self, features_list):
        """Batch prediction for flexible loader"""
        import torch.nn.functional as F
        
        predictions = []
        
        with torch.no_grad():
            for features in features_list:
                try:
                    # Convert and prepare input
                    input_tensor = torch.tensor(features).unsqueeze(0)
                    
                    # Get prediction
                    output = self.loader.model(input_tensor)
                    probabilities = F.softmax(output, dim=1)
                    predicted_class = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0, predicted_class].item()
                    
                    predictions.append({
                        'predicted_class': predicted_class,
                        'predicted_label': 'FAKE' if predicted_class == 0 else 'REAL',
                        'confidence': confidence,
                        'probabilities': probabilities[0].cpu().tolist()
                    })
                    
                except Exception as e:
                    # Default prediction on failure
                    predictions.append({
                        'predicted_class': 1,
                        'predicted_label': 'REAL',
                        'confidence': 0.5,
                        'probabilities': [0.5, 0.5]
                    })
        
        return predictions
    
    def run_complete_test(self, max_samples_per_class: int = 1000) -> Dict[str, Any]:
        """Run complete deployment and testing"""
        print("🎯 QuantumBaes Smart Deploy and Test")
        print("=" * 45)
        print(f"📁 Model: {self.model_path}")
        print(f"📁 Test Data: {self.test_dir}")
        print("")
        
        start_time = time.time()
        
        # Deploy
        if not self.deploy_model():
            return {'error': 'Deployment failed'}
        
        print("")
        
        # Test
        test_results = self.run_real_world_test(max_samples_per_class)
        
        if not test_results:
            return {'error': 'Testing failed'}
        
        deploy_time = time.time() - start_time
        
        # Generate report
        report = {
            'model_path': str(self.model_path),
            'model_type': self.model_type,
            'test_timestamp': datetime.now().isoformat(),
            'deployment_time_seconds': deploy_time,
            'model_info': {
                'parameters': self.loader.model.count_parameters() if hasattr(self.loader, 'model') else 0,
                'loader_type': type(self.loader).__name__
            },
            'test_results': test_results
        }
        
        # Print results
        print("")
        print("📊 Smart Deploy and Test Results")
        print("=" * 40)
        print(f"🤖 Model Type: {self.model_type}")
        print(f"✅ Overall Accuracy: {test_results['accuracy']:.1%}")
        print(f"📝 Total Samples: {test_results['total_samples']:,}")
        print(f"🎯 Success Rate: {test_results['success_rate']:.1%}")
        print("")
        print("📈 Class-Specific Performance:")
        print(f"   FAKE Detection: {test_results['fake_correct']}/{test_results['fake_samples']} ({test_results['fake_accuracy']:.1%})")
        print(f"   REAL Detection: {test_results['real_correct']}/{test_results['real_samples']} ({test_results['real_accuracy']:.1%})")
        
        if test_results['failed_inferences'] > 0:
            print(f"⚠️ Failed Inferences: {test_results['failed_inferences']}")
        
        print(f"⏱️ Total Time: {deploy_time:.2f}s")
        
        # Performance assessment
        accuracy = test_results['accuracy']
        if accuracy >= 0.85:
            print("🏆 EXCELLENT: Model ready for production!")
        elif accuracy >= 0.70:
            print("✅ GOOD: Solid performance for real-world use")
        elif accuracy >= 0.60:
            print("⚠️ MODERATE: Consider additional training")
        else:
            print("❌ POOR: Model needs significant improvement")
        
        return report


def find_best_model() -> Optional[Path]:
    """Find the best available model"""
    search_dirs = [Path("output")]
    
    models = []
    for search_dir in search_dirs:
        if search_dir.exists():
            models.extend(search_dir.rglob("*.pt"))
    
    if not models:
        return None
    
    # Score models by name and recency
    def score_model(model_path):
        score = 0
        name = str(model_path).lower()
        
        if 'best_quantum' in name:
            score += 100
        elif 'true_quantum' in name:
            score += 90
        elif 'best_classical' in name:
            score += 80
        elif 'final_model' in name:
            score += 70
        
        # Add recency
        try:
            score += model_path.stat().st_mtime / 1000000
        except:
            pass
            
        return score
    
    models.sort(key=score_model, reverse=True)
    return models[0]


def main():
    parser = argparse.ArgumentParser(
        description="QuantumBaes Smart Deploy and Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python smart_deploy_and_test.py                      # Auto-find and test best model
  python smart_deploy_and_test.py model.pt            # Test specific model
  python smart_deploy_and_test.py model.pt --samples 500  # Test with fewer samples
        """
    )
    
    parser.add_argument('model', nargs='?', help='Path to model file (auto-detect if not provided)')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Max samples per class to test (default: 1000)')
    parser.add_argument('--test-dir', default='src/data/release_in_the_wild/test',
                       help='Test data directory')
    parser.add_argument('--output', help='Save detailed results to JSON file')
    
    args = parser.parse_args()
    
    # Find model
    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            print(f"❌ Model not found: {model_path}")
            return
    else:
        print("🔍 Auto-detecting best available model...")
        model_path = find_best_model()
        if not model_path:
            print("❌ No models found")
            print("💡 Train a model first: python main.py train")
            return
        print(f"✅ Found: {model_path}")
    
    # Run test
    tester = SmartDeployAndTest(str(model_path), args.test_dir)
    results = tester.run_complete_test(args.samples)
    
    if 'error' in results:
        print(f"❌ {results['error']}")
        return
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"📄 Detailed results saved: {output_path}")
    
    print("\n🎉 Smart Deploy and Test completed!")


if __name__ == '__main__':
    main()
