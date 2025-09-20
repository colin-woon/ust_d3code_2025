#!/usr/bin/env python3
"""
QuantumBaes Advanced Inference Engine
====================================

High-performance inference engine for QuantumBaes models with batch processing,
performance monitoring, and comprehensive analysis capabilities.

Features:
- Batch inference processing
- Performance benchmarking
- Model comparison analysis
- Real-world data testing
- Comprehensive reporting

Usage:
    python -m deployment.inference_engine --model path/to/model.pt --test-dir path/to/test/data
    python -m deployment.inference_engine --batch-test --models-dir path/to/models
    
Author: QuantumBaes Production Team
"""

import argparse
import logging
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional, Union
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from collections import defaultdict

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, classification_report
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Single inference result"""
    file_path: str
    true_label: Optional[int]
    predicted_label: int
    confidence: float
    probabilities: List[float]
    inference_time: float
    features_extraction_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchInferenceResult:
    """Batch inference results with comprehensive metrics"""
    model_name: str
    model_type: str
    total_samples: int
    successful_inferences: int
    failed_inferences: int
    total_time: float
    avg_inference_time: float
    
    # Performance metrics (if labels available)
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    auc_score: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    
    # Class-specific metrics
    class_metrics: Optional[Dict[str, Dict[str, float]]] = None
    
    # Individual results
    individual_results: List[InferenceResult] = None
    
    def __post_init__(self):
        if self.individual_results is None:
            self.individual_results = []
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelComparisonResult:
    """Results from comparing multiple models"""
    comparison_name: str
    models_compared: List[str]
    test_dataset: str
    total_samples: int
    
    # Model performance comparison
    model_results: Dict[str, BatchInferenceResult]
    
    # Comparative analysis
    best_accuracy_model: str
    best_f1_model: str
    fastest_model: str
    most_efficient_model: str
    
    # Statistical comparison
    performance_ranking: List[Tuple[str, float]]  # (model_name, composite_score)
    
    # Consensus analysis
    consensus_accuracy: float
    disagreement_rate: float
    hard_samples: List[str]  # Files where models disagree most
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        # Convert BatchInferenceResult objects to dicts
        if 'model_results' in result:
            result['model_results'] = {
                k: v.to_dict() if hasattr(v, 'to_dict') else v 
                for k, v in result['model_results'].items()
            }
        return result


class AdvancedInferenceEngine:
    """High-performance inference engine with advanced analysis"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._default_config()
        self.device = torch.device(self.config.get('device', 'cpu'))
        self.models = {}  # Cache for loaded models
        self.feature_extractors = {}  # Cache for feature extractors
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'device': 'cpu',
            'batch_size': 32,
            'num_workers': 4,
            'enable_caching': True,
            'timeout_per_sample': 30.0,
            'max_retries': 3
        }
    
    def load_model(self, model_path: str, model_name: Optional[str] = None) -> str:
        """
        Load a model for inference.
        
        Args:
            model_path: Path to model file
            model_name: Optional custom name for model
            
        Returns:
            Model identifier for use in inference calls
        """
        if model_name is None:
            model_name = Path(model_path).stem
        
        logger.info(f"📥 Loading model: {model_name}")
        
        try:
            # Import advanced model loading with full support for all model types
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from batch_inference_evaluation import AdvancedModelLoader, TrainingCompatibleFeatureExtractor
            
            # Use the advanced model loader that supports all model types including true_quantum
            advanced_loader = AdvancedModelLoader(device=str(self.device))
            model, config = advanced_loader.load_model(model_path)
            
            # Create feature extractor compatible with training pipeline
            feature_extractor = TrainingCompatibleFeatureExtractor(config)
            
            # Cache model and extractor
            self.models[model_name] = {
                'model': model,
                'config': config,
                'model_path': model_path,
                'load_time': time.time()
            }
            self.feature_extractors[model_name] = feature_extractor
            
            logger.info(f"✅ Model loaded successfully: {model_name}")
            return model_name
            
        except Exception as e:
            logger.error(f"❌ Failed to load model {model_path}: {e}")
            raise
    
    def load_models_from_directory(self, models_dir: Path) -> List[str]:
        """Load all models from a directory"""
        from .automated_deployment import ModelDiscovery
        
        logger.info(f"📁 Loading models from: {models_dir}")
        
        models = ModelDiscovery.find_models(models_dir)
        loaded_models = []
        
        for model_path, model_type, metadata in models:
            try:
                model_name = f"{model_type}_{model_path.stem}"
                self.load_model(str(model_path), model_name)
                loaded_models.append(model_name)
            except Exception as e:
                logger.warning(f"⚠️ Failed to load {model_path}: {e}")
        
        logger.info(f"✅ Loaded {len(loaded_models)} models")
        return loaded_models
    
    def infer_single(
        self, 
        model_name: str, 
        audio_path: str, 
        true_label: Optional[int] = None
    ) -> InferenceResult:
        """
        Run inference on a single audio file.
        
        Args:
            model_name: Name of loaded model
            audio_path: Path to audio file
            true_label: Optional true label for evaluation
            
        Returns:
            Inference result
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not loaded")
        
        model_info = self.models[model_name]
        model = model_info['model']
        feature_extractor = self.feature_extractors[model_name]
        
        start_time = time.time()
        
        # Extract features
        feature_start = time.time()
        try:
            features = feature_extractor.extract_cnn_features(audio_path)
            input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            input_tensor = input_tensor.to(self.device)
        except Exception as e:
            logger.warning(f"Feature extraction failed for {audio_path}: {e}")
            # Return default failed result
            return InferenceResult(
                file_path=audio_path,
                true_label=true_label,
                predicted_label=0,
                confidence=0.0,
                probabilities=[0.5, 0.5],
                inference_time=0.0,
                features_extraction_time=0.0
            )
        
        feature_time = time.time() - feature_start
        
        # Model inference
        model.eval()
        with torch.no_grad():
            try:
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()
                probs_list = probabilities[0].cpu().tolist()
                
            except Exception as e:
                logger.warning(f"Model inference failed for {audio_path}: {e}")
                return InferenceResult(
                    file_path=audio_path,
                    true_label=true_label,
                    predicted_label=0,
                    confidence=0.0,
                    probabilities=[0.5, 0.5],
                    inference_time=0.0,
                    features_extraction_time=feature_time
                )
        
        total_time = time.time() - start_time
        
        return InferenceResult(
            file_path=audio_path,
            true_label=true_label,
            predicted_label=predicted_class,
            confidence=confidence,
            probabilities=probs_list,
            inference_time=total_time - feature_time,
            features_extraction_time=feature_time
        )
    
    def infer_batch(
        self,
        model_name: str,
        audio_files: List[Tuple[str, Optional[int]]],  # (file_path, true_label)
        progress_callback: Optional[callable] = None
    ) -> BatchInferenceResult:
        """
        Run batch inference on multiple audio files.
        
        Args:
            model_name: Name of loaded model
            audio_files: List of (file_path, optional_true_label) tuples
            progress_callback: Optional callback for progress updates
            
        Returns:
            Batch inference results
        """
        logger.info(f"🔄 Running batch inference: {len(audio_files)} files")
        
        start_time = time.time()
        results = []
        failed_count = 0
        
        # Process files
        for i, (audio_path, true_label) in enumerate(audio_files):
            if progress_callback:
                progress_callback(i + 1, len(audio_files))
            
            try:
                result = self.infer_single(model_name, audio_path, true_label)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to process {audio_path}: {e}")
                failed_count += 1
        
        total_time = time.time() - start_time
        
        # Calculate metrics
        successful_results = [r for r in results if r is not None]
        avg_inference_time = np.mean([r.inference_time for r in successful_results]) if successful_results else 0.0
        
        # Initialize batch result
        batch_result = BatchInferenceResult(
            model_name=model_name,
            model_type=self.models[model_name].get('config', {}).get('model_type', 'unknown'),
            total_samples=len(audio_files),
            successful_inferences=len(successful_results),
            failed_inferences=failed_count,
            total_time=total_time,
            avg_inference_time=avg_inference_time,
            individual_results=successful_results
        )
        
        # Calculate performance metrics if labels available
        labeled_results = [r for r in successful_results if r.true_label is not None]
        
        if labeled_results:
            true_labels = [r.true_label for r in labeled_results]
            predicted_labels = [r.predicted_label for r in labeled_results]
            probabilities = [r.probabilities for r in labeled_results]
            
            # Basic metrics
            batch_result.accuracy = accuracy_score(true_labels, predicted_labels)
            precision, recall, f1, _ = precision_recall_fscore_support(
                true_labels, predicted_labels, average='binary'
            )
            batch_result.precision = precision
            batch_result.recall = recall
            batch_result.f1_score = f1
            
            # AUC score
            try:
                prob_positive = [p[1] for p in probabilities]  # Probability of positive class
                batch_result.auc_score = roc_auc_score(true_labels, prob_positive)
            except:
                batch_result.auc_score = None
            
            # Confusion matrix
            batch_result.confusion_matrix = confusion_matrix(true_labels, predicted_labels).tolist()
            
            # Class-specific metrics
            class_names = ['FAKE', 'REAL']  # 0=FAKE, 1=REAL (consistent with training)
            batch_result.class_metrics = {}
            
            for class_idx, class_name in enumerate(class_names):
                class_mask = np.array(true_labels) == class_idx
                if np.sum(class_mask) > 0:
                    class_true = np.array(true_labels)[class_mask]
                    class_pred = np.array(predicted_labels)[class_mask]
                    class_acc = accuracy_score(class_true, class_pred)
                    
                    batch_result.class_metrics[class_name] = {
                        'samples': int(np.sum(class_mask)),
                        'accuracy': class_acc,
                        'correct': int(np.sum(class_pred == class_idx))
                    }
        
        logger.info(f"✅ Batch inference completed")
        logger.info(f"   Successful: {len(successful_results)}/{len(audio_files)}")
        if batch_result.accuracy is not None:
            logger.info(f"   Accuracy: {batch_result.accuracy:.1%}")
        
        return batch_result
    
    def compare_models(
        self,
        model_names: List[str],
        test_dataset: List[Tuple[str, Optional[int]]],
        comparison_name: str = "Model Comparison"
    ) -> ModelComparisonResult:
        """
        Compare multiple models on the same test dataset.
        
        Args:
            model_names: List of loaded model names
            test_dataset: List of (file_path, optional_true_label) tuples
            comparison_name: Name for this comparison
            
        Returns:
            Comprehensive comparison results
        """
        logger.info(f"⚔️ Comparing {len(model_names)} models on {len(test_dataset)} samples")
        
        # Run inference for each model
        model_results = {}
        all_predictions = {}  # For consensus analysis
        
        for model_name in model_names:
            logger.info(f"   Testing model: {model_name}")
            
            batch_result = self.infer_batch(
                model_name, 
                test_dataset,
                progress_callback=lambda i, total: logger.info(f"     Progress: {i}/{total}") if i % 100 == 0 else None
            )
            
            model_results[model_name] = batch_result
            
            # Store predictions for consensus analysis
            all_predictions[model_name] = [r.predicted_label for r in batch_result.individual_results]
        
        # Comparative analysis
        best_accuracy_model = max(
            model_names,
            key=lambda name: model_results[name].accuracy if model_results[name].accuracy else 0.0
        )
        
        best_f1_model = max(
            model_names,
            key=lambda name: model_results[name].f1_score if model_results[name].f1_score else 0.0
        )
        
        fastest_model = min(
            model_names,
            key=lambda name: model_results[name].avg_inference_time
        )
        
        # Calculate efficiency (accuracy / inference_time)
        efficiency_scores = {
            name: (model_results[name].accuracy or 0.0) / model_results[name].avg_inference_time 
            if model_results[name].avg_inference_time > 0 else 0.0
            for name in model_names
        }
        most_efficient_model = max(model_names, key=lambda name: efficiency_scores[name])
        
        # Performance ranking (composite score: accuracy * 0.7 + f1 * 0.2 + efficiency * 0.1)
        performance_scores = {}
        for name in model_names:
            result = model_results[name]
            accuracy = result.accuracy or 0.0
            f1 = result.f1_score or 0.0
            efficiency = efficiency_scores[name]
            
            composite_score = accuracy * 0.7 + f1 * 0.2 + efficiency * 0.1
            performance_scores[name] = composite_score
        
        performance_ranking = sorted(
            performance_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Consensus analysis
        consensus_predictions = []
        disagreements = []
        
        for i in range(len(test_dataset)):
            sample_predictions = [all_predictions[name][i] for name in model_names if i < len(all_predictions[name])]
            
            if sample_predictions:
                # Majority vote
                majority_pred = max(set(sample_predictions), key=sample_predictions.count)
                consensus_predictions.append(majority_pred)
                
                # Count disagreements
                if len(set(sample_predictions)) > 1:
                    disagreements.append(i)
        
        disagreement_rate = len(disagreements) / len(test_dataset) if test_dataset else 0.0
        
        # Calculate consensus accuracy if labels available
        consensus_accuracy = 0.0
        if test_dataset and all(label is not None for _, label in test_dataset):
            true_labels = [label for _, label in test_dataset]
            if len(consensus_predictions) == len(true_labels):
                consensus_accuracy = accuracy_score(true_labels, consensus_predictions)
        
        # Identify hard samples (most disagreements)
        hard_samples = []
        if disagreements:
            disagreement_counts = defaultdict(int)
            for idx in disagreements:
                sample_predictions = [all_predictions[name][idx] for name in model_names if idx < len(all_predictions[name])]
                disagreement_counts[idx] = len(set(sample_predictions))
            
            # Top 10 most disagreed samples
            hard_samples = [
                test_dataset[idx][0] for idx, _ in 
                sorted(disagreement_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            ]
        
        comparison_result = ModelComparisonResult(
            comparison_name=comparison_name,
            models_compared=model_names,
            test_dataset="Custom Dataset",
            total_samples=len(test_dataset),
            model_results=model_results,
            best_accuracy_model=best_accuracy_model,
            best_f1_model=best_f1_model,
            fastest_model=fastest_model,
            most_efficient_model=most_efficient_model,
            performance_ranking=performance_ranking,
            consensus_accuracy=consensus_accuracy,
            disagreement_rate=disagreement_rate,
            hard_samples=hard_samples
        )
        
        # Log summary
        logger.info("🏆 Comparison Results:")
        logger.info(f"   Best Accuracy: {best_accuracy_model} ({model_results[best_accuracy_model].accuracy:.1%})")
        logger.info(f"   Best F1: {best_f1_model} ({model_results[best_f1_model].f1_score:.3f})")
        logger.info(f"   Fastest: {fastest_model} ({model_results[fastest_model].avg_inference_time:.4f}s)")
        logger.info(f"   Most Efficient: {most_efficient_model}")
        logger.info(f"   Consensus Accuracy: {consensus_accuracy:.1%}")
        logger.info(f"   Disagreement Rate: {disagreement_rate:.1%}")
        
        return comparison_result
    
    def test_realworld_dataset(
        self, 
        model_names: Union[str, List[str]], 
        test_data_dir: Path
    ) -> Union[BatchInferenceResult, ModelComparisonResult]:
        """
        Test model(s) against real-world dataset.
        
        Args:
            model_names: Model name or list of model names
            test_data_dir: Directory containing fake/ and real/ subdirectories
            
        Returns:
            Test results (single model or comparison)
        """
        # Prepare test dataset
        fake_dir = test_data_dir / "fake"
        real_dir = test_data_dir / "real"
        
        if not fake_dir.exists() or not real_dir.exists():
            raise FileNotFoundError(f"Test directories not found in {test_data_dir}")
        
        # Collect files
        fake_files = [(str(f), 0) for f in fake_dir.glob("*.wav")]  # 0 = FAKE
        real_files = [(str(f), 1) for f in real_dir.glob("*.wav")]  # 1 = REAL
        
        test_dataset = fake_files + real_files
        
        logger.info(f"🧪 Real-world dataset:")
        logger.info(f"   Fake samples: {len(fake_files)}")
        logger.info(f"   Real samples: {len(real_files)}")
        logger.info(f"   Total samples: {len(test_dataset)}")
        
        # Single model or comparison
        if isinstance(model_names, str):
            return self.infer_batch(model_names, test_dataset)
        else:
            return self.compare_models(
                model_names, 
                test_dataset, 
                comparison_name="Real-World Dataset Comparison"
            )


def main():
    """Main entry point for inference engine"""
    parser = argparse.ArgumentParser(
        description="QuantumBaes Advanced Inference Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single model inference
  python -m deployment.inference_engine --model model.pt --test-dir src/data/release_in_the_wild/test
  
  # Batch model comparison
  python -m deployment.inference_engine --models-dir output --test-dir src/data/release_in_the_wild/test
  
  # Custom test files
  python -m deployment.inference_engine --model model.pt --audio-files file1.wav file2.wav
        """
    )
    
    parser.add_argument('--model', type=str, help='Single model file path')
    parser.add_argument('--models-dir', type=str, help='Directory containing multiple models')
    parser.add_argument('--test-dir', type=str, help='Test directory with fake/ and real/ subdirs')
    parser.add_argument('--audio-files', nargs='+', help='Individual audio files to test')
    parser.add_argument('--output', type=str, help='Output directory for results')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'])
    
    args = parser.parse_args()
    
    # Load config
    config = {'device': args.device}
    if args.config:
        import yaml
        with open(args.config) as f:
            config.update(yaml.safe_load(f))
    
    # Initialize engine
    engine = AdvancedInferenceEngine(config)
    
    # Load models
    if args.model:
        model_names = [engine.load_model(args.model)]
    elif args.models_dir:
        model_names = engine.load_models_from_directory(Path(args.models_dir))
    else:
        logger.error("❌ Must specify either --model or --models-dir")
        return
    
    if not model_names:
        logger.error("❌ No models loaded")
        return
    
    # Prepare output directory
    output_dir = Path(args.output) if args.output else Path("inference_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference
    try:
        if args.test_dir:
            # Test against real-world dataset
            test_dir = Path(args.test_dir)
            if len(model_names) == 1:
                result = engine.test_realworld_dataset(model_names[0], test_dir)
            else:
                result = engine.test_realworld_dataset(model_names, test_dir)
        
        elif args.audio_files:
            # Test individual files
            test_files = [(f, None) for f in args.audio_files]
            if len(model_names) == 1:
                result = engine.infer_batch(model_names[0], test_files)
            else:
                result = engine.compare_models(model_names, test_files, "Custom Files Comparison")
        
        else:
            logger.error("❌ Must specify either --test-dir or --audio-files")
            return
        
        # Save results
        result_path = output_dir / "inference_results.json"
        with open(result_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        
        logger.info(f"✅ Results saved to: {result_path}")
        
    except Exception as e:
        logger.error(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
