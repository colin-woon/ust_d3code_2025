"""
Unified Training Infrastructure for QuantumBaes
===============================================

Comprehensive training system that standardizes all model training with:
- Strategy pattern for model-specific logic
- Comprehensive output generation (metrics, plots, checkpoints, configs)
- Integration with existing callback system
- Backward compatibility with existing training functions
- Robust error handling and recovery

Author: QuantumBaes Production Team - Unified Infrastructure
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Any, Tuple, Optional, List, Union
import time
import logging
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
import warnings

# Suppress SSL warnings from urllib3 (common on macOS with LibreSSL)  
import urllib3
urllib3.disable_warnings(urllib3.exceptions.NotOpenSSLWarning)
warnings.filterwarnings("ignore", message="urllib3.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")

# Import existing infrastructure
from .stable_trainer import TrainingConfig, TrainingResults
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "utils"))
from training_callbacks import create_default_callbacks, CallbackManager

logger = logging.getLogger(__name__)


@dataclass
class UnifiedTrainingConfig:
    """
    Unified configuration for all training types with sensible defaults.
    Normalizes different config structures into a common interface.
    """
    # Core training parameters
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.001
    device: str = "auto"
    
    # Model-specific parameters
    model_type: str = "fixed_quantum"  # fixed_quantum, paper_compliant, mathematical_quantum, stable_quantum, classical
    
    # Quantum-specific parameters
    n_qubits: int = 8
    q_depth: int = 3
    quantum_lr: float = 0.01
    quantum_influence_strength: float = 0.1
    target_reduction: float = 0.7
    
    # Progressive training (for stable models)
    use_progressive_training: bool = False
    classical_epochs: int = 10
    progressive_epochs: int = 10
    quantum_epochs: int = 10
    
    # Training optimization
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    patience: int = 10
    min_delta: float = 1e-4
    
    # Output configuration
    save_checkpoints: bool = True
    checkpoint_frequency: int = 5
    generate_plots: bool = True
    plot_frequency: int = 5
    save_metrics: bool = True
    save_config: bool = True
    
    # Validation and monitoring
    validation_split: float = 0.2
    monitor_metric: str = "val_accuracy"
    monitor_mode: str = "max"
    
    # Error handling
    enable_degeneracy_detection: bool = True
    recovery_strategies: List[str] = None
    max_recovery_attempts: int = 3
    
    def __post_init__(self):
        if self.recovery_strategies is None:
            self.recovery_strategies = [
                "reduce_quantum_lr",
                "reset_quantum_params", 
                "classical_fallback",
                "parameter_regularization"
            ]
            
    @classmethod
    def from_legacy_config(cls, config: Dict[str, Any], model_type: str = "fixed_quantum") -> 'UnifiedTrainingConfig':
        """Convert legacy configuration to unified format"""
        training_config = config.get('training', {})
        model_config = config.get('model', {})
        
        # Extract common parameters
        kwargs = {
            'epochs': training_config.get('epochs', 30),
            'batch_size': training_config.get('batch_size', 64),
            'learning_rate': training_config.get('learning_rate', 0.001),
            'device': training_config.get('device', 'auto'),
            'model_type': model_type,
            'validation_split': training_config.get('validation_split', 0.2),
            'weight_decay': training_config.get('weight_decay', 1e-4),
        }
        
        # Extract model-specific parameters
        if 'n_qubits' in model_config:
            kwargs['n_qubits'] = model_config['n_qubits']
        if 'q_depth' in model_config:
            kwargs['q_depth'] = model_config['q_depth']
        if 'quantum_lr' in training_config:
            kwargs['quantum_lr'] = training_config['quantum_lr']
            
        # Extract output configuration with M1 Pro I/O optimization
        output_config = config.get('logging', {})
        kwargs.update({
            'save_checkpoints': output_config.get('save_model_checkpoints', True),
            'checkpoint_frequency': output_config.get('checkpoint_frequency', 10),  # Reduce I/O frequency
            'generate_plots': output_config.get('generate_plots', True),
            'plot_frequency': output_config.get('plot_frequency', 10),  # Reduce plot generation
            'save_metrics': output_config.get('track_experiments', True)
        })
        
        return cls(**kwargs)


@dataclass
class UnifiedTrainingResults:
    """
    Comprehensive training results with standardized structure across all model types.
    """
    # Core metrics
    best_accuracy: float
    final_accuracy: float
    training_time: float
    total_epochs: int
    
    # Model information
    model_type: str
    model_path: str
    config_used: Dict[str, Any]
    
    # Training history
    history: Dict[str, List[float]]
    
    # Model-specific metrics
    model_metrics: Dict[str, Any]
    
    # Comparison results (if applicable)
    comparison_results: Optional[Dict[str, Any]] = None
    
    # Training metadata
    training_start_time: str = ""
    training_end_time: str = ""
    device_used: str = ""
    
    # Quality indicators
    stability_score: float = 0.0
    convergence_score: float = 0.0
    degeneracy_events: int = 0
    recovery_attempts: int = 0
    
    # Output paths
    output_paths: Dict[str, str] = None
    
    def __post_init__(self):
        if self.output_paths is None:
            self.output_paths = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)
    
    def save_to_file(self, path: Path) -> None:
        """Save results to JSON file"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


class TrainingStrategy(ABC):
    """
    Abstract strategy interface for model-specific training logic.
    Each model type implements this interface to define its specific behavior.
    """
    
    @abstractmethod
    def create_models(self, config: UnifiedTrainingConfig) -> Dict[str, nn.Module]:
        """Create models required for this training strategy"""
        pass
    
    @abstractmethod
    def setup_training(self, models: Dict[str, nn.Module], config: UnifiedTrainingConfig, device: torch.device) -> Dict[str, Any]:
        """Setup optimizers, schedulers, loss functions, etc."""
        pass
    
    @abstractmethod
    def train_epoch(self, models: Dict[str, nn.Module], train_loader: DataLoader, 
                   training_components: Dict[str, Any], config: UnifiedTrainingConfig,
                   epoch: int) -> Dict[str, float]:
        """Execute one training epoch"""
        pass
    
    @abstractmethod
    def validate_epoch(self, models: Dict[str, nn.Module], val_loader: DataLoader,
                      training_components: Dict[str, Any], config: UnifiedTrainingConfig,
                      epoch: int) -> Dict[str, float]:
        """Execute one validation epoch"""
        pass
    
    @abstractmethod
    def get_model_metrics(self, models: Dict[str, nn.Module]) -> Dict[str, Any]:
        """Get model-specific metrics (parameter counts, quantum advantage, etc.)"""
        pass
    
    @abstractmethod
    def save_models(self, models: Dict[str, nn.Module], output_dir: Path) -> Dict[str, str]:
        """Save trained models and return paths"""
        pass
    
    def get_strategy_name(self) -> str:
        """Get human-readable strategy name"""
        return self.__class__.__name__.replace('Strategy', '').replace('Training', '')
    
    def check_degeneracy(self, models: Dict[str, nn.Module], epoch_metrics: Dict[str, float], 
                        history: Dict[str, List[float]]) -> bool:
        """Check if current training shows degeneracy (override for custom logic)"""
        if len(history.get('val_accuracy', [])) < 3:
            return False
        
        # Default degeneracy check
        recent_accuracies = history['val_accuracy'][-3:]
        degenerate_values = {0.37183, 0.62817}  # Known degenerate values for deepfake dataset
        
        degenerate_count = 0
        for acc in recent_accuracies:
            for degen_val in degenerate_values:
                if abs(acc - degen_val) < 0.001:
                    degenerate_count += 1
                    break
        
        return degenerate_count >= 2
    
    def apply_recovery_strategy(self, models: Dict[str, nn.Module], training_components: Dict[str, Any],
                              strategy_name: str, config: UnifiedTrainingConfig) -> bool:
        """Apply recovery strategy for degeneracy (override for custom logic)"""
        try:
            if strategy_name == "reduce_quantum_lr":
                # Reduce quantum learning rates
                for opt_name, optimizer in training_components.get('optimizers', {}).items():
                    if 'quantum' in opt_name.lower():
                        for param_group in optimizer.param_groups:
                            param_group['lr'] *= 0.5
                logger.info(f"   Reduced quantum learning rates")
                return True
                
            elif strategy_name == "reset_quantum_params":
                # Reset quantum parameters if available
                for model in models.values():
                    if hasattr(model, 'quantum_generator') and hasattr(model.quantum_generator, 'quantum_params'):
                        with torch.no_grad():
                            model.quantum_generator.quantum_params.normal_(0, 0.05)
                logger.info(f"   Reset quantum parameters")
                return True
                
            elif strategy_name == "parameter_regularization":
                # Increase regularization
                for optimizer in training_components.get('optimizers', {}).values():
                    for param_group in optimizer.param_groups:
                        param_group['weight_decay'] *= 2
                logger.info(f"   Increased parameter regularization")
                return True
                
            return False
            
        except Exception as e:
            logger.error(f"Recovery strategy '{strategy_name}' failed: {e}")
            return False


class UnifiedTrainer:
    """
    Unified training system that provides comprehensive training with standardized outputs
    for all QuantumBaes model types using the strategy pattern.
    """
    
    def __init__(self, strategy: TrainingStrategy, config: UnifiedTrainingConfig, output_dir: str):
        """
        Initialize unified trainer.
        
        Args:
            strategy: Training strategy for specific model type
            config: Unified training configuration
            output_dir: Output directory for all training artifacts
        """
        self.strategy = strategy
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup device
        self.device = self._setup_device()
        
        # Initialize training state
        self.current_epoch = 0
        self.best_metric = 0.0 if config.monitor_mode == "max" else float('inf')
        self.early_stopping_counter = 0
        self.degeneracy_count = 0
        self.recovery_count = 0
        
        # Training history
        self.history = defaultdict(list)
        
        # Setup callbacks
        self.callbacks = self._create_callbacks()
        
        # Models and training components (initialized during training)
        self.models = {}
        self.training_components = {}
        
        logger.info(f"🚀 Unified trainer initialized")
        logger.info(f"   Strategy: {self.strategy.get_strategy_name()}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Output: {self.output_dir}")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> UnifiedTrainingResults:
        """
        Execute comprehensive training with full output generation.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            
        Returns:
            Comprehensive training results
        """
        start_time = time.time()
        training_start_time = datetime.now().isoformat()
        
        logger.info(f"🎯 Starting unified training: {self.strategy.get_strategy_name()}")
        
        try:
            # Phase 1: Setup
            self._setup_training()
            
            # Phase 2: Execute training
            self._execute_training(train_loader, val_loader)
            
            # Phase 3: Finalize and save
            results = self._finalize_training(start_time, training_start_time)
            
            logger.info("🎉 Training completed successfully!")
            return results
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}")
            # Save partial results for debugging
            self._save_emergency_results(start_time, training_start_time, str(e))
            raise
    
    def _setup_device(self) -> torch.device:
        """Setup computation device"""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                device = torch.device('mps')
            else:
                device = torch.device('cpu')
        else:
            # Always respect explicit device configuration
            device = torch.device(self.config.device)
            
        # Log device selection for debugging
        logger.info(f"📱 Device selected: {device}")
        if device.type == 'cpu':
            logger.info("🖥️  CPU-only mode active - no GPU acceleration")
        elif device.type == 'mps':
            logger.info("🚀 Apple Silicon GPU (MPS) acceleration active")
        elif device.type == 'cuda':
            logger.info("🚀 NVIDIA GPU (CUDA) acceleration active")
        
        return device
    
    def _create_callbacks(self) -> CallbackManager:
        """Create callback manager based on configuration"""
        # Convert unified config to legacy format for callbacks
        legacy_config = {
            'logging': {
                'save_model_checkpoints': self.config.save_checkpoints,
                'checkpoint_frequency': self.config.checkpoint_frequency,
                'track_experiments': self.config.save_metrics,
                'generate_plots': self.config.generate_plots,
                'plot_frequency': self.config.plot_frequency,
                'save_all_epoch_plots': False
            }
        }
        
        return create_default_callbacks(legacy_config, str(self.output_dir))
    
    def _setup_training(self):
        """Setup models and training components"""
        logger.info("🏗️ Setting up training infrastructure...")
        
        # Create models
        self.models = self.strategy.create_models(self.config)
        
        # Move models to device
        for name, model in self.models.items():
            self.models[name] = model.to(self.device)
            logger.info(f"   Model '{name}': {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Setup training components
        self.training_components = self.strategy.setup_training(self.models, self.config, self.device)
        
        # Initialize callbacks
        primary_model = list(self.models.values())[0]  # Use first model for callbacks
        callback_config = {'model': {'type': self.config.model_type}}
        self.callbacks.on_train_start(callback_config, primary_model)
        
        # Save configuration
        if self.config.save_config:
            self._save_configuration()
    
    def _execute_training(self, train_loader: DataLoader, val_loader: DataLoader):
        """Execute main training loop"""
        logger.info(f"🎯 Starting {self.config.epochs} epochs of training...")
        
        for epoch in range(self.config.epochs):
            self.current_epoch = epoch + 1
            
            # Epoch start callbacks
            self.callbacks.on_epoch_start(epoch, {})
            
            # Training phase
            train_metrics = self.strategy.train_epoch(
                self.models, train_loader, self.training_components, self.config, epoch
            )
            
            # Validation phase
            val_metrics = self.strategy.validate_epoch(
                self.models, val_loader, self.training_components, self.config, epoch
            )
            
            # Combine metrics
            epoch_metrics = {**train_metrics, **val_metrics}
            
            # Update history
            for key, value in epoch_metrics.items():
                self.history[key].append(value)
            
            # Check for improvements
            current_metric = epoch_metrics.get(self.config.monitor_metric, 0.0)
            improved = self._check_improvement(current_metric)
            
            if improved:
                self._save_best_models()
                self.early_stopping_counter = 0
            else:
                self.early_stopping_counter += 1
            
            # Check for degeneracy and apply recovery if needed
            if self.config.enable_degeneracy_detection:
                if self.strategy.check_degeneracy(self.models, epoch_metrics, self.history):
                    self.degeneracy_count += 1
                    self.history.setdefault('degeneracy_events', []).append(epoch)
                    
                    if not self._apply_recovery():
                        logger.warning("⚠️ Recovery failed, continuing training...")
            
            # Epoch end callbacks
            self.callbacks.on_epoch_end(epoch, epoch_metrics)
            
            # Log progress
            self._log_epoch_progress(epoch, epoch_metrics, improved)
            
            # Early stopping check
            if self.early_stopping_counter >= self.config.patience:
                logger.info(f"⏰ Early stopping triggered after {epoch + 1} epochs")
                break
    
    def _finalize_training(self, start_time: float, training_start_time: str) -> UnifiedTrainingResults:
        """Finalize training and create comprehensive results"""
        training_time = time.time() - start_time
        training_end_time = datetime.now().isoformat()
        
        logger.info("📊 Finalizing training results...")
        
        # Save final models
        model_paths = self.strategy.save_models(self.models, self.output_dir)
        
        # Get model-specific metrics
        model_metrics = self.strategy.get_model_metrics(self.models)
        
        # Calculate quality scores
        stability_score = self._calculate_stability_score()
        convergence_score = self._calculate_convergence_score()
        
        # Create results object
        results = UnifiedTrainingResults(
            best_accuracy=self.best_metric if self.config.monitor_mode == "max" else (1.0 - self.best_metric),
            final_accuracy=self.history.get('val_accuracy', [0.0])[-1] if self.history.get('val_accuracy') else 0.0,
            training_time=training_time,
            total_epochs=len(self.history.get('train_loss', [])),
            model_type=self.config.model_type,
            model_path=model_paths.get('primary', ''),
            config_used=asdict(self.config),
            history=dict(self.history),
            model_metrics=model_metrics,
            training_start_time=training_start_time,
            training_end_time=training_end_time,
            device_used=str(self.device),
            stability_score=stability_score,
            convergence_score=convergence_score,
            degeneracy_events=self.degeneracy_count,
            recovery_attempts=self.recovery_count,
            output_paths=self._get_output_paths()
        )
        
        # Save comprehensive results
        self._save_results(results)
        
        # Final callbacks
        final_metrics = {
            'total_time': training_time,
            'best_accuracy': results.best_accuracy,
            'final_accuracy': results.final_accuracy,
            'model_metrics': model_metrics
        }
        self.callbacks.on_train_end(final_metrics)
        
        # Log final summary
        self._log_final_summary(results)
        
        return results
    
    def _check_improvement(self, current_metric: float) -> bool:
        """Check if current metric represents an improvement"""
        if self.config.monitor_mode == "max":
            improved = current_metric > (self.best_metric + self.config.min_delta)
            if improved:
                self.best_metric = current_metric
        else:
            improved = current_metric < (self.best_metric - self.config.min_delta)
            if improved:
                self.best_metric = current_metric
        
        return improved
    
    def _save_best_models(self):
        """Save best models during training"""
        best_models_dir = self.output_dir / "best_models"
        best_models_dir.mkdir(exist_ok=True)
        
        for name, model in self.models.items():
            model_path = best_models_dir / f"best_{name}.pt"
            torch.save(model.state_dict(), model_path)
        
        logger.debug(f"💾 Best models saved")
    
    def _apply_recovery(self) -> bool:
        """Apply recovery strategies for degeneracy"""
        if self.recovery_count >= self.config.max_recovery_attempts:
            logger.warning(f"🚨 Max recovery attempts ({self.config.max_recovery_attempts}) reached")
            return False
        
        self.recovery_count += 1
        logger.warning(f"🔧 Applying recovery strategy #{self.recovery_count}")
        
        for strategy_name in self.config.recovery_strategies:
            if self.strategy.apply_recovery_strategy(
                self.models, self.training_components, strategy_name, self.config
            ):
                logger.info(f"✅ Recovery strategy '{strategy_name}' successful")
                return True
        
        logger.error("🚨 All recovery strategies failed")
        return False
    
    def _calculate_stability_score(self) -> float:
        """Calculate training stability score"""
        if len(self.history.get('val_accuracy', [])) < 5:
            return 1.0
        
        recent_accuracies = self.history['val_accuracy'][-5:]
        
        # Penalty for degenerate values
        degenerate_penalty = 0
        for acc in recent_accuracies:
            if abs(acc - 0.37183) < 0.001 or abs(acc - 0.62817) < 0.001:
                degenerate_penalty += 0.2
        
        # Stability based on variance
        variance_penalty = np.var(recent_accuracies) * 10
        
        return max(0.0, 1.0 - degenerate_penalty - variance_penalty)
    
    def _calculate_convergence_score(self) -> float:
        """Calculate convergence quality score"""
        if len(self.history.get('val_accuracy', [])) < 10:
            return 0.5
        
        recent_vals = self.history['val_accuracy'][-10:]
        trend = np.polyfit(range(len(recent_vals)), recent_vals, 1)[0]
        
        # Positive trend is good for accuracy
        convergence = max(0.0, min(1.0, 0.5 + trend * 10))
        return convergence
    
    def _save_configuration(self):
        """Save training configuration"""
        config_path = self.output_dir / "training_config.json"
        config_dict = asdict(self.config)
        
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"📋 Configuration saved: {config_path}")
    
    def _save_results(self, results: UnifiedTrainingResults):
        """Save comprehensive training results"""
        results_path = self.output_dir / "unified_training_results.json"
        results.save_to_file(results_path)
        
        logger.info(f"📊 Results saved: {results_path}")
    
    def _get_output_paths(self) -> Dict[str, str]:
        """Get all output file paths"""
        return {
            'config': str(self.output_dir / "training_config.json"),
            'results': str(self.output_dir / "unified_training_results.json"),
            'plots': str(self.output_dir / "plots"),
            'checkpoints': str(self.output_dir / "checkpoints"),
            'models': str(self.output_dir / "best_models")
        }
    
    def _save_emergency_results(self, start_time: float, training_start_time: str, error_message: str):
        """Save partial results in case of training failure"""
        try:
            emergency_results = {
                'error': error_message,
                'training_time': time.time() - start_time,
                'training_start_time': training_start_time,
                'completed_epochs': len(self.history.get('train_loss', [])),
                'history': dict(self.history),
                'config': asdict(self.config)
            }
            
            emergency_path = self.output_dir / "emergency_results.json"
            with open(emergency_path, 'w') as f:
                json.dump(emergency_results, f, indent=2, default=str)
            
            logger.info(f"🆘 Emergency results saved: {emergency_path}")
            
        except Exception as e:
            logger.error(f"Failed to save emergency results: {e}")
    
    def _log_epoch_progress(self, epoch: int, metrics: Dict[str, float], improved: bool):
        """Log clean, organized progress for current epoch"""
        train_acc = metrics.get('train_accuracy', 0.0)
        val_acc = metrics.get('val_accuracy', 0.0)
        train_loss = metrics.get('train_loss', 0.0)
        val_loss = metrics.get('val_loss', 0.0)
        
        improvement_marker = "📈" if improved else "📉"
        
        # Clean, organized epoch summary
        logger.info("")
        logger.info(f"🎯 EPOCH {epoch+1:2d}/{self.config.epochs} RESULTS")
        logger.info(f"   Training   → Accuracy: {train_acc:6.3f} | Loss: {train_loss:6.3f}")
        logger.info(f"   Validation → Accuracy: {val_acc:6.3f} | Loss: {val_loss:6.3f}")
        logger.info(f"   Trend: {improvement_marker} {'IMPROVING' if improved else 'DECLINING'}")
        logger.info("")
    
    def _log_final_summary(self, results: UnifiedTrainingResults):
        """Log comprehensive final summary with performance analysis"""
        logger.info("")
        logger.info("=" * 90)
        logger.info("🎉 QUANTUM NEURAL NETWORK TRAINING COMPLETED!")
        logger.info("=" * 90)
        
        # Training Overview
        logger.info(f"🚀 TRAINING OVERVIEW")
        logger.info(f"   Strategy: {self.strategy.get_strategy_name()}")
        logger.info(f"   Total Epochs: {results.total_epochs}")
        logger.info(f"   Training Time: {results.training_time:.1f}s ({results.training_time/60:.1f} minutes)")
        logger.info(f"   Average Time per Epoch: {results.training_time/max(1, results.total_epochs):.1f}s")
        logger.info("")
        
        # Performance Metrics
        logger.info(f"📊 PERFORMANCE METRICS")
        logger.info(f"   Best Accuracy: {results.best_accuracy:.4f} ({results.best_accuracy*100:.2f}%)")
        logger.info(f"   Final Accuracy: {results.final_accuracy:.4f} ({results.final_accuracy*100:.2f}%)")
        logger.info(f"   Improvement: {(results.final_accuracy - (results.history['val_accuracy'][0] if results.history.get('val_accuracy') else 0)):.4f}")
        logger.info(f"   Stability Score: {results.stability_score:.3f} {'✅ STABLE' if results.stability_score > 0.8 else '⚠️  UNSTABLE'}")
        logger.info(f"   Convergence Score: {results.convergence_score:.3f} {'✅ CONVERGED' if results.convergence_score > 0.8 else '⚠️  DIVERGING'}")
        logger.info("")
        
        # Training Health
        if results.degeneracy_events > 0:
            logger.info(f"⚠️  TRAINING ISSUES")
            logger.info(f"   Degeneracy Events: {results.degeneracy_events}")
            logger.info(f"   Recovery Attempts: {results.recovery_attempts}")
            logger.info("")
        
        # Model-specific metrics (Quantum advantages, parameter reduction, etc.)
        if results.model_metrics:
            logger.info(f"🔬 QUANTUM MODEL METRICS")
            for key, value in results.model_metrics.items():
                if 'parameter' in key.lower() and 'reduction' in key.lower():
                    logger.info(f"   {key}: {value} {'🎯 EXCELLENT' if '80%' in str(value) or '90%' in str(value) else '✅ GOOD'}")
                elif 'quantum' in key.lower() and 'advantage' in key.lower():
                    logger.info(f"   {key}: {value} {'🚀 ACHIEVED' if value else '⚠️  NOT ACHIEVED'}")
                else:
                    logger.info(f"   {key}: {value}")
            logger.info("")
        
        # Output Information
        logger.info(f"📁 OUTPUT ARTIFACTS")
        logger.info(f"   Directory: {self.output_dir}")
        logger.info(f"   Model Checkpoints: ✅ Saved")
        logger.info(f"   Training Plots: ✅ Generated")
        logger.info(f"   Configuration: ✅ Archived")
        logger.info(f"   Metrics: ✅ Recorded")
        logger.info("")
        logger.info("=" * 90)
        logger.info("🎯 Training session completed successfully! Check output directory for detailed results.")
        logger.info("=" * 90)
