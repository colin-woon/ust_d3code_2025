"""
Stable Training System for Quantum-Enhanced CNN
=============================================

Enhanced training system with:
1. Progressive training (classical → quantum)
2. Degeneracy detection and recovery
3. Separate optimizers for quantum vs classical components
4. Training stability monitoring
5. Fair baseline comparison

Author: QuantumBaes Production Team - Stability Enhanced
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import time
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Enhanced training configuration"""
    epochs: int = 30
    batch_size: int = 64
    device: str = "mps"
    
    # Progressive training phases
    classical_epochs: int = 10      # Pure classical training first
    progressive_epochs: int = 10    # Gradual quantum introduction
    quantum_epochs: int = 10        # Full quantum training
    
    # Separate learning rates
    classical_lr: float = 0.001
    quantum_lr: float = 0.0001      # Lower for stability
    
    # Degeneracy detection
    degeneracy_patience: int = 3
    recovery_strategies: List[str] = None
    
    # Validation
    min_accuracy_threshold: float = 0.75  # Minimum acceptable accuracy
    stability_threshold: float = 0.8      # Minimum stability score
    
    def __post_init__(self):
        if self.recovery_strategies is None:
            self.recovery_strategies = [
                "reduce_quantum_lr",
                "reset_quantum_params", 
                "classical_fallback",
                "parameter_regularization"
            ]


@dataclass
class TrainingResults:
    """Comprehensive training results"""
    best_accuracy: float
    final_accuracy: float
    training_time: float
    stability_score: float
    degeneracy_events: int
    recovery_attempts: int
    quantum_advantage_achieved: bool
    parameter_reduction: float
    training_history: Dict[str, List[float]]


class StableTrainer:
    """
    Enhanced trainer with progressive training and stability monitoring
    """
    
    def __init__(self, model: nn.Module, config: TrainingConfig, 
                 output_dir: str = "output"):
        self.model = model
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup device
        self.device = torch.device(config.device)
        self.model.to(self.device)
        
        # Setup optimizers (separate for quantum and classical)
        self._setup_optimizers()
        
        # Training state
        self.current_epoch = 0
        self.current_phase = "classical"
        self.best_accuracy = 0.0
        self.degeneracy_count = 0
        self.recovery_count = 0
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'training_phase': [],
            'degeneracy_events': [],
            'stability_scores': []
        }
        
        logger.info(f"🚀 Stable trainer initialized")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Progressive phases: {config.classical_epochs}→{config.progressive_epochs}→{config.quantum_epochs}")
    
    def _setup_optimizers(self):
        """Setup separate optimizers for quantum and classical components"""
        
        # Separate parameters into quantum and classical
        quantum_params = []
        classical_params = []
        
        for name, param in self.model.named_parameters():
            if 'quantum' in name.lower():
                quantum_params.append(param)
            else:
                classical_params.append(param)
        
        # Classical optimizer (higher learning rate)
        self.classical_optimizer = optim.Adam(
            classical_params, 
            lr=self.config.classical_lr,
            weight_decay=1e-4
        )
        
        # Quantum optimizer (lower learning rate for stability)
        if quantum_params:
            self.quantum_optimizer = optim.Adam(
                quantum_params,
                lr=self.config.quantum_lr,
                weight_decay=1e-5  # Less regularization for quantum params
            )
        else:
            self.quantum_optimizer = None
        
        # Schedulers for learning rate decay
        self.classical_scheduler = optim.lr_scheduler.StepLR(
            self.classical_optimizer, step_size=10, gamma=0.7
        )
        
        if self.quantum_optimizer:
            self.quantum_scheduler = optim.lr_scheduler.StepLR(
                self.quantum_optimizer, step_size=15, gamma=0.8
            )
        else:
            self.quantum_scheduler = None
        
        logger.info(f"   Classical parameters: {len(classical_params)}")
        logger.info(f"   Quantum parameters: {len(quantum_params)}")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainingResults:
        """
        Execute progressive training with stability monitoring
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            
        Returns:
            Comprehensive training results
        """
        start_time = time.time()
        
        logger.info("🎯 Starting progressive training...")
        
        # Phase 1: Classical training
        logger.info("📚 Phase 1: Classical training (stabilizing foundation)")
        self._set_training_phase("classical")
        
        for epoch in range(self.config.classical_epochs):
            self.current_epoch = epoch + 1
            self._train_epoch(train_loader, val_loader)
            
        # Check if classical phase achieved minimum stability
        if not self._check_phase_completion("classical"):
            logger.warning("⚠️ Classical phase did not achieve minimum stability")
            return self._early_termination("classical_failure")
        
        # Phase 2: Progressive quantum introduction
        logger.info("🔬 Phase 2: Progressive quantum introduction")
        self._set_training_phase("progressive")
        
        for epoch in range(self.config.progressive_epochs):
            self.current_epoch = self.config.classical_epochs + epoch + 1
            self._train_epoch(train_loader, val_loader)
            
            # Check for degeneracy and apply recovery if needed
            if self._check_degeneracy():
                if not self._apply_recovery_strategy():
                    logger.error("🚨 Failed to recover from degeneracy")
                    return self._early_termination("degeneracy_failure")
        
        # Phase 3: Full quantum training (if stable)
        if self._check_phase_completion("progressive"):
            logger.info("⚡ Phase 3: Full quantum training")
            self._set_training_phase("quantum")
            
            for epoch in range(self.config.quantum_epochs):
                self.current_epoch = self.config.classical_epochs + self.config.progressive_epochs + epoch + 1
                self._train_epoch(train_loader, val_loader)
                
                # Continue monitoring for degeneracy
                if self._check_degeneracy():
                    if not self._apply_recovery_strategy():
                        logger.warning("⚠️ Quantum phase unstable, reverting to progressive")
                        self._set_training_phase("progressive")
                        break
        else:
            logger.info("⚡ Skipping full quantum phase due to instability")
        
        # Calculate final results
        training_time = time.time() - start_time
        results = self._calculate_final_results(training_time)
        
        # Save results
        self._save_training_results(results)
        
        logger.info("🎉 Training completed!")
        self._log_final_summary(results)
        
        return results
    
    def _set_training_phase(self, phase: str):
        """Set the training phase and configure model accordingly"""
        self.current_phase = phase
        
        if hasattr(self.model, 'training_phase'):
            self.model.training_phase = phase
            
        if hasattr(self.model, 'disable_quantum_training'):
            if phase == "classical":
                self.model.disable_quantum_training()
            elif phase == "progressive":
                self.model.enable_quantum_training()
            elif phase == "quantum":
                self.model.enable_full_quantum()
        
        logger.debug(f"🔄 Training phase: {phase}")
    
    def _train_epoch(self, train_loader: DataLoader, val_loader: DataLoader):
        """Train single epoch with current phase configuration"""
        # Training
        train_loss, train_acc = self._train_phase(train_loader)
        
        # Validation
        val_loss, val_acc, predictions, targets = self._validation_phase(val_loader)
        
        # Check for degeneracy
        if hasattr(self.model, 'check_degeneracy'):
            is_degenerate = self.model.check_degeneracy(val_acc, predictions, targets)
            if is_degenerate:
                self.degeneracy_count += 1
                self.history['degeneracy_events'].append(self.current_epoch)
        
        # Update learning rate schedulers
        self.classical_scheduler.step()
        if self.quantum_scheduler:
            self.quantum_scheduler.step()
        
        # Record history
        self.history['train_loss'].append(train_loss)
        self.history['train_accuracy'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_accuracy'].append(val_acc)
        self.history['training_phase'].append(self.current_phase)
        
        # Calculate stability score
        stability_score = self._calculate_stability_score()
        self.history['stability_scores'].append(stability_score)
        
        # Update best accuracy
        if val_acc > self.best_accuracy:
            self.best_accuracy = val_acc
            self._save_best_model()
        
        # Log progress
        logger.info(f"📊 Epoch {self.current_epoch:3d} | "
                   f"Phase: {self.current_phase:>10} | "
                   f"Train: {train_acc:.3f} | Val: {val_acc:.3f} | "
                   f"Stability: {stability_score:.3f}")
    
    def _train_phase(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Execute training phase for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.classical_optimizer.zero_grad()
            if self.quantum_optimizer and self.current_phase != "classical":
                self.quantum_optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            
            # Calculate loss
            if output.dim() > 1 and output.size(1) > 1:
                loss = F.cross_entropy(output, target)
                pred = output.argmax(dim=1)
            else:
                if output.dim() > 1:
                    output = output.squeeze(1)
                loss = F.binary_cross_entropy_with_logits(output, target.float())
                pred = (torch.sigmoid(output) > 0.5).long()
            
            # Backward pass
            loss.backward()
            
            # Apply gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.classical_optimizer.step()
            if self.quantum_optimizer and self.current_phase != "classical":
                self.quantum_optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _validation_phase(self, val_loader: DataLoader) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
        """Execute validation phase"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                # Calculate loss and predictions
                if output.dim() > 1 and output.size(1) > 1:
                    loss = F.cross_entropy(output, target)
                    pred = output.argmax(dim=1)
                else:
                    if output.dim() > 1:
                        output = output.squeeze(1)
                    loss = F.binary_cross_entropy_with_logits(output, target.float())
                    pred = (torch.sigmoid(output) > 0.5).long()
                
                total_loss += loss.item()
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                all_predictions.append(pred.cpu())
                all_targets.append(target.cpu())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        return avg_loss, accuracy, predictions, targets
    
    def _check_degeneracy(self) -> bool:
        """Check if current training shows degeneracy"""
        if len(self.history['val_accuracy']) < 3:
            return False
        
        # Check recent validation accuracies
        recent_accuracies = self.history['val_accuracy'][-3:]
        degenerate_values = {0.37183, 0.62817}  # Known degenerate values
        
        degenerate_count = 0
        for acc in recent_accuracies:
            for degen_val in degenerate_values:
                if abs(acc - degen_val) < 0.001:
                    degenerate_count += 1
                    break
        
        return degenerate_count >= 2  # 2 out of 3 recent epochs are degenerate
    
    def _apply_recovery_strategy(self) -> bool:
        """Apply recovery strategy for degeneracy"""
        self.recovery_count += 1
        logger.warning(f"🔧 Applying recovery strategy #{self.recovery_count}")
        
        for strategy in self.config.recovery_strategies:
            try:
                if strategy == "reduce_quantum_lr":
                    if self.quantum_optimizer:
                        for param_group in self.quantum_optimizer.param_groups:
                            param_group['lr'] *= 0.5
                        logger.info(f"   Reduced quantum LR to {param_group['lr']:.6f}")
                
                elif strategy == "reset_quantum_params":
                    if hasattr(self.model, 'quantum_generator'):
                        with torch.no_grad():
                            self.model.quantum_generator.quantum_params.normal_(0, 0.05)
                        logger.info("   Reset quantum parameters")
                
                elif strategy == "classical_fallback":
                    self._set_training_phase("classical")
                    logger.info("   Reverted to classical training")
                
                elif strategy == "parameter_regularization":
                    # Increase weight decay
                    for param_group in self.classical_optimizer.param_groups:
                        param_group['weight_decay'] *= 2
                    logger.info("   Increased parameter regularization")
                
                # Test recovery for a few batches
                if self._test_recovery():
                    logger.info(f"✅ Recovery strategy '{strategy}' successful")
                    return True
                    
            except Exception as e:
                logger.error(f"❌ Recovery strategy '{strategy}' failed: {e}")
                continue
        
        logger.error("🚨 All recovery strategies failed")
        return False
    
    def _test_recovery(self) -> bool:
        """Test if recovery strategy is working"""
        # Simple test: run one forward pass and check for reasonable gradients
        try:
            self.model.train()
            # Create dummy batch
            dummy_input = torch.randn(4, self.model.input_features).to(self.device)
            dummy_target = torch.randint(0, 2, (4,)).to(self.device)
            
            output = self.model(dummy_input)
            if output.dim() > 1 and output.size(1) > 1:
                loss = F.cross_entropy(output, dummy_target)
            else:
                if output.dim() > 1:
                    output = output.squeeze(1)
                loss = F.binary_cross_entropy_with_logits(output, dummy_target.float())
            
            loss.backward()
            
            # Check if gradients are reasonable
            total_grad_norm = 0
            for param in self.model.parameters():
                if param.grad is not None:
                    total_grad_norm += param.grad.norm().item()
            
            # Clear gradients
            self.classical_optimizer.zero_grad()
            if self.quantum_optimizer:
                self.quantum_optimizer.zero_grad()
            
            return 0.01 < total_grad_norm < 100  # Reasonable gradient range
            
        except Exception:
            return False
    
    def _check_phase_completion(self, phase: str) -> bool:
        """Check if training phase completed successfully"""
        if not self.history['val_accuracy']:
            return False
        
        recent_accuracy = np.mean(self.history['val_accuracy'][-3:])
        recent_stability = np.mean(self.history['stability_scores'][-3:])
        
        # Minimum requirements for phase completion
        if phase == "classical":
            return (recent_accuracy > 0.6 and  # Better than random
                   recent_stability > self.config.stability_threshold)
        elif phase == "progressive":
            return (recent_accuracy > 0.7 and  # Decent performance
                   recent_stability > self.config.stability_threshold)
        
        return True
    
    def _calculate_stability_score(self) -> float:
        """Calculate training stability score"""
        if len(self.history['val_accuracy']) < 5:
            return 1.0
        
        recent_accuracies = self.history['val_accuracy'][-5:]
        
        # Penalty for degenerate values
        degenerate_penalty = 0
        for acc in recent_accuracies:
            if abs(acc - 0.37183) < 0.001 or abs(acc - 0.62817) < 0.001:
                degenerate_penalty += 0.2
        
        # Stability based on variance
        variance_penalty = np.var(recent_accuracies) * 10
        
        # Calculate score
        stability = max(0.0, 1.0 - degenerate_penalty - variance_penalty)
        
        return stability
    
    def _calculate_final_results(self, training_time: float) -> TrainingResults:
        """Calculate comprehensive final results"""
        final_accuracy = self.history['val_accuracy'][-1] if self.history['val_accuracy'] else 0.0
        stability_score = np.mean(self.history['stability_scores'][-10:]) if self.history['stability_scores'] else 0.0
        
        # Calculate parameter reduction vs minimal baseline
        if hasattr(self.model, 'get_detailed_metrics'):
            metrics = self.model.get_detailed_metrics()
            parameter_reduction = metrics.get('realistic_parameter_reduction', 0.0)
        else:
            parameter_reduction = 0.0
        
        # Determine if quantum advantage was achieved
        quantum_advantage = (
            parameter_reduction > 0.7 and  # >70% parameter reduction
            self.best_accuracy > 0.85 and  # >85% accuracy
            stability_score > 0.8          # Good stability
        )
        
        return TrainingResults(
            best_accuracy=self.best_accuracy,
            final_accuracy=final_accuracy,
            training_time=training_time,
            stability_score=stability_score,
            degeneracy_events=self.degeneracy_count,
            recovery_attempts=self.recovery_count,
            quantum_advantage_achieved=quantum_advantage,
            parameter_reduction=parameter_reduction,
            training_history=self.history.copy()
        )
    
    def _save_best_model(self):
        """Save the best model"""
        best_model_path = self.output_dir / "best_stable_quantum_model.pt"
        torch.save(self.model.state_dict(), best_model_path)
        logger.debug(f"💾 Best model saved: {best_model_path}")
    
    def _save_training_results(self, results: TrainingResults):
        """Save training results to JSON"""
        import json
        
        results_path = self.output_dir / "stable_training_results.json"
        
        # Convert results to serializable format
        results_dict = {
            'best_accuracy': results.best_accuracy,
            'final_accuracy': results.final_accuracy,
            'training_time': results.training_time,
            'stability_score': results.stability_score,
            'degeneracy_events': results.degeneracy_events,
            'recovery_attempts': results.recovery_attempts,
            'quantum_advantage_achieved': results.quantum_advantage_achieved,
            'parameter_reduction': results.parameter_reduction,
            'training_history': results.training_history
        }
        
        with open(results_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        logger.info(f"📊 Results saved: {results_path}")
    
    def _early_termination(self, reason: str) -> TrainingResults:
        """Handle early termination"""
        logger.error(f"🚨 Early termination: {reason}")
        return TrainingResults(
            best_accuracy=self.best_accuracy,
            final_accuracy=self.history['val_accuracy'][-1] if self.history['val_accuracy'] else 0.0,
            training_time=time.time(),
            stability_score=0.0,
            degeneracy_events=self.degeneracy_count,
            recovery_attempts=self.recovery_count,
            quantum_advantage_achieved=False,
            parameter_reduction=0.0,
            training_history=self.history.copy()
        )
    
    def _log_final_summary(self, results: TrainingResults):
        """Log comprehensive final summary"""
        logger.info("="*80)
        logger.info("🎉 STABLE TRAINING COMPLETED!")
        logger.info("="*80)
        logger.info(f"📊 Final Results:")
        logger.info(f"   Best Accuracy: {results.best_accuracy:.4f}")
        logger.info(f"   Final Accuracy: {results.final_accuracy:.4f}")
        logger.info(f"   Training Time: {results.training_time:.1f}s")
        logger.info(f"   Stability Score: {results.stability_score:.3f}")
        logger.info(f"   Parameter Reduction: {results.parameter_reduction:.1%}")
        logger.info(f"   Degeneracy Events: {results.degeneracy_events}")
        logger.info(f"   Recovery Attempts: {results.recovery_attempts}")
        logger.info(f"   Quantum Advantage: {'✅ ACHIEVED' if results.quantum_advantage_achieved else '❌ Not achieved'}")
        logger.info("="*80)
