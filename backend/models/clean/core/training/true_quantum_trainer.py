"""
True Quantum Training Strategy - Simplified Clean Implementation
===============================================================

Simplified training strategy for True Quantum CNN that focuses only on
the essential quantum training functionality without the complexity of
multiple model comparisons.

This clean implementation:
1. ✅ Trains only the True Quantum model
2. ✅ Uses quantum-aware optimization
3. ✅ Validates quantum advantage achievement
4. ✅ Provides comprehensive metrics

Author: QuantumBaes Production Team - Clean True Quantum Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Any, List, Tuple
import logging
from pathlib import Path
import time

logger = logging.getLogger(__name__)


class TrueQuantumTrainer:
    """
    Simplified trainer for True Quantum CNN only.

    This trainer focuses exclusively on the True Quantum model without
    the complexity of comparative training or multiple model types.
    """

    def __init__(self, config: Dict[str, Any], output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup device
        self.device = torch.device(config['training'].get('device', 'cpu'))

        # Training configuration
        self.epochs = config['training'].get('epochs', 30)
        self.learning_rate = config['training'].get('learning_rate', 0.001)
        self.quantum_lr = config['training'].get('quantum_lr', 0.0001)

        logger.info(f"🏗️ TrueQuantumTrainer initialized:")
        logger.info(f"   Output directory: {self.output_dir}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Epochs: {self.epochs}")
        logger.info(f"   Learning rate: {self.learning_rate}")
        logger.info(f"   Quantum learning rate: {self.quantum_lr}")

    def create_model(self):
        """Create True Quantum model"""
        from core.models.efficient_quantum_cnn import create_efficient_quantum_cnn

        # Create quantum configuration
        quantum_config = {
            'input_features': self.config['model'].get('input_features', 64),
            'n_classes': self.config['model'].get('n_classes', 2),
            'n_qubits': self.config['model'].get('n_qubits', 6),
            'q_depth': self.config['model'].get('q_depth', 2),
            'target_reduction': 0.8,  # 80% reduction target
            'quantum_compression_ratio': 50
        }

        logger.info("🔬 Creating True Quantum CNN...")
        model = create_efficient_quantum_cnn(quantum_config)
        model.to(self.device)

        # Log model metrics
        metrics = model.get_parameter_metrics()
        logger.info(f"   Quantum Parameters: {metrics['quantum_parameters']:,}")
        logger.info(f"   Total Parameters: {metrics['total_parameters']:,}")
        logger.info(f"   Parameter Reduction: {metrics['parameter_reduction_percentage']}")
        logger.info(f"   Quantum Advantage: {'✅' if metrics['quantum_advantage_achieved'] else '❌'}")

        return model

    def setup_training(self, model):
        """Setup training components"""

        # Separate quantum and classical parameters
        quantum_params = []
        classical_params = []

        for name, param in model.named_parameters():
            if 'quantum_generator' in name:
                quantum_params.append(param)
            else:
                classical_params.append(param)

        # Quantum-aware optimizer
        optimizer = optim.Adam([
            {
                'params': quantum_params,
                'lr': self.quantum_lr,
                'weight_decay': 1e-5,
                'eps': 1e-8,
                'betas': (0.9, 0.999)
            },
            {
                'params': classical_params,
                'lr': self.learning_rate,
                'weight_decay': 1e-4,
                'eps': 1e-8,
                'betas': (0.9, 0.999)
            }
        ])

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=20,
            gamma=0.8
        )

        # Loss function
        from core.models.losses import create_loss_function

        loss_config = {
            'type': 'weighted_bce',
            'pos_weight': 1.69,  # Dataset imbalance ratio
            'quantum_regularization': False,
            'quantum_reg_weight': 0.0
        }

        criterion = create_loss_function(loss_config, quantum_model=True)

        logger.info("⚙️ Training setup completed:")
        logger.info(f"   Quantum parameters: {len(quantum_params):,}")
        logger.info(f"   Classical parameters: {len(classical_params):,}")
        logger.info(f"   Optimizer: Adam with quantum-aware LRs")
        logger.info(f"   Scheduler: StepLR (step=20, gamma=0.8)")
        logger.info(f"   Loss: Weighted BCE")

        return optimizer, scheduler, criterion

    def train_epoch(self, model, train_loader, optimizer, criterion, epoch):
        """Train one epoch"""
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        epoch_start = time.time()

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            # Metrics
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

            # Progress logging
            if (batch_idx + 1) % max(10, len(train_loader) // 10) == 0:
                batch_acc = correct / total
                logger.info(
                    f"Epoch {epoch+1:2d} | Batch {batch_idx+1:3d}/{len(train_loader):3d} | "
                    f"Loss: {loss.item():.4f} | Acc: {batch_acc:.3f}"
                )

        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total

        logger.info(f"Epoch {epoch+1:2d} Training: Loss={avg_loss:.4f}, Acc={accuracy:.3f}, Time={epoch_time:.1f}s")

        return avg_loss, accuracy

    def validate_epoch(self, model, val_loader, criterion, epoch):
        """Validate one epoch"""
        model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = model(data)
                loss = criterion(output, target)

                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total

        logger.info(f"Epoch {epoch+1:2d} Validation: Loss={avg_loss:.4f}, Acc={accuracy:.3f}")

        return avg_loss, accuracy

    def train(self, train_loader, val_loader):
        """Main training loop"""
        logger.info("🎯 Starting True Quantum CNN training...")

        # Create model and setup training
        model = self.create_model()
        optimizer, scheduler, criterion = self.setup_training(model)

        # Training history
        train_history = []
        val_history = []
        best_val_acc = 0.0
        best_model_path = None

        # Training loop
        start_time = time.time()

        for epoch in range(self.epochs):
            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, optimizer, criterion, epoch)

            # Validate
            val_loss, val_acc = self.validate_epoch(model, val_loader, criterion, epoch)

            # Update scheduler
            scheduler.step()

            # Save history
            train_history.append((train_loss, train_acc))
            val_history.append((val_loss, val_acc))

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_path = self.output_dir / f"best_true_quantum_model_epoch_{epoch+1}.pt"
                torch.save(model.state_dict(), best_model_path)
                logger.info(f"💾 New best model saved: {best_model_path} (Val Acc: {val_acc:.3f})")

        training_time = time.time() - start_time

        # Final model save
        final_model_path = self.output_dir / "true_quantum_model.pt"
        torch.save(model.state_dict(), final_model_path)

        # Get final metrics
        final_metrics = model.get_parameter_metrics()
        validation_metrics = model.validate_quantum_advantage()

        # Create results
        results = {
            'model_path': str(final_model_path),
            'best_model_path': str(best_model_path) if best_model_path else str(final_model_path),
            'best_accuracy': best_val_acc,
            'final_accuracy': val_history[-1][1] if val_history else 0.0,
            'training_time': training_time,
            'total_epochs': self.epochs,
            'model_metrics': final_metrics,
            'validation_metrics': validation_metrics,
            'train_history': train_history,
            'val_history': val_history
        }

        # Log final results
        self._log_final_results(results)

        return results

    def _log_final_results(self, results):
        """Log comprehensive final results"""
        logger.info("=" * 80)
        logger.info("🏆 TRUE QUANTUM CNN TRAINING RESULTS")
        logger.info("=" * 80)

        logger.info("📊 Training Summary:")
        logger.info(f"   Best Accuracy:          {results['best_accuracy']:.1%}")
        logger.info(f"   Final Accuracy:         {results['final_accuracy']:.1%}")
        logger.info(f"   Training Time:          {results['training_time']:.1f}s")
        logger.info(f"   Total Epochs:           {results['total_epochs']}")

        metrics = results['model_metrics']
        logger.info("📈 Model Metrics:")
        logger.info(f"   Quantum Parameters:     {metrics['quantum_parameters']:,}")
        logger.info(f"   Total Parameters:       {metrics['total_parameters']:,}")
        logger.info(f"   Parameter Reduction:    {metrics['parameter_reduction_percentage']}")
        logger.info(f"   Reduction Ratio:        {metrics['reduction_ratio']:.1f}x")
        logger.info(f"   Quantum Advantage:      {'✅' if metrics['quantum_advantage_achieved'] else '❌'}")

        validation = results['validation_metrics']
        logger.info("⚡ Quantum Advantage Validation:")
        logger.info(f"   Target Reduction:       {validation['parameter_reduction_target']:.1%}")
        logger.info(f"   Achieved Reduction:     {validation['parameter_reduction_achieved']:.1%}")
        logger.info(f"   Target Met:             {'✅' if validation['target_met'] else '❌'}")
        logger.info(f"   Quantum Efficiency:     {validation['quantum_efficiency']:.1%}")

        logger.info("📁 Generated Files:")
        logger.info(f"   Best Model:             {results['best_model_path']}")
        logger.info(f"   Final Model:            {results['model_path']}")

        if metrics['quantum_advantage_achieved']:
            logger.info("🎉 TRUE QUANTUM ADVANTAGE SUCCESSFULLY ACHIEVED!")
        else:
            logger.info("⚠️ Quantum advantage targets not fully met")

        logger.info("=" * 80)