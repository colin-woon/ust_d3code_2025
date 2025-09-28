#!/usr/bin/env python3
"""
Phase 3: Ultra-Compact Quantum Bottleneck Model
===============================================

This script implements the most parameter-efficient quantum-hybrid model:
1. Completely freezes the classical CNN feature extractor (0 trainable conv params)
2. Uses an ultra-compact bottleneck layer (576 → 2 dimensions)
3. Employs a minimal 2-qubit quantum circuit with parameter sharing
4. Implements comprehensive evaluation metrics (accuracy, ROC-AUC, F1, calibration)
5. Targets <4k total parameters while maintaining ≥98% accuracy

Key Innovations:
- Frozen classical backbone for zero conv parameter overhead
- Multiple quantum measurements for enhanced expressivity
- Advanced gradient monitoring and early stopping
- Comprehensive model analysis and comparison utilities

Usage: python phase3_quantum_bottleneck.py [--config config.json]
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, 
    precision_recall_fscore_support, confusion_matrix,
    roc_curve, precision_recall_curve
)
# Handle calibration_curve import - it's in different locations in different sklearn versions
try:
    from sklearn.metrics import calibration_curve
except ImportError:
    try:
        from sklearn.calibration import calibration_curve
    except ImportError:
        # Fallback if calibration_curve is not available
        calibration_curve = None
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
# Optional visualization imports
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    print("⚠️ Matplotlib/seaborn not available - plots will be skipped")
    PLOTTING_AVAILABLE = False
    plt = None
    sns = None
from pathlib import Path
from typing import Dict, Tuple, List, Optional

# Import dependencies
from phase1_classical_baseline import ClassicalCNN
from data_cache import DataCache
from simple_quantum_layer import SimpleQuantumLayer

# Configuration
DEFAULT_CONFIG = {
    "data_dir": "data/fake_audio",
    "results_dir": "results", 
    "cache_dir": "cache",
    "model_name": "phase3_quantum_bottleneck",
    
    # Architecture
    "bottleneck_dim": 2,
    "quantum_layers": 2,
    "quantum_type": "dual_qubit",
    
    # Training
    "epochs": 30,
    "batch_size": 32,
    "learning_rate": 0.001,
    "quantum_lr": 0.01,  # Separate LR for quantum params
    "early_stopping_patience": 5,
    "min_delta": 0.001,
    
    # Evaluation
    "save_plots": True,
    "save_confusion_matrix": True,
    "compute_calibration": True
}


class UltraCompactModel(nn.Module):
    """
    Ultra-compact quantum-hybrid model with frozen feature extractor.
    
    Architecture:
    1. Frozen classical CNN feature extractor (0 trainable params)
    2. Ultra-compact bottleneck: 576 → bottleneck_dim
    3. Quantum layer with minimal parameters
    4. Direct output (no additional dense layers)
    
    Total target: <1200 trainable parameters
    """
    
    def __init__(
        self,
        classical_model_path: str,
        input_size: int,
        bottleneck_dim: int = 2,
        quantum_layers: int = 2,
        quantum_type: str = "dual_qubit"
    ):
        super(UltraCompactModel, self).__init__()
        
        self.bottleneck_dim = bottleneck_dim
        self.quantum_layers = quantum_layers
        self.quantum_type = quantum_type
        
        # Load and freeze classical feature extractor
        print("🔒 Loading and freezing classical feature extractor...")
        classical_model = ClassicalCNN(input_size)
        classical_model.load_state_dict(torch.load(classical_model_path, map_location='cpu'))
        
        # Extract only the convolutional layers
        self.feature_extractor = nn.Sequential(
            classical_model.conv1,
            classical_model.relu,
            classical_model.pool1,
            classical_model.conv2,
            classical_model.relu,
            classical_model.pool2
        )
        
        # FREEZE ALL PARAMETERS in feature extractor
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # Set to evaluation mode permanently
        self.feature_extractor.eval()
        
        # Calculate flattened size
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, input_size)
            self.flattened_size = self.feature_extractor(dummy_input).view(1, -1).size(1)
        
        print(f"📊 Feature extractor output size: {self.flattened_size}")
        print(f"🎯 Target bottleneck dimension: {bottleneck_dim}")
        
        # Ultra-compact bottleneck layer
        self.bottleneck = nn.Sequential(
            nn.Linear(self.flattened_size, bottleneck_dim),
            nn.Tanh()  # Bound outputs for stable quantum encoding
        )
        
        # Quantum layer - using simplified implementation
        self.quantum_layer = SimpleQuantumLayer(
            n_inputs=bottleneck_dim, 
            n_qubits=2, 
            n_layers=quantum_layers
        )
        
        # Initialize weights with small values for stability
        self._initialize_weights()
        
        print(f"🏗️  Model created with {self.count_parameters()} trainable parameters")
    
    def _initialize_weights(self):
        """Initialize weights for stable training."""
        for module in [self.bottleneck]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ultra-compact model."""
        # Extract features (frozen)
        with torch.no_grad():
            features = self.feature_extractor(x)
            features = features.view(features.size(0), -1)  # Flatten
        
        # Bottleneck compression
        compressed = self.bottleneck(features)
        
        # Quantum processing
        output = self.quantum_layer(compressed)
        
        return output
    
    def count_parameters(self) -> int:
        """Count trainable parameters only."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def count_frozen_parameters(self) -> int:
        """Count frozen parameters."""
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)
    
    def get_model_info(self) -> Dict[str, any]:
        """Get comprehensive model information."""
        trainable_params = self.count_parameters()
        frozen_params = self.count_frozen_parameters()
        
        # Breakdown by component
        bottleneck_params = sum(p.numel() for p in self.bottleneck.parameters() if p.requires_grad)
        quantum_params = self.quantum_layer.count_parameters()
        quantum_info = self.quantum_layer.get_info()
        
        return {
            "model_type": "UltraCompactQuantumHybrid",
            "total_parameters": trainable_params + frozen_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
            "bottleneck_parameters": bottleneck_params,
            "quantum_parameters": quantum_params,
            "flattened_size": self.flattened_size,
            "bottleneck_dim": self.bottleneck_dim,
            "quantum_info": quantum_info
        }


class EarlyStopping:
    """Early stopping utility with patience and minimum delta."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        
    def __call__(self, val_loss: float) -> bool:
        """Check if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            
        return self.counter >= self.patience


class ComprehensiveEvaluator:
    """Comprehensive model evaluation with multiple metrics and visualizations."""
    
    def __init__(self, save_dir: str, model_name: str):
        self.save_dir = Path(save_dir)
        self.model_name = model_name
        self.save_dir.mkdir(exist_ok=True)
        
    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        save_plots: bool = True
    ) -> Dict[str, float]:
        """Comprehensive model evaluation."""
        model.eval()
        
        all_outputs = []
        all_targets = []
        all_predictions = []
        
        print("🧪 Running comprehensive evaluation...")
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                
                all_outputs.extend(outputs.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
                all_predictions.extend((outputs > 0.5).float().cpu().numpy())
        
        all_outputs = np.array(all_outputs)
        all_targets = np.array(all_targets)
        all_predictions = np.array(all_predictions)
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_targets, all_predictions, all_outputs)
        
        if save_plots and PLOTTING_AVAILABLE:
            self._create_visualizations(all_targets, all_predictions, all_outputs, metrics)
        elif save_plots and not PLOTTING_AVAILABLE:
            print("⚠️ Plotting requested but matplotlib not available - skipping visualizations")
        
        return metrics
    
    def _calculate_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray, 
        probabilities: np.ndarray
    ) -> Dict[str, float]:
        """Calculate comprehensive metrics."""
        
        # Basic metrics
        accuracy = accuracy_score(targets, predictions)
        f1 = f1_score(targets, predictions)
        roc_auc = roc_auc_score(targets, probabilities)
        
        # Precision, recall, F1 per class
        precision, recall, f1_per_class, support = precision_recall_fscore_support(
            targets, predictions, average=None
        )
        
        # Macro averages
        precision_macro = precision_recall_fscore_support(targets, predictions, average='macro')[0]
        recall_macro = precision_recall_fscore_support(targets, predictions, average='macro')[1]
        
        return {
            "accuracy": float(accuracy),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "precision_class_0": float(precision[0]),
            "precision_class_1": float(precision[1]),
            "recall_class_0": float(recall[0]),
            "recall_class_1": float(recall[1]),
            "f1_class_0": float(f1_per_class[0]),
            "f1_class_1": float(f1_per_class[1])
        }
    
    def _create_visualizations(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        metrics: Dict[str, float]
    ):
        """Create comprehensive visualizations."""
        
        # 1. Confusion Matrix
        self._plot_confusion_matrix(targets, predictions)
        
        # 2. ROC Curve
        self._plot_roc_curve(targets, probabilities)
        
        # 3. Precision-Recall Curve
        self._plot_precision_recall_curve(targets, probabilities)
        
        # 4. Prediction Distribution
        self._plot_prediction_distribution(targets, probabilities)
        
        # 5. Calibration Plot
        self._plot_calibration_curve(targets, probabilities)
        
        print(f"📊 All plots saved to {self.save_dir}/")
    
    def _plot_confusion_matrix(self, targets: np.ndarray, predictions: np.ndarray):
        """Plot confusion matrix."""
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title(f'{self.model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.save_dir / f'{self.model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curve(self, targets: np.ndarray, probabilities: np.ndarray):
        """Plot ROC curve."""
        fpr, tpr, _ = roc_curve(targets, probabilities)
        roc_auc = roc_auc_score(targets, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{self.model_name} - ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / f'{self.model_name}_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_precision_recall_curve(self, targets: np.ndarray, probabilities: np.ndarray):
        """Plot precision-recall curve."""
        precision, recall, _ = precision_recall_curve(targets, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{self.model_name} - Precision-Recall Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / f'{self.model_name}_precision_recall.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_prediction_distribution(self, targets: np.ndarray, probabilities: np.ndarray):
        """Plot distribution of predictions by class."""
        real_probs = probabilities[targets == 0]
        fake_probs = probabilities[targets == 1]
        
        plt.figure(figsize=(10, 6))
        plt.hist(real_probs, bins=30, alpha=0.7, label='Real Audio', color='blue', density=True)
        plt.hist(fake_probs, bins=30, alpha=0.7, label='Fake Audio', color='red', density=True)
        plt.xlabel('Predicted Probability')
        plt.ylabel('Density')
        plt.title(f'{self.model_name} - Prediction Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / f'{self.model_name}_prediction_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_calibration_curve(self, targets: np.ndarray, probabilities: np.ndarray):
        """Plot calibration curve."""
        try:
            if calibration_curve is None:
                print(f"⚠️ calibration_curve not available in this sklearn version - skipping calibration plot")
                return
                
            fraction_of_positives, mean_predicted_value = calibration_curve(
                targets, probabilities, n_bins=10
            )
            
            plt.figure(figsize=(8, 6))
            plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
            plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
            plt.ylabel('Fraction of positives')
            plt.xlabel('Mean predicted probability')
            plt.title(f'{self.model_name} - Calibration Curve')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.save_dir / f'{self.model_name}_calibration.png', dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"⚠️ Could not create calibration plot: {e}")


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load configuration from file or return defaults."""
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        # Merge with defaults
        merged_config = DEFAULT_CONFIG.copy()
        merged_config.update(config)
        return merged_config
    return DEFAULT_CONFIG


def setup_directories(config: Dict):
    """Create necessary directories."""
    for dir_key in ['results_dir', 'cache_dir']:
        os.makedirs(config[dir_key], exist_ok=True)


def load_data(config: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load and preprocess data using cache."""
    cache = DataCache(config["data_dir"], config["cache_dir"])
    cache.print_cache_status()
    
    # Import the feature extraction function
    from phase1_classical_baseline import extract_features_and_labels, prepare_data
    
    # Get features using cache
    features, labels = extract_features_and_labels()
    X, y, scaler, le = prepare_data(features, labels)
    
    print(f"📊 Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"📊 Class distribution: {torch.bincount(y.long())}")
    
    return X, y


def create_model(config: Dict, input_size: int) -> UltraCompactModel:
    """Create the ultra-compact model."""
    classical_model_path = os.path.join(config["results_dir"], "classical_model.pth")
    
    if not os.path.exists(classical_model_path):
        raise FileNotFoundError(f"Classical model not found: {classical_model_path}")
    
    model = UltraCompactModel(
        classical_model_path=classical_model_path,
        input_size=input_size,
        bottleneck_dim=config["bottleneck_dim"],
        quantum_layers=config["quantum_layers"],
        quantum_type=config["quantum_type"]
    )
    
    return model


def setup_optimizer(model: UltraCompactModel, config: Dict) -> optim.Optimizer:
    """Setup optimizer with different learning rates for different components."""
    param_groups = []
    
    # Bottleneck parameters - standard LR
    bottleneck_params = list(model.bottleneck.parameters())
    if bottleneck_params:
        param_groups.append({
            'params': bottleneck_params,
            'lr': config["learning_rate"],
            'name': 'bottleneck'
        })
    
    # Quantum parameters - higher LR  
    quantum_params = list(model.quantum_layer.parameters())
    if quantum_params:
        param_groups.append({
            'params': quantum_params,
            'lr': config["quantum_lr"],
            'name': 'quantum'
        })
    
    optimizer = optim.Adam(param_groups)
    return optimizer


def train_and_evaluate(model: UltraCompactModel, X: torch.Tensor, y: torch.Tensor, config: Dict):
    """Train and evaluate the ultra-compact model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    
    model = model.to(device)
    
    # Data splits
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    # Reshape for Conv1D
    X_train = X_train.unsqueeze(1).to(device)
    X_val = X_val.unsqueeze(1).to(device) 
    X_test = X_test.unsqueeze(1).to(device)
    y_train, y_val, y_test = y_train.to(device), y_val.to(device), y_test.to(device)
    
    # Data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"])
    
    # Training setup
    optimizer = setup_optimizer(model, config)
    criterion = nn.BCELoss()
    early_stopping = EarlyStopping(
        patience=config["early_stopping_patience"],
        min_delta=config["min_delta"]
    )
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'quantum_grad_norm': [], 'bottleneck_grad_norm': []
    }
    
    print(f"\n🚀 Starting training for {config['epochs']} epochs...")
    print(f"📊 Model info: {model.count_parameters()} trainable parameters")
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(config["epochs"]):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            
            # Track gradient norms
            bottleneck_grad_norm = 0.0
            quantum_grad_norm = 0.0
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if 'bottleneck' in name:
                        bottleneck_grad_norm += param.grad.data.norm(2).item()
                    elif 'quantum' in name:
                        quantum_grad_norm += param.grad.data.norm(2).item()
            
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            predicted = (outputs > 0.5).float()
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                predicted = (outputs > 0.5).float()
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        # Calculate averages
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['quantum_grad_norm'].append(quantum_grad_norm)
        history['bottleneck_grad_norm'].append(bottleneck_grad_norm)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # Progress report
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f'Epoch [{epoch+1:3d}/{config["epochs"]}] - '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
        
        # Early stopping check
        if early_stopping(val_loss):
            print(f"⏰ Early stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model for evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("✅ Loaded best model state for evaluation")
    
    # Comprehensive evaluation
    evaluator = ComprehensiveEvaluator(config["results_dir"], config["model_name"])
    test_metrics = evaluator.evaluate_model(
        model, test_loader, device, 
        save_plots=config["save_plots"]
    )
    
    # Model info for results
    model_info = model.get_model_info()
    
    return model, test_metrics, model_info, history


def save_results(metrics: Dict, model_info: Dict, history: Dict, config: Dict):
    """Save comprehensive results."""
    results = {
        'phase': 'phase3_quantum_bottleneck',
        'timestamp': time.time(),
        'config': config,
        'model_info': model_info,
        'metrics': metrics,
        'history': history,
        'summary': {
            'accuracy': metrics['accuracy'],
            'f1_score': metrics['f1_score'],
            'roc_auc': metrics['roc_auc'],
            'trainable_parameters': model_info['trainable_parameters'],
            'total_parameters': model_info['total_parameters']
        }
    }
    
    # Save detailed results
    results_path = os.path.join(config["results_dir"], f"{config['model_name']}.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"💾 Results saved to: {results_path}")
    
    # Print summary
    print(f"\n🎯 Phase 3 Ultra-Compact Results:")
    print(f"   Accuracy: {metrics['accuracy']:.4f}")
    print(f"   F1 Score: {metrics['f1_score']:.4f}")
    print(f"   ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"   Trainable Parameters: {model_info['trainable_parameters']:,}")
    print(f"   Total Parameters: {model_info['total_parameters']:,}")
    print(f"   Parameter Reduction: {(1 - model_info['trainable_parameters']/80321)*100:.1f}% vs Phase 1")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Phase 3: Ultra-Compact Quantum Bottleneck Training')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--bottleneck-dim', type=int, default=2, help='Bottleneck dimension')
    parser.add_argument('--quantum-layers', type=int, default=2, help='Number of quantum layers')
    parser.add_argument('--epochs', type=int, default=30, help='Training epochs')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.bottleneck_dim:
        config['bottleneck_dim'] = args.bottleneck_dim
    if args.quantum_layers:
        config['quantum_layers'] = args.quantum_layers  
    if args.epochs:
        config['epochs'] = args.epochs
    
    print("🚀 Phase 3: Ultra-Compact Quantum Bottleneck Training")
    print("="*60)
    
    # Setup
    setup_directories(config)
    
    # Load data
    X, y = load_data(config)
    
    # Create model
    model = create_model(config, X.shape[1])
    
    # Print model architecture
    print(f"\n🏗️  Model Architecture:")
    for name, info in model.get_model_info().items():
        if isinstance(info, dict):
            print(f"   {name}:")
            for k, v in info.items():
                print(f"     {k}: {v}")
        else:
            print(f"   {name}: {info}")
    
    # Train and evaluate
    trained_model, metrics, model_info, history = train_and_evaluate(model, X, y, config)
    
    # Save model
    model_path = os.path.join(config["results_dir"], f"{config['model_name']}.pth")
    torch.save(trained_model.state_dict(), model_path)
    print(f"💾 Model saved to: {model_path}")
    
    # Save results
    save_results(metrics, model_info, history, config)
    
    print("✅ Phase 3 training completed successfully!")


if __name__ == "__main__":
    main()
