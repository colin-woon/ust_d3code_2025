"""
Loss Functions for Audio Deepfake Detection
==========================================

Specialized loss functions for handling class imbalance
and improving deepfake detection performance.

Author: QuantumBaes Production Implementation  
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional

import logging
logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in deepfake detection.
    
    Particularly effective for binary classification where fake samples
    may be underrepresented in training data.
    
    Reference: Lin, T. Y., et al. "Focal loss for dense object detection." ICCV 2017.
    """
    
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for minority class (default: 0.75)
            gamma: Focusing parameter to down-weight easy examples (default: 2.0)
            reduction: Reduction method ('none', 'mean', 'sum')
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted probabilities (batch_size, num_classes)
            targets: Ground truth labels (batch_size,) or (batch_size, num_classes)
            
        Returns:
            Focal loss value
        """
        # Handle both logits and probabilities
        if inputs.dim() > 1 and inputs.size(1) > 1:
            # Multi-class case
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce_loss)
        else:
            # Binary case - squeeze to handle single output
            if inputs.dim() > 1:
                inputs = inputs.squeeze(-1)
            if targets.dim() > 1:
                targets = targets.squeeze(-1)
                
            # Compute binary cross entropy
            bce_loss = F.binary_cross_entropy_with_logits(inputs, targets.float(), reduction='none')
            pt = torch.exp(-bce_loss)
            ce_loss = bce_loss
        
        # Apply focal loss formula
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedBCELoss(nn.Module):
    """
    Weighted Binary Cross-Entropy Loss for class imbalance handling.
    
    Simpler alternative to Focal Loss when basic class weighting is sufficient.
    """
    
    def __init__(self, pos_weight: Optional[float] = None):
        """
        Initialize Weighted BCE Loss.
        
        Args:
            pos_weight: Weight for positive class (fake audio samples)
        """
        super().__init__()
        self.pos_weight = pos_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted binary cross-entropy loss.

        Args:
            inputs: Predicted logits or probabilities [batch_size] or [batch_size, 2]
            targets: Ground truth binary labels [batch_size]

        Returns:
            Weighted BCE loss value
        """
        # Handle multi-class output (2 classes) -> use CrossEntropy
        if inputs.dim() > 1 and inputs.size(1) > 1:
            # Multi-class output: use CrossEntropyLoss with class weights
            if self.pos_weight is not None:
                # Convert pos_weight to class weights for CrossEntropyLoss
                # pos_weight is for class 1 (REAL), so weights = [1.0, pos_weight]
                class_weights = torch.tensor([1.0, self.pos_weight],
                                           dtype=inputs.dtype, device=inputs.device)
                loss_fn = nn.CrossEntropyLoss(weight=class_weights)
            else:
                loss_fn = nn.CrossEntropyLoss()

            return loss_fn(inputs, targets.long())

        # Handle single output -> use BCE
        if inputs.dim() > 1:
            inputs = inputs.squeeze(-1)
        if targets.dim() > 1:
            targets = targets.squeeze(-1)

        targets = targets.float()

        if self.pos_weight is not None:
            pos_weight = torch.tensor(self.pos_weight, device=inputs.device, dtype=inputs.dtype)
            return F.binary_cross_entropy_with_logits(inputs, targets, pos_weight=pos_weight)
        else:
            return F.binary_cross_entropy_with_logits(inputs, targets)


class QuantumRegularizedLoss(nn.Module):
    """
    Specialized loss function for quantum-enhanced models.
    
    Combines standard classification loss with quantum-specific regularization
    to encourage stable quantum parameter evolution during training.
    """
    
    def __init__(self, base_loss: nn.Module, quantum_reg_weight: float = 0.01):
        """
        Initialize quantum-regularized loss.
        
        Args:
            base_loss: Base classification loss function
            quantum_reg_weight: Weight for quantum regularization term
        """
        super().__init__()
        self.base_loss = base_loss
        self.quantum_reg_weight = quantum_reg_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, 
                quantum_params: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute regularized loss for quantum models.
        
        Args:
            inputs: Model predictions
            targets: Ground truth labels
            quantum_params: Quantum circuit parameters (optional)
            
        Returns:
            Combined classification and quantum regularization loss
        """
        # Base classification loss
        classification_loss = self.base_loss(inputs, targets)
        
        # Quantum regularization (encourage parameter stability)
        quantum_reg = 0.0
        if quantum_params is not None and self.quantum_reg_weight > 0:
            # L2 regularization on quantum parameters
            quantum_reg = torch.norm(quantum_params, p=2) * self.quantum_reg_weight
            
        total_loss = classification_loss + quantum_reg
        
        return total_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss for improved generalization.
    
    Particularly useful for preventing overconfidence in deepfake classification.
    """
    
    def __init__(self, smoothing: float = 0.1, num_classes: int = 2):
        """
        Initialize label smoothing loss.
        
        Args:
            smoothing: Smoothing factor (0.0 = no smoothing, 1.0 = uniform)
            num_classes: Number of classes
        """
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing loss.
        
        Args:
            inputs: Predicted logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
            
        Returns:
            Label smoothing loss value
        """
        log_probs = F.log_softmax(inputs, dim=-1)
        
        with torch.no_grad():
            # Create smooth target distribution
            smooth_targets = torch.zeros_like(log_probs)
            smooth_targets.fill_(self.smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = (-smooth_targets * log_probs).sum(dim=-1).mean()
        
        return loss


def create_loss_function(config: Dict[str, Any], quantum_model: bool = False) -> nn.Module:
    """
    Factory function to create appropriate loss function based on configuration.
    
    Args:
        config: Loss function configuration
        quantum_model: Whether this is for a quantum-enhanced model
        
    Returns:
        Configured loss function instance
    """
    loss_type = config.get('type', 'focal').lower()
    use_label_smoothing = config.get('use_label_smoothing', False)
    
    # Primary loss function selection
    if loss_type == 'focal':
        base_loss = FocalLoss(
            alpha=config.get('alpha', 0.75),
            gamma=config.get('gamma', 2.0)
        )
    elif loss_type == 'weighted_bce':
        base_loss = WeightedBCELoss(
            pos_weight=config.get('pos_weight', None)
        )
    elif loss_type == 'label_smoothing' or use_label_smoothing:
        base_loss = LabelSmoothingLoss(
            smoothing=config.get('smoothing', 0.1),
            num_classes=config.get('num_classes', 2)
        )
    elif loss_type == 'bce':
        # Apply pos_weight if specified for BCEWithLogitsLoss
        pos_weight = config.get('pos_weight')
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight])
            base_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        else:
            base_loss = nn.BCEWithLogitsLoss()
    elif loss_type == 'cross_entropy':
        # Apply class weights if specified
        class_weights = config.get('class_weights')
        if class_weights is not None:
            base_loss = nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
        else:
            base_loss = nn.CrossEntropyLoss()
    else:
        logger.warning(f"Unknown loss type '{loss_type}', using focal loss")
        base_loss = FocalLoss()
    
    # Add quantum regularization for quantum models
    if quantum_model and config.get('quantum_regularization', False):
        loss_function = QuantumRegularizedLoss(
            base_loss=base_loss,
            quantum_reg_weight=config.get('quantum_reg_weight', 0.01)
        )
    else:
        loss_function = base_loss
    
    logger.info(f"Created loss function: {type(loss_function).__name__}")
    if hasattr(loss_function, 'quantum_reg_weight'):
        logger.info(f"  Quantum regularization weight: {loss_function.quantum_reg_weight}")
    
    return loss_function