#!/usr/bin/env python3
"""
Quantum Layers for Ultra-Compressed Models
==========================================

This module provides various quantum circuit architectures optimized for 
minimal parameter count while maintaining expressivity.

Features:
- Hardware-efficient ansatz with parameter sharing
- Multiple measurement strategies
- Ultra-compact 1-2 qubit designs
- Gradient-friendly parameterization

Usage:
    from quantum_layers import CompactQuantumLayer
    
    layer = CompactQuantumLayer(n_inputs=2, n_qubits=2, n_layers=2)
    output = layer(input_tensor)  # Returns 3-dimensional measurement vector
"""

import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
from typing import Tuple, Dict, Optional


class CompactQuantumLayer(nn.Module):
    """
    Ultra-compact quantum layer with minimal parameters.
    
    Architecture:
    - 2 qubits maximum
    - Parameter sharing across layers
    - Multiple measurements for richer output
    - Hardware-efficient ansatz
    """
    
    def __init__(
        self,
        n_inputs: int = 2,
        n_qubits: int = 2,
        n_layers: int = 2,
        measurement_strategy: str = "multi_pauli",
        encoding: str = "angle"
    ):
        """
        Initialize the compact quantum layer.
        
        Args:
            n_inputs: Number of classical inputs (should match bottleneck size)
            n_qubits: Number of qubits (1 or 2 recommended for ultra-compression)
            n_layers: Number of variational layers
            measurement_strategy: How to measure the quantum state
                - "multi_pauli": Multiple Pauli measurements (PauliZ, PauliX)
                - "single": Single PauliZ measurement on first qubit
            encoding: Data encoding strategy
                - "angle": Angle encoding (RY rotations)
                - "amplitude": Amplitude encoding (for power-of-2 inputs)
        """
        super(CompactQuantumLayer, self).__init__()
        
        self.n_inputs = n_inputs
        self.n_qubits = min(n_qubits, 2)  # Cap at 2 for ultra-compression
        self.n_layers = n_layers
        self.measurement_strategy = measurement_strategy
        self.encoding = encoding
        
        # Validate inputs
        if self.encoding == "angle" and self.n_inputs > self.n_qubits:
            raise ValueError(f"Angle encoding requires n_inputs <= n_qubits, got {n_inputs} > {n_qubits}")
        
        # Create quantum device
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        # Determine output size based on measurement strategy
        if self.measurement_strategy == "multi_pauli":
            if self.n_qubits == 1:
                self.n_measurements = 2  # PauliZ, PauliX
            else:  # n_qubits == 2
                self.n_measurements = 3  # PauliZ(0), PauliZ(1), PauliX(0)
        else:  # single
            self.n_measurements = 1
        
        # Create quantum circuit
        self._create_circuit()
        
        # Create the quantum layer
        weight_shapes = self._get_weight_shapes()
        self.quantum_layer = qml.qnn.TorchLayer(self.circuit, weight_shapes)
        
        # Output combination layer (ultra-small)
        if self.n_measurements > 1:
            self.output_combiner = nn.Linear(self.n_measurements, 1)
        
    def _get_weight_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Get the shapes for quantum circuit weights."""
        # For hardware-efficient ansatz: one parameter per qubit per layer
        return {"weights": (self.n_layers, self.n_qubits)}
    
    def _create_circuit(self):
        """Create the quantum circuit."""
        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            # Data encoding
            if self.encoding == "angle":
                for i in range(min(self.n_inputs, self.n_qubits)):
                    # Apply tanh to bound inputs to [-π, π] range
                    qml.RY(torch.tanh(inputs[i]) * np.pi, wires=i)
            
            # Variational layers with parameter sharing
            for layer in range(self.n_layers):
                # Single-qubit rotations
                for qubit in range(self.n_qubits):
                    qml.RY(weights[layer, qubit], wires=qubit)
                
                # Entangling gates (only if we have multiple qubits)
                if self.n_qubits > 1:
                    for qubit in range(self.n_qubits - 1):
                        qml.CNOT(wires=[qubit, qubit + 1])
                    # Add circular entanglement for better connectivity
                    if self.n_qubits > 2:
                        qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Measurements based on strategy
            if self.measurement_strategy == "multi_pauli":
                if self.n_qubits == 1:
                    return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))]
                else:  # n_qubits == 2
                    return [
                        qml.expval(qml.PauliZ(0)),
                        qml.expval(qml.PauliZ(1)), 
                        qml.expval(qml.PauliX(0))
                    ]
            else:  # single
                return qml.expval(qml.PauliZ(0))
        
        self.circuit = circuit
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the quantum layer.
        
        Args:
            x: Input tensor of shape (batch_size, n_inputs)
            
        Returns:
            Output tensor of shape (batch_size, 1) - probability between 0 and 1
        """
        # Pass through quantum circuit
        quantum_out = self.quantum_layer(x)
        
        # Handle different output shapes
        if self.n_measurements == 1:
            # Single measurement: scale from [-1, 1] to [0, 1]
            output = (quantum_out + 1) / 2
        else:
            # Multiple measurements: combine and scale
            if len(quantum_out.shape) == 1:
                # Add batch dimension if needed
                quantum_out = quantum_out.unsqueeze(0)
            
            # Combine measurements
            combined = self.output_combiner(quantum_out)
            
            # Apply sigmoid to get probability
            output = torch.sigmoid(combined)
        
        return output.squeeze(-1)  # Remove last dimension if size 1
    
    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        total = 0
        for p in self.parameters():
            if p.requires_grad:
                total += p.numel()
        return total
    
    def get_circuit_info(self) -> Dict[str, any]:
        """Get information about the quantum circuit."""
        return {
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "n_measurements": self.n_measurements,
            "encoding": self.encoding,
            "measurement_strategy": self.measurement_strategy,
            "total_quantum_params": self.n_layers * self.n_qubits,
            "total_classical_params": self.output_combiner.weight.numel() + self.output_combiner.bias.numel() if hasattr(self, 'output_combiner') else 0,
            "total_params": self.count_parameters()
        }


class SingleQubitLayer(CompactQuantumLayer):
    """
    Ultra-minimal single qubit quantum layer.
    Absolute minimal parameter count.
    """
    
    def __init__(self, n_layers: int = 2):
        super().__init__(
            n_inputs=1,
            n_qubits=1, 
            n_layers=n_layers,
            measurement_strategy="multi_pauli",
            encoding="angle"
        )


class DualQubitSharedLayer(CompactQuantumLayer):
    """
    2-qubit layer with parameter sharing for enhanced expressivity
    while maintaining low parameter count.
    """
    
    def __init__(self, n_layers: int = 2):
        super().__init__(
            n_inputs=2,
            n_qubits=2,
            n_layers=n_layers, 
            measurement_strategy="multi_pauli",
            encoding="angle"
        )


class AdaptiveQuantumLayer(nn.Module):
    """
    Adaptive quantum layer that can switch between different
    quantum circuits based on performance requirements.
    """
    
    def __init__(self, target_params: int = 10, n_inputs: int = 2):
        super(AdaptiveQuantumLayer, self).__init__()
        
        self.target_params = target_params
        self.n_inputs = n_inputs
        
        # Choose configuration based on parameter budget
        if target_params <= 4:
            # Ultra-minimal: single qubit, 2 layers
            self.quantum_layer = SingleQubitLayer(n_layers=2)
        elif target_params <= 10:
            # Compact: 2 qubits, 2 layers  
            self.quantum_layer = DualQubitSharedLayer(n_layers=2)
        else:
            # Standard: 2 qubits, 3 layers
            self.quantum_layer = DualQubitSharedLayer(n_layers=3)
        
        # Add input projection if needed
        if n_inputs != self.quantum_layer.n_inputs:
            self.input_projection = nn.Linear(n_inputs, self.quantum_layer.n_inputs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, 'input_projection'):
            x = self.input_projection(x)
        return self.quantum_layer(x)
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_quantum_layer(
    layer_type: str = "dual_qubit",
    n_inputs: int = 2,
    **kwargs
) -> nn.Module:
    """
    Factory function to create quantum layers.
    
    Args:
        layer_type: Type of quantum layer
            - "single": Single qubit layer (minimal params)
            - "dual_qubit": 2-qubit shared parameters
            - "adaptive": Automatically choose based on parameter budget
        n_inputs: Number of classical inputs
        **kwargs: Additional arguments for specific layer types
        
    Returns:
        Quantum layer module
    """
    if layer_type == "single":
        return SingleQubitLayer(**kwargs)
    elif layer_type == "dual_qubit":
        return DualQubitSharedLayer(**kwargs)
    elif layer_type == "adaptive":
        return AdaptiveQuantumLayer(n_inputs=n_inputs, **kwargs)
    else:
        return CompactQuantumLayer(n_inputs=n_inputs, **kwargs)


# Utility functions for quantum layer analysis
def analyze_quantum_layer(layer: nn.Module) -> Dict[str, any]:
    """Analyze a quantum layer and return detailed information."""
    info = {
        "layer_type": layer.__class__.__name__,
        "total_parameters": layer.count_parameters()
    }
    
    if hasattr(layer, 'get_circuit_info'):
        info.update(layer.get_circuit_info())
    
    return info


def compare_quantum_layers() -> None:
    """Compare different quantum layer configurations."""
    print("\n" + "="*60)
    print("🔬 QUANTUM LAYER COMPARISON")
    print("="*60)
    
    layers = [
        ("Single Qubit (2 layers)", SingleQubitLayer(n_layers=2)),
        ("Dual Qubit (2 layers)", DualQubitSharedLayer(n_layers=2)), 
        ("Dual Qubit (3 layers)", DualQubitSharedLayer(n_layers=3)),
        ("Adaptive (budget=10)", AdaptiveQuantumLayer(target_params=10, n_inputs=2))
    ]
    
    for name, layer in layers:
        info = analyze_quantum_layer(layer)
        print(f"\n{name}:")
        print(f"  Parameters: {info['total_parameters']}")
        if 'n_qubits' in info:
            print(f"  Qubits: {info['n_qubits']}")
            print(f"  Layers: {info['n_layers']}")
            print(f"  Measurements: {info['n_measurements']}")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    compare_quantum_layers()
