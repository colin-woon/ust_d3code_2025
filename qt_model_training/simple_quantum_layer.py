#!/usr/bin/env python3
"""
Simple Quantum Layer Implementation
===================================

A simplified quantum layer that properly handles batching for Phase 3.
This version avoids the complex multi-measurement approach and focuses on stability.
"""

import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
from typing import Dict


class SimpleQuantumLayer(nn.Module):
    """
    Simple quantum layer with proper batch handling.
    Uses a basic 2-qubit circuit with single measurement.
    """
    
    def __init__(self, n_inputs: int = 2, n_qubits: int = 2, n_layers: int = 2):
        super(SimpleQuantumLayer, self).__init__()
        
        self.n_inputs = n_inputs
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Create quantum device
        self.dev = qml.device("default.qubit", wires=n_qubits)
        
        # Create the quantum circuit
        self._create_circuit()
        
        # Create quantum layer with proper weight shapes
        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.qlayer = qml.qnn.TorchLayer(self.circuit, weight_shapes)
        
    def _create_circuit(self):
        """Create a simple quantum circuit."""
        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            # Ensure inputs is the right shape
            if len(inputs.shape) == 1:
                inputs = inputs.unsqueeze(0)
            
            # Data encoding - only use first n_inputs dimensions
            for i in range(min(self.n_inputs, self.n_qubits)):
                if i < inputs.shape[-1]:
                    qml.RY(torch.tanh(inputs[..., i]) * np.pi, wires=i)
            
            # Variational layers
            for layer in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    qml.RY(weights[layer, qubit], wires=qubit)
                
                # Entangling gates
                if self.n_qubits > 1:
                    for qubit in range(self.n_qubits - 1):
                        qml.CNOT(wires=[qubit, qubit + 1])
            
            # Single measurement
            return qml.expval(qml.PauliZ(0))
        
        self.circuit = circuit
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with proper batch handling."""
        # Handle single sample
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
            single_sample = True
        else:
            single_sample = False
            
        # Process each sample in the batch individually
        batch_size = x.shape[0]
        outputs = []
        
        for i in range(batch_size):
            # Get single sample
            sample = x[i:i+1]  # Keep batch dimension
            
            # Pass through quantum circuit
            quantum_out = self.qlayer(sample)
            outputs.append(quantum_out)
        
        # Stack outputs
        result = torch.cat(outputs, dim=0)
        
        # Scale from [-1, 1] to [0, 1]
        result = (result + 1) / 2
        
        # Handle single sample case
        if single_sample:
            result = result.squeeze(0)
            
        return result
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_info(self) -> Dict:
        """Get layer information."""
        return {
            "n_inputs": self.n_inputs,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "parameters": self.count_parameters(),
            "type": "SimpleQuantumLayer"
        }
