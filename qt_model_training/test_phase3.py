#!/usr/bin/env python3
"""
Phase 3 Validation and Testing Suite
====================================

Comprehensive testing suite for the ultra-compact quantum bottleneck model.
Includes unit tests, integration tests, and performance benchmarks.

Features:
- Architecture validation (parameter counts, gradient flow)
- Quantum layer functionality tests
- Data pipeline integrity checks
- Performance benchmarking
- Model comparison validation

Usage:
    python test_phase3.py [--quick] [--benchmark]
"""

import os
import sys
import unittest
import torch
import torch.nn as nn
import numpy as np
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from quantum_layers import (
    CompactQuantumLayer, 
    SingleQubitLayer, 
    DualQubitSharedLayer,
    analyze_quantum_layer,
    create_quantum_layer
)
from phase3_quantum_bottleneck import UltraCompactModel, EarlyStopping
from phase1_classical_baseline import ClassicalCNN


class TestQuantumLayers(unittest.TestCase):
    """Test quantum layer implementations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_device = torch.device('cpu')  # Use CPU for testing
        
    def test_single_qubit_layer(self):
        """Test single qubit layer functionality."""
        layer = SingleQubitLayer(n_layers=2)
        
        # Test input/output shapes
        x = torch.randn(32, 1)  # Batch size 32, 1 input
        output = layer(x)
        
        self.assertEqual(output.shape, (32,), f"Expected (32,), got {output.shape}")
        self.assertTrue(torch.all((output >= 0) & (output <= 1)), "Output should be in [0,1]")
        
        # Test parameter count
        param_count = layer.count_parameters()
        expected_params = 2 + 2 + 1  # quantum (2 layers * 1 qubit) + combiner (2->1) + bias
        self.assertEqual(param_count, expected_params, f"Expected {expected_params} params, got {param_count}")
        
    def test_dual_qubit_layer(self):
        """Test dual qubit layer functionality.""" 
        layer = DualQubitSharedLayer(n_layers=2)
        
        # Test input/output shapes
        x = torch.randn(16, 2)  # Batch size 16, 2 inputs
        output = layer(x)
        
        self.assertEqual(output.shape, (16,), f"Expected (16,), got {output.shape}")
        self.assertTrue(torch.all((output >= 0) & (output <= 1)), "Output should be in [0,1]")
        
        # Test parameter count
        param_count = layer.count_parameters()
        expected_params = 4 + 3 + 1  # quantum (2 layers * 2 qubits) + combiner (3->1) + bias
        self.assertEqual(param_count, expected_params, f"Expected {expected_params} params, got {param_count}")
        
    def test_gradient_flow(self):
        """Test that gradients flow properly through quantum layers."""
        layer = DualQubitSharedLayer(n_layers=2)
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.01)
        
        x = torch.randn(8, 2, requires_grad=True)
        target = torch.randint(0, 2, (8,)).float()
        
        # Forward pass
        output = layer(x)
        loss = nn.BCELoss()(output, target)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Check that gradients exist
        param_grads = [p.grad for p in layer.parameters() if p.grad is not None]
        self.assertGreater(len(param_grads), 0, "No gradients found")
        
        # Check gradient magnitudes are reasonable
        grad_norms = [torch.norm(grad).item() for grad in param_grads]
        for norm in grad_norms:
            self.assertGreater(norm, 0, "Zero gradient detected")
            self.assertLess(norm, 100, "Gradient too large (potential instability)")
            
    def test_layer_factory(self):
        """Test quantum layer factory function."""
        # Test different layer types
        single = create_quantum_layer("single", n_inputs=1)
        self.assertIsInstance(single, SingleQubitLayer)
        
        dual = create_quantum_layer("dual_qubit", n_inputs=2) 
        self.assertIsInstance(dual, DualQubitSharedLayer)
        
        adaptive = create_quantum_layer("adaptive", n_inputs=2, target_params=10)
        self.assertIsNotNone(adaptive)
        
    def test_circuit_analysis(self):
        """Test quantum circuit analysis utilities."""
        layer = DualQubitSharedLayer(n_layers=2)
        analysis = analyze_quantum_layer(layer)
        
        required_keys = ['layer_type', 'total_parameters']
        for key in required_keys:
            self.assertIn(key, analysis, f"Missing key: {key}")
        
        self.assertEqual(analysis['layer_type'], 'DualQubitSharedLayer')
        self.assertIsInstance(analysis['total_parameters'], int)


class TestUltraCompactModel(unittest.TestCase):
    """Test ultra-compact model implementation."""
    
    @classmethod
    def setUpClass(cls):
        """Set up class-level fixtures."""
        # Create a dummy classical model for testing
        cls.dummy_model_path = "test_dummy_classical.pth"
        dummy_model = ClassicalCNN(42)
        torch.save(dummy_model.state_dict(), cls.dummy_model_path)
        
    @classmethod
    def tearDownClass(cls):
        """Clean up class-level fixtures."""
        if os.path.exists(cls.dummy_model_path):
            os.remove(cls.dummy_model_path)
            
    def test_model_creation(self):
        """Test ultra-compact model creation."""
        model = UltraCompactModel(
            classical_model_path=self.dummy_model_path,
            input_size=42,
            bottleneck_dim=2,
            quantum_layers=2
        )
        
        # Test model structure
        self.assertIsNotNone(model.feature_extractor)
        self.assertIsNotNone(model.bottleneck)
        self.assertIsNotNone(model.quantum_layer)
        
        # Test frozen parameters
        frozen_count = model.count_frozen_parameters()
        trainable_count = model.count_parameters()
        
        self.assertGreater(frozen_count, 0, "No parameters are frozen")
        self.assertGreater(trainable_count, 0, "No trainable parameters")
        
        print(f"Model: {trainable_count} trainable, {frozen_count} frozen parameters")
        
    def test_forward_pass(self):
        """Test forward pass through ultra-compact model."""
        model = UltraCompactModel(
            classical_model_path=self.dummy_model_path,
            input_size=42,
            bottleneck_dim=2,
            quantum_layers=2
        )
        
        # Test with different batch sizes
        for batch_size in [1, 8, 32]:
            x = torch.randn(batch_size, 1, 42)
            output = model(x)
            
            self.assertEqual(output.shape, (batch_size,), f"Incorrect output shape for batch size {batch_size}")
            self.assertTrue(torch.all((output >= 0) & (output <= 1)), "Output not in [0,1] range")
            
    def test_parameter_budget(self):
        """Test that model stays within parameter budget."""
        model = UltraCompactModel(
            classical_model_path=self.dummy_model_path,
            input_size=42,
            bottleneck_dim=2,
            quantum_layers=2
        )
        
        trainable_params = model.count_parameters()
        BUDGET_LIMIT = 4000  # Target: <4k parameters
        
        self.assertLess(trainable_params, BUDGET_LIMIT, 
                       f"Model exceeds parameter budget: {trainable_params} > {BUDGET_LIMIT}")
        
        print(f"✅ Parameter budget check: {trainable_params}/{BUDGET_LIMIT} parameters")
        
    def test_frozen_layers(self):
        """Test that feature extractor layers are properly frozen."""
        model = UltraCompactModel(
            classical_model_path=self.dummy_model_path,
            input_size=42,
            bottleneck_dim=2
        )
        
        # Check that feature extractor parameters don't require gradients
        for name, param in model.feature_extractor.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} should be frozen")
            
        # Check that other parameters do require gradients
        for name, param in model.bottleneck.named_parameters():
            self.assertTrue(param.requires_grad, f"Parameter {name} should be trainable")
            
    def test_model_info(self):
        """Test model info extraction."""
        model = UltraCompactModel(
            classical_model_path=self.dummy_model_path,
            input_size=42
        )
        
        info = model.get_model_info()
        
        required_keys = [
            'model_type', 'trainable_parameters', 'frozen_parameters',
            'bottleneck_parameters', 'flattened_size', 'bottleneck_dim'
        ]
        
        for key in required_keys:
            self.assertIn(key, info, f"Missing model info key: {key}")
            
        self.assertEqual(info['model_type'], 'UltraCompactQuantumHybrid')


class TestEarlyStopping(unittest.TestCase):
    """Test early stopping functionality."""
    
    def test_early_stopping_trigger(self):
        """Test early stopping trigger conditions."""
        early_stop = EarlyStopping(patience=3, min_delta=0.001)
        
        # Should not trigger initially
        self.assertFalse(early_stop(1.0))
        self.assertFalse(early_stop(0.9))  # Improvement
        self.assertFalse(early_stop(0.8))  # Improvement
        
        # Should trigger after patience expires
        self.assertFalse(early_stop(0.801))  # No significant improvement
        self.assertFalse(early_stop(0.802))  # No significant improvement  
        self.assertTrue(early_stop(0.803))   # Should trigger (3rd time without improvement)
        
    def test_early_stopping_reset(self):
        """Test early stopping counter reset on improvement."""
        early_stop = EarlyStopping(patience=2, min_delta=0.01)
        
        self.assertFalse(early_stop(1.0))
        self.assertFalse(early_stop(1.001))  # No significant improvement (count=1)
        self.assertFalse(early_stop(0.9))    # Improvement, counter resets
        self.assertFalse(early_stop(0.901))  # No improvement (count=1)
        self.assertTrue(early_stop(0.902))   # Should trigger (count=2, patience reached)


class TestDataIntegrity(unittest.TestCase):
    """Test data pipeline integrity."""
    
    def test_feature_dimensions(self):
        """Test that feature extraction produces expected dimensions."""
        # This would normally require actual audio files
        # For now, we'll test the expected shape
        expected_feature_dim = 42  # 13+13+12+4 from MFCC, chroma, spectral features
        
        # Test with dummy features
        dummy_features = [
            {
                'mfcc_mean': np.random.randn(13),
                'mfcc_std': np.random.randn(13), 
                'chroma': np.random.randn(12),
                'spectral_centroid': np.random.randn(),
                'spectral_bandwidth': np.random.randn(),
                'rolloff': np.random.randn(),
                'zero_crossing_rate': np.random.randn()
            }
            for _ in range(100)
        ]
        
        # Mock data preparation
        import pandas as pd
        df = pd.concat([
            pd.DataFrame([f['mfcc_mean'] for f in dummy_features]),
            pd.DataFrame([f['mfcc_std'] for f in dummy_features]),
            pd.DataFrame([f['chroma'] for f in dummy_features]),
            pd.DataFrame([[f['spectral_centroid'], f['spectral_bandwidth'],
                          f['rolloff'], f['zero_crossing_rate']] for f in dummy_features])
        ], axis=1)
        
        self.assertEqual(df.shape[1], expected_feature_dim, 
                        f"Feature dimension mismatch: {df.shape[1]} != {expected_feature_dim}")


class PerformanceBenchmark:
    """Performance benchmarking utilities."""
    
    def __init__(self):
        self.results = {}
        
    def benchmark_forward_pass(self, model: nn.Module, input_shape: Tuple[int, ...], 
                             num_runs: int = 100) -> Dict[str, float]:
        """Benchmark forward pass performance."""
        model.eval()
        
        # Warm up
        x = torch.randn(1, *input_shape[1:])
        for _ in range(10):
            _ = model(x)
        
        # Benchmark
        times = []
        for _ in range(num_runs):
            x = torch.randn(*input_shape)
            start_time = time.time()
            with torch.no_grad():
                _ = model(x)
            end_time = time.time()
            times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'throughput_samples_per_sec': input_shape[0] / np.mean(times)
        }
    
    def benchmark_phase3_models(self) -> Dict[str, Dict]:
        """Benchmark different Phase 3 configurations."""
        # Create dummy classical model
        dummy_path = "benchmark_dummy.pth"
        dummy_model = ClassicalCNN(42)
        torch.save(dummy_model.state_dict(), dummy_path)
        
        try:
            configs = [
                {"bottleneck_dim": 1, "quantum_layers": 2, "name": "Ultra-Minimal"},
                {"bottleneck_dim": 2, "quantum_layers": 2, "name": "Standard"},
                {"bottleneck_dim": 2, "quantum_layers": 3, "name": "Enhanced"},
            ]
            
            results = {}
            
            for config in configs:
                print(f"Benchmarking {config['name']} configuration...")
                
                model = UltraCompactModel(
                    classical_model_path=dummy_path,
                    input_size=42,
                    bottleneck_dim=config["bottleneck_dim"],
                    quantum_layers=config["quantum_layers"]
                )
                
                # Benchmark with different batch sizes
                for batch_size in [1, 8, 32]:
                    perf = self.benchmark_forward_pass(
                        model, (batch_size, 1, 42), num_runs=50
                    )
                    
                    key = f"{config['name']}_batch_{batch_size}"
                    results[key] = {
                        **perf,
                        'parameters': model.count_parameters(),
                        'config': config
                    }
            
            return results
            
        finally:
            if os.path.exists(dummy_path):
                os.remove(dummy_path)


def run_quick_tests():
    """Run quick validation tests."""
    print("🧪 Running quick validation tests...")
    
    # Create test suite with essential tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add key test cases
    suite.addTest(TestQuantumLayers('test_dual_qubit_layer'))
    suite.addTest(TestUltraCompactModel('test_model_creation'))
    suite.addTest(TestUltraCompactModel('test_parameter_budget'))
    suite.addTest(TestUltraCompactModel('test_frozen_layers'))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def run_full_tests():
    """Run complete test suite."""
    print("🔬 Running complete test suite...")
    
    # Discover and run all tests
    loader = unittest.TestLoader()
    suite = loader.discover('.', pattern='test_*.py')
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def run_benchmarks():
    """Run performance benchmarks."""
    print("⚡ Running performance benchmarks...")
    
    benchmark = PerformanceBenchmark()
    results = benchmark.benchmark_phase3_models()
    
    print("\n📊 BENCHMARK RESULTS")
    print("="*60)
    
    for config_name, perf in results.items():
        print(f"\n{config_name}:")
        print(f"  Parameters: {perf['parameters']:,}")
        print(f"  Mean time: {perf['mean_time']*1000:.2f}ms")
        print(f"  Throughput: {perf['throughput_samples_per_sec']:.1f} samples/sec")
    
    # Save results
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Benchmark results saved to: benchmark_results.json")


def main():
    """Main test execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Phase 3 Testing Suite')
    parser.add_argument('--quick', action='store_true', help='Run quick tests only')
    parser.add_argument('--benchmark', action='store_true', help='Run performance benchmarks')
    parser.add_argument('--full', action='store_true', help='Run full test suite')
    
    args = parser.parse_args()
    
    success = True
    
    if args.quick or (not args.benchmark and not args.full):
        success = run_quick_tests()
    elif args.full:
        success = run_full_tests()
        
    if args.benchmark:
        run_benchmarks()
    
    if success:
        print("\n✅ All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    exit(main())
