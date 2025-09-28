#!/usr/bin/env python3
"""
Phase 3 Demonstration Script
============================

Complete demonstration of the ultra-compact quantum bottleneck implementation.
Shows the entire pipeline from model creation to evaluation and comparison.

This script demonstrates:
1. Quantum layer functionality and analysis
2. Ultra-compact model architecture
3. Parameter efficiency comparison
4. Performance evaluation
5. Comprehensive analysis tools

Usage:
    python demo_phase3.py [--show-details] [--run-tests]
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

def check_dependencies() -> bool:
    """Check if all required dependencies are available."""
    required_modules = [
        'torch', 'numpy', 'pennylane', 'sklearn', 
        'matplotlib', 'seaborn', 'pandas', 'joblib'
    ]
    
    missing = []
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    
    if missing:
        print(f"❌ Missing dependencies: {', '.join(missing)}")
        print("Please install with: pip install " + " ".join(missing))
        return False
    
    return True


def demo_quantum_layers():
    """Demonstrate quantum layer functionality."""
    print("\n🔬 QUANTUM LAYER DEMONSTRATION")
    print("="*50)
    
    try:
        from quantum_layers import (
            SingleQubitLayer, DualQubitSharedLayer, 
            analyze_quantum_layer, compare_quantum_layers
        )
        
        # Test single qubit layer
        print("\n1. Single Qubit Layer:")
        single_layer = SingleQubitLayer(n_layers=2)
        single_info = analyze_quantum_layer(single_layer)
        
        x_single = torch.randn(8, 1)
        output_single = single_layer(x_single)
        
        print(f"   Input shape: {x_single.shape}")
        print(f"   Output shape: {output_single.shape}")
        print(f"   Parameters: {single_info['total_parameters']}")
        print(f"   Output range: [{output_single.min():.3f}, {output_single.max():.3f}]")
        
        # Test dual qubit layer
        print("\n2. Dual Qubit Layer:")
        dual_layer = DualQubitSharedLayer(n_layers=2)
        dual_info = analyze_quantum_layer(dual_layer)
        
        x_dual = torch.randn(8, 2)
        output_dual = dual_layer(x_dual)
        
        print(f"   Input shape: {x_dual.shape}")
        print(f"   Output shape: {output_dual.shape}")
        print(f"   Parameters: {dual_info['total_parameters']}")
        print(f"   Output range: [{output_dual.min():.3f}, {output_dual.max():.3f}]")
        
        # Layer comparison
        print("\n3. Layer Comparison:")
        compare_quantum_layers()
        
        return True
        
    except ImportError as e:
        print(f"❌ Error importing quantum layers: {e}")
        return False
    except Exception as e:
        print(f"❌ Error in quantum layer demo: {e}")
        return False


def demo_ultra_compact_model():
    """Demonstrate ultra-compact model architecture."""
    print("\n🏗️  ULTRA-COMPACT MODEL DEMONSTRATION")
    print("="*50)
    
    try:
        from phase1_classical_baseline import ClassicalCNN
        from phase3_quantum_bottleneck import UltraCompactModel
        
        # Create dummy classical model for demonstration
        dummy_path = "demo_classical.pth"
        dummy_model = ClassicalCNN(42)
        torch.save(dummy_model.state_dict(), dummy_path)
        
        print("1. Creating Ultra-Compact Model...")
        
        # Create ultra-compact model
        model = UltraCompactModel(
            classical_model_path=dummy_path,
            input_size=42,
            bottleneck_dim=2,
            quantum_layers=2,
            quantum_type="dual_qubit"
        )
        
        # Model information
        model_info = model.get_model_info()
        print(f"\n2. Model Architecture:")
        print(f"   Model Type: {model_info['model_type']}")
        print(f"   Total Parameters: {model_info['total_parameters']:,}")
        print(f"   Trainable Parameters: {model_info['trainable_parameters']:,}")
        print(f"   Frozen Parameters: {model_info['frozen_parameters']:,}")
        print(f"   Bottleneck Dimension: {model_info['bottleneck_dim']}")
        print(f"   Parameter Reduction: {(1 - model_info['trainable_parameters']/80321)*100:.1f}% vs Phase 1")
        
        # Test forward pass
        print(f"\n3. Forward Pass Test:")
        batch_sizes = [1, 8, 32]
        
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 1, 42)
            with torch.no_grad():
                output = model(x)
            
            print(f"   Batch {batch_size:2d}: Input {x.shape} → Output {output.shape}, Range [{output.min():.3f}, {output.max():.3f}]")
        
        # Parameter breakdown
        print(f"\n4. Parameter Breakdown:")
        bottleneck_params = sum(p.numel() for p in model.bottleneck.parameters())
        quantum_params = model_info['quantum_parameters']
        
        print(f"   Bottleneck Layer: {bottleneck_params:,} parameters")
        print(f"   Quantum Circuit: {quantum_params} parameters")
        print(f"   Efficiency Score: {bottleneck_params + quantum_params} total trainable")
        
        # Cleanup
        if os.path.exists(dummy_path):
            os.remove(dummy_path)
        
        return True
        
    except ImportError as e:
        print(f"❌ Error importing model components: {e}")
        return False
    except Exception as e:
        print(f"❌ Error in model demo: {e}")
        return False


def demo_parameter_efficiency():
    """Demonstrate parameter efficiency across phases."""
    print("\n📊 PARAMETER EFFICIENCY ANALYSIS")
    print("="*50)
    
    # Theoretical parameter counts
    phases = [
        {"name": "Phase 1 (Classical CNN)", "params": 80321, "accuracy": 0.9803},
        {"name": "Phase 2 (Quantum Hybrid)", "params": 8656, "accuracy": 0.9818}, 
        {"name": "Phase 3 (Ultra-Compact)", "params": 1166, "accuracy": 0.9800}  # Estimated
    ]
    
    print("Phase Comparison:")
    print("-" * 70)
    print(f"{'Phase':<25} {'Parameters':<12} {'Accuracy':<10} {'Efficiency':<12}")
    print("-" * 70)
    
    for phase in phases:
        efficiency = phase['accuracy'] / (phase['params'] / 1000)  # Accuracy per 1k params
        print(f"{phase['name']:<25} {phase['params']:<12,} {phase['accuracy']:<10.4f} {efficiency:<12.3f}")
    
    print("-" * 70)
    
    # Reduction percentages
    baseline_params = phases[0]['params']
    print(f"\nParameter Reduction vs Phase 1:")
    for i, phase in enumerate(phases[1:], 1):
        reduction = (1 - phase['params'] / baseline_params) * 100
        print(f"   Phase {i+1}: {reduction:.1f}% reduction ({phase['params']:,} vs {baseline_params:,} params)")
    
    # Efficiency trends
    print(f"\nEfficiency Trends:")
    best_efficiency = max(phase['accuracy'] / (phase['params'] / 1000) for phase in phases)
    for phase in phases:
        efficiency = phase['accuracy'] / (phase['params'] / 1000)
        relative_efficiency = efficiency / best_efficiency * 100
        print(f"   {phase['name']}: {relative_efficiency:.1f}% of optimal efficiency")


def demo_configuration_options():
    """Demonstrate configuration options for Phase 3."""
    print("\n⚙️  CONFIGURATION OPTIONS")
    print("="*50)
    
    # Show default configuration
    default_config = {
        "architecture": {
            "bottleneck_dim": 2,
            "quantum_layers": 2,
            "quantum_type": "dual_qubit"
        },
        "training": {
            "epochs": 30,
            "learning_rate": 0.001,
            "quantum_lr": 0.01,
            "early_stopping_patience": 5
        },
        "evaluation": {
            "save_plots": True,
            "compute_calibration": True
        }
    }
    
    print("1. Default Configuration:")
    print(json.dumps(default_config, indent=2))
    
    # Configuration variants
    variants = [
        {
            "name": "Ultra-Minimal (1D bottleneck)",
            "config": {"bottleneck_dim": 1, "quantum_layers": 2},
            "params_estimate": 580,
            "use_case": "Extreme resource constraints"
        },
        {
            "name": "Standard (2D bottleneck)", 
            "config": {"bottleneck_dim": 2, "quantum_layers": 2},
            "params_estimate": 1166,
            "use_case": "Balanced efficiency and performance"
        },
        {
            "name": "Enhanced (3D bottleneck)",
            "config": {"bottleneck_dim": 3, "quantum_layers": 3}, 
            "params_estimate": 1756,
            "use_case": "Maximum performance within budget"
        }
    ]
    
    print(f"\n2. Configuration Variants:")
    print("-" * 80)
    print(f"{'Variant':<25} {'Est. Params':<12} {'Use Case':<30}")
    print("-" * 80)
    
    for variant in variants:
        print(f"{variant['name']:<25} {variant['params_estimate']:<12,} {variant['use_case']:<30}")
    
    print("-" * 80)


def demo_quantum_circuit_analysis():
    """Demonstrate quantum circuit analysis capabilities."""
    print("\n⚛️  QUANTUM CIRCUIT ANALYSIS")  
    print("="*50)
    
    try:
        from quantum_layers import DualQubitSharedLayer, analyze_quantum_layer
        
        # Create and analyze quantum layer
        layer = DualQubitSharedLayer(n_layers=2)
        analysis = analyze_quantum_layer(layer)
        
        print("1. Circuit Architecture:")
        for key, value in analysis.items():
            if key != 'quantum_info':
                print(f"   {key.replace('_', ' ').title()}: {value}")
        
        # Circuit depth and gate count analysis
        n_qubits = 2
        n_layers = 2
        
        print(f"\n2. Circuit Complexity:")
        print(f"   Qubits: {n_qubits}")
        print(f"   Layers: {n_layers}")
        print(f"   RY Gates: {n_layers * n_qubits} (parameterized)")
        print(f"   CNOT Gates: {n_layers * (n_qubits - 1)} (entangling)")
        print(f"   Circuit Depth: ~{n_layers * 2} (approximate)")
        print(f"   Total Quantum Parameters: {n_layers * n_qubits}")
        
        # Measurement strategy
        print(f"\n3. Measurement Strategy:")
        print(f"   Observables: PauliZ(0), PauliZ(1), PauliX(0)")
        print(f"   Output Dimension: 3")
        print(f"   Classical Combiner: 3→1 Linear layer")
        print(f"   Final Output: Sigmoid probability")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in quantum analysis: {e}")
        return False


def run_quick_validation():
    """Run quick validation tests."""
    print("\n🧪 QUICK VALIDATION TESTS")
    print("="*50)
    
    try:
        from test_phase3 import run_quick_tests
        success = run_quick_tests()
        
        if success:
            print("\n✅ All validation tests passed!")
        else:
            print("\n❌ Some validation tests failed!")
            
        return success
        
    except ImportError:
        print("⚠️  Test module not available")
        return False
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False


def print_usage_examples():
    """Print usage examples for Phase 3."""
    print("\n📚 USAGE EXAMPLES")
    print("="*50)
    
    examples = [
        {
            "title": "Basic Training",
            "command": "python phase3_quantum_bottleneck.py",
            "description": "Train with default configuration"
        },
        {
            "title": "Custom Configuration", 
            "command": "python phase3_quantum_bottleneck.py --config phase3_config.json",
            "description": "Train with custom settings"
        },
        {
            "title": "Quick Validation",
            "command": "python test_phase3.py --quick", 
            "description": "Run essential tests"
        },
        {
            "title": "Full Test Suite",
            "command": "python test_phase3.py --full",
            "description": "Comprehensive testing"
        },
        {
            "title": "Performance Benchmark", 
            "command": "python test_phase3.py --benchmark",
            "description": "Speed and efficiency tests"
        },
        {
            "title": "Model Comparison",
            "command": "python compare_models.py --save-plots --detailed-report",
            "description": "Compare all phases"
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"{i}. {example['title']}:")
        print(f"   Command: {example['command']}")
        print(f"   Purpose: {example['description']}")
        print()


def main():
    """Main demonstration function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Phase 3 Demonstration')
    parser.add_argument('--show-details', action='store_true', help='Show detailed analysis')
    parser.add_argument('--run-tests', action='store_true', help='Run validation tests')
    parser.add_argument('--check-deps', action='store_true', help='Check dependencies only')
    
    args = parser.parse_args()
    
    print("🚀 PHASE 3: ULTRA-COMPACT QUANTUM BOTTLENECK DEMONSTRATION")
    print("="*80)
    
    # Check dependencies first
    if not check_dependencies():
        if args.check_deps:
            return 1
        print("⚠️  Some dependencies missing, but continuing with available features...")
    elif args.check_deps:
        print("✅ All dependencies available!")
        return 0
    
    # Run demonstrations
    demos = [
        ("Quantum Layers", demo_quantum_layers),
        ("Ultra-Compact Model", demo_ultra_compact_model), 
        ("Parameter Efficiency", demo_parameter_efficiency),
        ("Configuration Options", demo_configuration_options),
    ]
    
    if args.show_details:
        demos.append(("Quantum Circuit Analysis", demo_quantum_circuit_analysis))
    
    success_count = 0
    for name, demo_func in demos:
        try:
            if demo_func():
                success_count += 1
        except Exception as e:
            print(f"\n❌ Error in {name} demo: {e}")
    
    # Run tests if requested
    if args.run_tests:
        if run_quick_validation():
            success_count += 1
    
    # Print usage examples
    print_usage_examples()
    
    # Summary
    total_demos = len(demos) + (1 if args.run_tests else 0)
    print(f"\n🎯 DEMONSTRATION SUMMARY")
    print("="*50)
    print(f"Successful demos: {success_count}/{total_demos}")
    
    if success_count == total_demos:
        print("✅ All demonstrations completed successfully!")
        print("\nPhase 3 is ready for training. To get started:")
        print("1. Ensure Phase 1 model is trained")
        print("2. Run: python phase3_quantum_bottleneck.py")
        print("3. Compare results: python compare_models.py --save-plots")
        return 0
    else:
        print("⚠️  Some demonstrations had issues. Check dependencies and setup.")
        return 1


if __name__ == "__main__":
    exit(main())
