#!/usr/bin/env python3
"""
Simple test script that doesn't require external dependencies.
Tests the optimized model hierarchy directly.
"""

import json
import time
import sys
import os

# Add backend to path
sys.path.append(os.path.dirname(__file__))

from guardian import create_guardian_system
import yaml

def load_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def test_optimized_hierarchy():
    """Test the new performance-optimized model hierarchy."""
    
    print("🚀 Testing Optimized Model Hierarchy")
    print("=" * 50)
    
    try:
        # Load config
        config = load_config()
        
        # Show the new hierarchy
        ensemble = config['guardian']['llm_ensemble']
        print(f"📊 Model Hierarchy:")
        print(f"  Primary (Fast): {ensemble['primary_model']}")
        print(f"  Secondary (Balanced): {ensemble['validation_model']}")
        print(f"  Ensemble Enabled: {ensemble['enabled']}")
        print(f"  Min Models Required: {ensemble['min_models_required']}")
        print(f"  Consensus Threshold: {ensemble['consensus_threshold']}")
        
        # Initialize guardian system
        print(f"\n🔧 Initializing Guardian System...")
        start_time = time.time()
        
        system = create_guardian_system(config)
        init_time = time.time() - start_time
        
        print(f"✅ System initialized in {init_time:.2f}s")
        print(f"🎯 Enhanced Mode: {system['enhanced']}")
        
        # Test simple analysis
        test_text = "Hello, this is Microsoft support. Please download TeamViewer immediately."
        
        print(f"\n🧪 Testing Analysis...")
        print(f"📝 Text: {test_text[:60]}...")
        
        analysis_start = time.time()
        
        # Test LLM analysis
        llm_analysis, llm_time = system['llm_analyzer'].analyze_transcript(test_text)
        
        analysis_time = time.time() - analysis_start
        
        print(f"\n📊 Results:")
        print(f"  Risk Score: {llm_analysis.get('risk_score', 0):.3f}")
        print(f"  Confidence: {llm_analysis.get('confidence', 0):.3f}")
        print(f"  Consensus Score: {llm_analysis.get('consensus_score', 0):.3f}")
        print(f"  Models Used: {llm_analysis.get('models_used', [])}")
        print(f"  Patterns Found: {len(llm_analysis.get('patterns', []))}")
        
        print(f"\n⏱️  Performance:")
        print(f"  LLM Analysis: {llm_time:.2f}s")
        print(f"  Total Time: {analysis_time:.2f}s")
        
        # Show detected patterns
        patterns = llm_analysis.get('patterns', [])
        if patterns:
            print(f"\n🎯 Detected Patterns:")
            for i, pattern in enumerate(patterns[:3], 1):
                print(f"  {i}. {pattern.get('type', 'Unknown')} ({pattern.get('severity', 'medium')})")
        
        print(f"\n✅ Test completed successfully!")
        
        # Performance assessment
        if analysis_time < 10:
            print(f"🚀 Performance: EXCELLENT (< 10s)")
        elif analysis_time < 20:
            print(f"⚡ Performance: GOOD (< 20s)")
        elif analysis_time < 30:
            print(f"⚠️  Performance: ACCEPTABLE (< 30s)")
        else:
            print(f"🐌 Performance: SLOW (> 30s)")
            
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_model_availability():
    """Check which models are actually available."""
    
    print("\n🔍 Checking Model Availability...")
    
    try:
        import subprocess
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')[1:]  # Skip header
            print(f"📦 Available Models:")
            for line in lines:
                if line.strip():
                    parts = line.split()
                    name = parts[0]
                    size = parts[2] if len(parts) > 2 else "Unknown"
                    print(f"  • {name} ({size})")
        else:
            print(f"❌ Failed to get model list: {result.stderr}")
            
    except Exception as e:
        print(f"❌ Error checking models: {str(e)}")

if __name__ == "__main__":
    print("🎯 Performance-Optimized LLM Test")
    print("Testing 2-model hierarchy: gemma3:4b-it-qat → qwen3:4b")
    
    # Check model availability first
    test_model_availability()
    
    # Run the main test
    success = test_optimized_hierarchy()
    
    if success:
        print(f"\n🎉 All tests passed! The optimized hierarchy is working.")
    else:
        print(f"\n💥 Tests failed. Check the configuration and models.")
        
    sys.exit(0 if success else 1)
