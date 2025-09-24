#!/usr/bin/env python3
"""
Setup script for Gemini 2.5 Flash integration with QuantumBaes.
This script enables the enhanced LLM ensemble with structured output support.
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path

def main():
    """Setup Gemini 2.5 Flash integration."""
    print("🚀 Setting up Gemini 2.5 Flash integration for QuantumBaes...")
    
    # Check if we're in the right directory
    if not os.path.exists("config.yaml"):
        print("❌ Error: config.yaml not found. Please run this script from the backend directory.")
        sys.exit(1)
    
    # Step 1: Check for API key
    print("\n📋 Step 1: Checking for Gemini API key...")
    api_key = check_api_key()
    
    if not api_key:
        print("\n⚠️  No Gemini API key found!")
        print("Please set your API key using one of these methods:")
        print("1. Environment variable: export GEMINI_API_KEY='your_key_here'")
        print("2. Create .gemini_key file: echo 'your_key_here' > .gemini_key")
        print("\nGet your API key from: https://aistudio.google.com/app/apikey")
        
        choice = input("\nDo you want to set the API key now? (y/n): ").lower()
        if choice == 'y':
            key = input("Enter your Gemini API key: ").strip()
            if key:
                # Save to .gemini_key file
                with open(".gemini_key", "w") as f:
                    f.write(key)
                os.chmod(".gemini_key", 0o600)  # Secure permissions
                print("✅ API key saved to .gemini_key")
                api_key = key
            else:
                print("❌ No API key provided. Exiting.")
                sys.exit(1)
        else:
            print("❌ API key required for Gemini integration. Exiting.")
            sys.exit(1)
    else:
        print("✅ Gemini API key found")
    
    # Step 2: Test API key
    print("\n📋 Step 2: Testing API connection...")
    if test_api_key(api_key):
        print("✅ API key is valid and working")
    else:
        print("❌ API key test failed. Please check your key and try again.")
        sys.exit(1)
    
    # Step 3: Update Guardian init to use enhanced analyzer
    print("\n📋 Step 3: Updating Guardian initialization...")
    update_guardian_init()
    print("✅ Guardian initialization updated")
    
    # Step 4: Install required dependencies
    print("\n📋 Step 4: Checking dependencies...")
    install_dependencies()
    print("✅ Dependencies checked")
    
    # Step 5: Test the integration
    print("\n📋 Step 5: Testing integration...")
    if test_integration():
        print("✅ Integration test passed")
    else:
        print("⚠️  Integration test failed, but basic setup is complete")
    
    print("\n🎉 Gemini 2.5 Flash integration setup complete!")
    print("\nThe system now supports:")
    print("• Local Ollama models (fast, no cost)")
    print("• Gemini 2.5 Flash (high quality, structured output)")
    print("• Intelligent fallback strategies")
    print("• Automatic error handling")
    
    print("\nTo use the enhanced system:")
    print("1. Restart your Flask server")
    print("2. The system will automatically use Gemini for complex cases")
    print("3. Monitor usage via logs and cost tracking")

def check_api_key():
    """Check for Gemini API key in various locations."""
    # Check environment variable
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key
    
    # Check .gemini_key file
    if os.path.exists(".gemini_key"):
        with open(".gemini_key", "r") as f:
            return f.read().strip()
    
    return None

def test_api_key(api_key):
    """Test if the API key works."""
    try:
        import requests
        
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        response = requests.get(
            url,
            params={"key": api_key},
            timeout=10
        )
        
        if response.status_code == 200:
            models = response.json().get("models", [])
            # Check if Gemini 2.5 Flash is available
            gemini_models = [
                model.get("name", "").split("/")[-1] 
                for model in models 
                if "gemini-2.5-flash" in model.get("name", "")
            ]
            
            if gemini_models:
                print(f"✅ Found Gemini models: {', '.join(gemini_models)}")
                return True
            else:
                print("⚠️  API key works but Gemini 2.5 Flash not found")
                return True  # Key works, model might be available later
        else:
            print(f"❌ API test failed with status {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return False

def update_guardian_init():
    """Update Guardian __init__.py to use enhanced analyzer."""
    init_file = Path("guardian/__init__.py")
    
    if not init_file.exists():
        print("❌ Guardian __init__.py not found")
        return
    
    content = init_file.read_text()
    
    # Check if already updated
    if "enhanced_llm_analyzer_with_gemini" in content:
        print("✅ Guardian already configured for Gemini")
        return
    
    # Add import for enhanced analyzer with Gemini
    if "from .enhanced_llm_analyzer import" in content:
        content = content.replace(
            "from .enhanced_llm_analyzer import EnhancedLLMAnalyzer, create_enhanced_llm_analyzer",
            "from .enhanced_llm_analyzer import EnhancedLLMAnalyzer, create_enhanced_llm_analyzer\nfrom .enhanced_llm_analyzer_with_gemini import EnhancedLLMAnalyzerWithGemini, create_enhanced_llm_analyzer_with_gemini"
        )
    
    # Update factory function to use Gemini-enabled analyzer
    if "def create_guardian_system(config: dict):" in content:
        # Replace the enhanced analyzer creation
        content = content.replace(
            "llm_analyzer = create_enhanced_llm_analyzer(config)",
            "llm_analyzer = create_enhanced_llm_analyzer_with_gemini(config)"
        )
    
    # Write updated content
    init_file.write_text(content)

def install_dependencies():
    """Install any additional dependencies if needed."""
    # The integration uses only standard libraries and existing dependencies
    # No additional installations needed
    pass

def test_integration():
    """Test the integration with a simple analysis."""
    try:
        # Add the guardian directory to Python path
        sys.path.insert(0, os.path.abspath('.'))
        
        from guardian.enhanced_llm_analyzer_with_gemini import create_enhanced_llm_analyzer_with_gemini
        import yaml
        
        # Load config
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        # Create analyzer
        analyzer = create_enhanced_llm_analyzer_with_gemini(config)
        
        # Test health check
        health = analyzer.check_health()
        
        if health.get("status") == "healthy":
            print("✅ Health check passed")
            return True
        elif health.get("gemini", {}).get("status") == "healthy":
            print("✅ Gemini integration working")
            return True
        else:
            print(f"⚠️  Health check: {health}")
            return False
            
    except Exception as e:
        print(f"⚠️  Integration test error: {e}")
        return False

if __name__ == "__main__":
    main()
