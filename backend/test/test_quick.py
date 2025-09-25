#!/usr/bin/env python3
"""
Quick test script for the new text analysis endpoint.
Use this to verify the endpoint is working before running the full test suite.
"""

import requests
import json
import time

def test_endpoint():
    """Test the new analyze-text endpoint with a simple scam example."""
    
    base_url = "http://localhost:5000"
    
    # Test data - a clear scam example
    test_data = {
        "text": """
        Hello, this is Microsoft technical support. We've detected a virus on your computer.
        Please download TeamViewer immediately so we can fix this urgent problem.
        If you don't act now, your computer will be permanently damaged.
        """
    }
    
    print("🧪 Testing new analyze-text endpoint...")
    print(f"📍 URL: {base_url}/api/guardian/analyze-text")
    print(f"📝 Text: {test_data['text'][:100]}...")
    
    try:
        # Test health first
        health_response = requests.get(f"{base_url}/api/guardian/health", timeout=10)
        if health_response.status_code != 200:
            print(f"❌ Guardian health check failed: {health_response.status_code}")
            return False
            
        health_data = health_response.json()
        print(f"✅ Guardian health: {health_data.get('status')}")
        print(f"🔧 Enhanced mode: {health_data.get('enhanced_mode', False)}")
        
        # Test the new endpoint
        start_time = time.time()
        response = requests.post(
            f"{base_url}/api/guardian/analyze-text",
            json=test_data,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        elapsed_time = time.time() - start_time
        
        print(f"⏱️  Request completed in {elapsed_time:.2f}s")
        print(f"📊 Response status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            
            print("\n📋 ANALYSIS RESULTS:")
            print(f"  Risk Score: {data.get('risk_score', 0):.3f}")
            print(f"  Patterns Detected: {len(data.get('patterns', []))}")
            print(f"  Confidence: {data.get('confidence', 0):.3f}")
            print(f"  Consensus Score: {data.get('consensus_score', 0):.3f}")
            print(f"  Models Used: {data.get('models_used', [])}")
            print(f"  Processing Time: {data.get('processing_time', {}).get('total_time', 0)}ms")
            
            if data.get('patterns'):
                print("\n🎯 DETECTED PATTERNS:")
                for i, pattern in enumerate(data['patterns'][:3], 1):  # Show first 3
                    print(f"  {i}. {pattern.get('type', 'Unknown')} ({pattern.get('severity', 'medium')})")
                    print(f"     Evidence: {pattern.get('evidence', '')[:80]}...")
            
            if data.get('analysis_error'):
                print(f"\n⚠️  Analysis Error: {data['analysis_error']}")
                
            print(f"\n✅ Test completed successfully!")
            return True
            
        else:
            print(f"❌ Request failed: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("❌ Request timed out")
        return False
    except requests.exceptions.ConnectionError:
        print("❌ Connection failed - is the backend running?")
        return False
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        return False

def test_legitimate_text():
    """Test with legitimate text to ensure low risk scores."""
    
    base_url = "http://localhost:5000"
    
    test_data = {
        "text": """
        Hello, this is Jennifer from First National Bank. I'm calling to let you know about 
        new security features on your account. We've added two-factor authentication to 
        protect your online banking. No action is needed from you.
        """
    }
    
    print("\n🧪 Testing with legitimate text...")
    
    try:
        response = requests.post(
            f"{base_url}/api/guardian/analyze-text",
            json=test_data,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            risk_score = data.get('risk_score', 1.0)
            
            print(f"📊 Risk Score: {risk_score:.3f}")
            print(f"📈 Expected: Low risk (< 0.3)")
            
            if risk_score < 0.3:
                print("✅ Legitimate text correctly identified as low risk")
                return True
            else:
                print("❌ Legitimate text incorrectly flagged as high risk")
                return False
        else:
            print(f"❌ Request failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("🚀 Quick Test for LLM Scam Detection API")
    print("=" * 50)
    
    success1 = test_endpoint()
    success2 = test_legitimate_text()
    
    print("\n" + "=" * 50)
    if success1 and success2:
        print("✅ All quick tests passed! Ready for full test suite.")
        print("\nNext steps:")
        print("1. Run full test suite: python test_llm_scam_detection_api.py")
        print("2. Check performance: curl http://localhost:5000/api/guardian/performance")
    else:
        print("❌ Some tests failed. Check backend configuration.")
        print("\nTroubleshooting:")
        print("1. Ensure backend is running: python app.py")
        print("2. Check Ollama is running: ollama list")
        print("3. Verify models are available: curl http://localhost:11434/api/tags")
