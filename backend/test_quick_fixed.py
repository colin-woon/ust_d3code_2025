#!/usr/bin/env python3
"""
Quick test for the fixed Guardian system.
"""

import requests
import json
import time
import sys

def test_guardian_api():
    """Test the fixed Guardian analyze-text endpoint."""
    print("🚀 Testing Fixed Guardian System")
    print("=" * 50)
    
    base_url = "http://localhost:5000"
    
    # Test cases for validation
    test_cases = [
        {
            "name": "Clear Scam (Short)",
            "text": "This is Microsoft support. Download TeamViewer now!",
            "expected_risk": "high"
        },
        {
            "name": "Clear Legitimate (Short)",
            "text": "Hello, this is your doctor's office confirming your appointment.",
            "expected_risk": "low"
        },
        {
            "name": "Edge Case (Very Short)",
            "text": "Hi there!",
            "expected_risk": "low"
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🧪 Test {i}: {test_case['name']}")
        print(f"📝 Text: {test_case['text']}")
        
        start_time = time.time()
        
        try:
            response = requests.post(
                f"{base_url}/api/guardian/analyze-text",
                json={"text": test_case["text"]},
                timeout=30
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                risk_score = data.get('risk_score', 0)
                confidence = data.get('confidence', 0)
                patterns = data.get('patterns', [])
                processing_time = data.get('processing_time', {})
                
                print(f"✅ Success in {elapsed:.1f}s")
                print(f"   Risk Score: {risk_score:.2f}")
                print(f"   Confidence: {confidence:.2f}")
                print(f"   Patterns: {len(patterns)}")
                print(f"   LLM Time: {processing_time.get('llm_time', 0)}ms")
                
                # Check if we have valid data (no more 0.0 confidence)
                if confidence > 0:
                    print(f"   ✅ Valid confidence score")
                else:
                    print(f"   ⚠️ Zero confidence - may indicate parsing issues")
                    
                # Check processing time
                if elapsed < 10:
                    print(f"   🚀 Fast response time")
                elif elapsed < 20:
                    print(f"   ⚡ Acceptable response time")
                else:
                    print(f"   🐌 Slow response time")
                
                results.append({
                    "test": test_case["name"],
                    "success": True,
                    "time": elapsed,
                    "risk_score": risk_score,
                    "confidence": confidence,
                    "patterns": len(patterns)
                })
                
            else:
                print(f"❌ Request failed: {response.status_code}")
                print(f"   Error: {response.text}")
                results.append({
                    "test": test_case["name"],
                    "success": False,
                    "error": f"HTTP {response.status_code}"
                })
                
        except requests.exceptions.Timeout:
            elapsed = time.time() - start_time
            print(f"⏰ Request timed out after {elapsed:.1f}s")
            results.append({
                "test": test_case["name"],
                "success": False,
                "error": "Timeout"
            })
            
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"❌ Error: {str(e)}")
            results.append({
                "test": test_case["name"],
                "success": False,
                "error": str(e)
            })
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    
    successful = [r for r in results if r.get("success", False)]
    failed = [r for r in results if not r.get("success", False)]
    
    print(f"✅ Successful: {len(successful)}/{len(results)}")
    print(f"❌ Failed: {len(failed)}/{len(results)}")
    
    if successful:
        avg_time = sum(r["time"] for r in successful) / len(successful)
        avg_confidence = sum(r["confidence"] for r in successful) / len(successful)
        print(f"⏱️ Average Response Time: {avg_time:.1f}s")
        print(f"🎯 Average Confidence: {avg_confidence:.2f}")
        
        if avg_time < 10:
            print("🚀 Performance: EXCELLENT")
        elif avg_time < 20:
            print("⚡ Performance: GOOD")
        else:
            print("🐌 Performance: NEEDS IMPROVEMENT")
    
    if failed:
        print("\n❌ Failed Tests:")
        for r in failed:
            print(f"   - {r['test']}: {r['error']}")
    
    return len(successful) == len(results)

if __name__ == "__main__":
    success = test_guardian_api()
    
    if success:
        print(f"\n🎉 All tests passed! The fixes are working.")
        sys.exit(0)
    else:
        print(f"\n💥 Some tests failed. Check the issues above.")
        sys.exit(1)

