#!/usr/bin/env python3
"""
Test script for Gemini 2.5 Flash integration with structured output.
Demonstrates the enhanced ensemble analysis capabilities.
"""

import asyncio
import yaml
import sys
import os
from guardian.enhanced_llm_analyzer_with_gemini import create_enhanced_llm_analyzer_with_gemini

# Test transcripts with different complexity levels
TEST_TRANSCRIPTS = {
    "simple_scam": """
    Caller: Hello, this is Microsoft technical support. We detected a virus on your computer.
    User: Really? What kind of virus?
    Caller: A very dangerous one. You need to download TeamViewer so I can fix it remotely.
    User: How much will this cost?
    Caller: Nothing, but if you don't fix it now, your computer will crash permanently.
    """,
    
    "complex_scam": """
    Caller: Good afternoon, this is Sarah from your bank's fraud prevention department. 
    User: Which bank?
    Caller: Wells Fargo. We've detected suspicious activity on your account ending in 4567.
    User: I do have an account there...
    Caller: Yes, someone tried to transfer $2,500 to a foreign account. We blocked it, but we need to verify your identity to secure your account.
    User: What do you need?
    Caller: Just confirm your online banking password so we can reset the security protocols.
    User: Shouldn't you already have that information?
    Caller: We do, but for security reasons, we need verbal confirmation. This is standard procedure.
    """,
    
    "legitimate_call": """
    Caller: Hi, this is Jennifer from Dr. Smith's office calling to remind you about your appointment tomorrow at 2 PM.
    User: Oh yes, thank you for the reminder.
    Caller: Is this still a good number to reach you at?
    User: Yes, this works.
    Caller: Great! Please arrive 15 minutes early to complete any paperwork. Do you have any questions?
    User: No, I think I'm all set.
    Caller: Perfect, we'll see you tomorrow at 2 PM.
    """
}

async def test_analyzer():
    """Test the enhanced analyzer with Gemini integration."""
    print("🧪 Testing Gemini 2.5 Flash Integration\n")
    
    # Load configuration
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print("❌ config.yaml not found. Please run from the backend directory.")
        return
    
    # Create enhanced analyzer
    try:
        analyzer = create_enhanced_llm_analyzer_with_gemini(config)
        print("✅ Enhanced analyzer created successfully")
    except Exception as e:
        print(f"❌ Failed to create analyzer: {e}")
        return
    
    # Test health check
    print("\n📋 Health Check:")
    health = analyzer.check_health()
    
    for service, status in health.items():
        if service == "status":
            print(f"  Overall: {status}")
        else:
            service_status = status.get("status", "unknown")
            print(f"  {service.title()}: {service_status}")
            
            if service_status == "healthy" and "models" in status:
                models = status["models"]
                if isinstance(models, list) and models:
                    print(f"    Available models: {', '.join(models[:3])}{'...' if len(models) > 3 else ''}")
    
    if health.get("status") != "healthy":
        print("\n⚠️  Some services are not healthy, but continuing with test...")
    
    # Test analysis with different transcript types
    print("\n📋 Testing Analysis on Different Transcript Types:")
    
    for transcript_type, transcript in TEST_TRANSCRIPTS.items():
        print(f"\n🔍 Testing: {transcript_type.replace('_', ' ').title()}")
        print("-" * 50)
        
        try:
            result, processing_time = analyzer.analyze_transcript(transcript.strip())
            
            print(f"⏱️  Processing time: {processing_time:.2f}s")
            print(f"🎯 Risk score: {result.get('risk_score', 0.0):.2f}")
            print(f"🔍 Confidence: {result.get('confidence', 0.0):.2f}")
            
            # Show models used if available
            models_used = result.get("models_used", [])
            if models_used:
                print(f"🤖 Models used: {', '.join(models_used)}")
            
            # Show key patterns
            patterns = result.get("patterns", [])
            if patterns:
                print("🚩 Key patterns detected:")
                for i, pattern in enumerate(patterns[:3], 1):
                    print(f"   {i}. {pattern.get('type', 'Unknown')} (severity: {pattern.get('severity', 'unknown')})")
            
            # Show reasoning if available
            reasoning = result.get("reasoning", "")
            if reasoning and len(reasoning) > 0:
                print(f"💭 Reasoning: {reasoning[:100]}{'...' if len(reasoning) > 100 else ''}")
            
            # Check for errors
            if result.get("error"):
                print(f"⚠️  Error: {result['error']}")
            
        except Exception as e:
            print(f"❌ Analysis failed: {e}")
    
    # Test cost tracking if available
    print("\n📋 Cost Tracking:")
    try:
        cost_stats = analyzer.get_cost_stats()
        print(f"  Gemini usage: {cost_stats.get('gemini', 'Not available')}")
    except Exception as e:
        print(f"  Could not retrieve cost stats: {e}")
    
    print("\n✅ Testing completed!")

def main():
    """Main test function."""
    # Check if we're in the right directory
    if not os.path.exists("config.yaml"):
        print("❌ Error: config.yaml not found.")
        print("Please run this script from the backend directory:")
        print("cd backend && python test_gemini_integration.py")
        sys.exit(1)
    
    # Check for API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key and not os.path.exists(".gemini_key"):
        print("⚠️  Warning: No Gemini API key found.")
        print("Set GEMINI_API_KEY environment variable or create .gemini_key file")
        print("The test will still run with local models only.\n")
    
    # Run the test
    asyncio.run(test_analyzer())

if __name__ == "__main__":
    main()
