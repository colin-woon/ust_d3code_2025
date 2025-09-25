# Gemini AI Integration Setup Guide

This guide will help you set up Google Gemini AI integration for the QuantumBaes Guardian system.

## Overview

The Guardian system uses Google's Gemini AI models for enhanced scam detection and conversational analysis. Gemini provides:

- **Advanced reasoning capabilities** for complex scam pattern detection
- **Structured output** for consistent analysis results
- **Privacy-aware analysis** for sanitized content
- **High-quality content analysis** as a fallback to local models

## Quick Setup

### 1. Get Your Gemini API Key

1. Visit [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key)
2. Sign in with your Google account
3. Click "Get API Key" → "Create API Key"
4. Copy your API key

### 2. Configure Environment Variables

**Option A: Using .env file (Recommended)**
```bash
# In the backend directory
cp .env.example .env
```

Edit the `.env` file and add your API key:
```bash
GEMINI_API_KEY=your_actual_api_key_here
```

**Option B: Using shell environment**
```bash
# Linux/macOS
export GEMINI_API_KEY=your_actual_api_key_here

# Windows (PowerShell)
$env:GEMINI_API_KEY="your_actual_api_key_here"
```

### 3. Verify Setup

Start the backend server:
```bash
cd backend
python app.py
```

Check the Guardian health endpoint:
```bash
curl http://localhost:5000/api/guardian/health
```

You should see `"status": "healthy"` instead of `"status": "degraded"`.

## Configuration Details

### Environment Variables

The system supports multiple environment variable names for compatibility:

| Variable Name | Description | Priority |
|---------------|-------------|----------|
| `GEMINI_API_KEY` | Primary Gemini API key | 1 |
| `GOOGLE_API_KEY` | Alternative Google API key | 2 |
| `GENERATIVE_AI_API_KEY` | Alternative GenAI key | 3 |

### Model Configuration

Default settings in `config.yaml`:
```yaml
guardian:
  gemini:
    model_name: "gemini-2.5-flash"
    temperature: 0.0
    top_p: 0.95
    max_output_tokens: 2048
    timeout: 30
    privacy_aware_mode: true
```

### Analysis Strategy

The system uses an intelligent fallback strategy:

1. **LOCAL_FIRST** (when Gemini is configured): Try local models first, use Gemini for enhancement
2. **LOCAL_ONLY** (when Gemini is not configured): Use only local Ollama models

## Security Best Practices

### API Key Management

✅ **DO:**
- Store API keys in `.env` files (never commit to version control)
- Use environment variables in production
- Rotate API keys regularly
- Use different keys for different environments

❌ **DON'T:**
- Hardcode API keys in source code
- Share API keys in plain text
- Use production keys in development
- Commit `.env` files to git

### Privacy Protection

The system ensures privacy by:
- Only sending **sanitized/filtered** content to Gemini
- Using local models for sensitive PII detection
- Providing clear opt-out mechanisms
- Logging privacy protection status

## Troubleshooting

### Common Issues

**Issue: "Gemini API key not configured"**
```bash
# Check if environment variable is set
echo $GEMINI_API_KEY

# Reload environment if using shell export
source ~/.bashrc  # or ~/.zshrc
```

**Issue: "API returned status 403"**
- Verify your API key is correct
- Check if your Google account has Gemini API access
- Ensure you haven't exceeded rate limits

**Issue: "Connection timeout"**
- Check internet connectivity
- Verify proxy settings if behind corporate firewall
- Try increasing timeout in config.yaml

### Health Check Responses

**Healthy System:**
```json
{
  "status": "healthy",
  "system": {
    "pipeline_status": "healthy",
    "components": {
      "analyzer": {
        "overall_status": "healthy",
        "providers": {
          "gemini": {
            "status": "healthy"
          }
        }
      }
    }
  }
}
```

**Missing API Key (Still Works):**
```json
{
  "status": "healthy",
  "system": {
    "components": {
      "analyzer": {
        "providers": {
          "gemini": {
            "status": "healthy",
            "details": {
              "configured": false,
              "provider_disabled": true
            }
          }
        }
      }
    }
  }
}
```

## Testing

### Basic Functionality Test

```bash
# Test text analysis (works without Gemini)
curl -X POST http://localhost:5000/api/guardian/analyze-text \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, this is a test message for scam detection."}'
```

### Full Audio Analysis Test

```bash
# Test with audio file (requires both local models and optionally Gemini)
curl -X POST http://localhost:5000/api/guardian/analyze \
  -F "audio=@test_audio.wav"
```

## Integration Examples

### Python Script
```python
import os
import requests

# Ensure API key is set
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print("Please set GEMINI_API_KEY environment variable")
    exit(1)

# Test Guardian system
response = requests.get('http://localhost:5000/api/guardian/health')
health = response.json()

if health['status'] == 'healthy':
    print("✅ Guardian system is healthy with Gemini integration")
else:
    print(f"⚠️ Guardian system status: {health['status']}")
```

### Docker Environment
```dockerfile
# In your Dockerfile
ENV GEMINI_API_KEY=${GEMINI_API_KEY}

# Or in docker-compose.yml
environment:
  - GEMINI_API_KEY=${GEMINI_API_KEY}
```

## Support

If you encounter issues:

1. Check the [Gemini API documentation](https://ai.google.dev/gemini-api/docs)
2. Verify your environment variables with the troubleshooting section
3. Check the backend logs for specific error messages
4. Ensure Ollama is running for local model fallback

## Costs and Rate Limits

- **Gemini 2.5 Flash**: ~$0.075 per 1M input tokens, ~$0.30 per 1M output tokens
- **Rate Limits**: 60 requests per minute (configurable)
- **Cost Tracking**: Enabled by default in the system

The system minimizes costs by:
- Using local models as primary analysis
- Only using Gemini for enhancement or fallback
- Implementing intelligent caching
- Providing detailed cost estimates
