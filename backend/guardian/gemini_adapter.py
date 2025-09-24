"""
Modern Gemini API Adapter for QuantumBaes LLM Ensemble System.
Uses the latest google.genai client with Pydantic models for structured output.
Provides seamless integration with reliable, validated responses.
"""

import os
import time
import logging
from typing import Dict, Optional, Any
from dataclasses import dataclass
import threading

# Import google.genai client and Pydantic models
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    logging.warning("Google GenAI library not available. Install with: pip install google-generativeai")

from .models import ScamAnalysisResult, ScamPattern, PatternSeverity

logger = logging.getLogger(__name__)


# No manual schema needed - Pydantic models handle this automatically


@dataclass
class GeminiConfig:
    """Configuration for modern Gemini API integration."""
    api_key: str
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.0
    top_p: float = 0.95
    max_output_tokens: int = 2048
    timeout: int = 30
    cost_tracking: bool = True


class ModernRateLimiter:
    """Rate limiter that works with the google.genai client."""
    
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.requests = []
        self.lock = threading.Lock()
    
    def wait_if_needed(self):
        """Wait if rate limit would be exceeded."""
        with self.lock:
            now = time.time()
            # Remove requests older than 1 minute
            self.requests = [req_time for req_time in self.requests if now - req_time < 60]
            
            if len(self.requests) >= self.requests_per_minute:
                sleep_time = 60 - (now - self.requests[0])
                if sleep_time > 0:
                    logger.info(f"Rate limit reached, waiting {sleep_time:.1f} seconds")
                    time.sleep(sleep_time)
            
            self.requests.append(now)


class ModernGeminiAPIAdapter:
    """
    Modern Gemini API adapter using google.genai client with Pydantic models.
    Provides reliable structured output with automatic validation.
    """
    
    def __init__(self, config: GeminiConfig):
        if not GENAI_AVAILABLE:
            raise RuntimeError("Google GenAI library not available. Install with: pip install google-generativeai")
        
        self.config = config
        self.rate_limiter = ModernRateLimiter()
        self.cost_tracker = {"requests": 0, "estimated_input_tokens": 0, "estimated_output_tokens": 0}
        
        # Initialize the client
        self.client = genai.Client(api_key=config.api_key)
        
        logger.info(f"Modern Gemini adapter initialized with model: {config.model_name}")
    
    def check_health(self) -> Dict[str, Any]:
        """Check if Gemini API is accessible and working."""
        try:
            # Simple test with structured output
            test_response = self.client.models.generate_content(
                model=self.config.model_name,
                contents="What is 2+2?",
                config={
                    "response_mime_type": "application/json",
                    "response_schema": {"type": "object", "properties": {"answer": {"type": "number"}}},
                    "generationConfig": {
                        "temperature": 0.0,
                        "maxOutputTokens": 50
                    }
                }
            )
            
            if test_response and test_response.text:
                return {
                    "status": "healthy",
                    "model": self.config.model_name,
                    "structured_output": True,
                    "test_response": "successful"
                }
            else:
                return {"status": "unhealthy", "error": "No response from Gemini API"}
                
        except Exception as e:
            return {"status": "unhealthy", "error": f"Health check failed: {str(e)}"}
    
    def analyze_transcript(self, prompt: str) -> ScamAnalysisResult:
        """
        Analyze transcript using Gemini 2.5 Flash with structured output.
        
        Args:
            prompt: The analysis prompt including transcript
            
        Returns:
            ScamAnalysisResult: Structured, validated response
        """
        # Apply rate limiting
        self.rate_limiter.wait_if_needed()
        
        start_time = time.time()
        
        try:
            # Use structured output with Pydantic model
            response = self.client.models.generate_content(
                model=self.config.model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ScamAnalysisResult,
                    "generationConfig": {
                        "temperature": self.config.temperature,
                        "topP": self.config.top_p,
                        "maxOutputTokens": self.config.max_output_tokens,
                        "candidateCount": 1
                    }
                }
            )
            
            # Update cost tracking
            if self.config.cost_tracking:
                self._update_cost_tracking(prompt, response.text, time.time() - start_time)
            
            # The response.parsed contains the validated Pydantic model
            if response.parsed:
                logger.debug(f"Successfully parsed structured response with risk_score: {response.parsed.risk_score}")
                return response.parsed
            else:
                # Fallback to parsing the text response
                logger.warning("No parsed response available, trying to parse text")
                import json
                json_data = json.loads(response.text)
                return ScamAnalysisResult(**json_data)
                
        except Exception as e:
            logger.error(f"Gemini structured analysis failed: {str(e)}")
            # Return a safe default response
            return ScamAnalysisResult(
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                reasoning=f"Analysis failed due to error: {str(e)}",
                red_flags=[],
                legitimacy_indicators=[]
            )
    
    def generate_content_raw(self, prompt: str, use_structured_output: bool = False) -> str:
        """
        Generate raw content (for backward compatibility with non-structured calls).
        
        Args:
            prompt: Input prompt
            use_structured_output: Whether to use structured output
            
        Returns:
            Generated response text
        """
        # Apply rate limiting
        self.rate_limiter.wait_if_needed()
        
        start_time = time.time()
        
        try:
            config = {
                "generationConfig": {
                    "temperature": self.config.temperature,
                    "topP": self.config.top_p,
                    "maxOutputTokens": self.config.max_output_tokens,
                    "candidateCount": 1
                }
            }
            
            if use_structured_output:
                config["response_mime_type"] = "application/json"
                config["response_schema"] = ScamAnalysisResult
            
            response = self.client.models.generate_content(
                model=self.config.model_name,
                contents=prompt,
                config=config
            )
            
            # Update cost tracking
            if self.config.cost_tracking:
                self._update_cost_tracking(prompt, response.text, time.time() - start_time)
            
            return response.text
            
        except Exception as e:
            logger.error(f"Gemini raw content generation failed: {str(e)}")
            raise RuntimeError(f"Gemini API request failed: {str(e)}")
    
    def _update_cost_tracking(self, prompt: str, response: str, duration: float):
        """Update cost tracking metrics."""
        self.cost_tracker["requests"] += 1
        # Rough token estimation (1 token ≈ 4 characters)
        self.cost_tracker["estimated_input_tokens"] += len(prompt) // 4
        self.cost_tracker["estimated_output_tokens"] += len(response) // 4
        
        logger.debug(f"Gemini API call completed in {duration:.2f}s, "
                    f"estimated tokens: {len(prompt)//4} in, {len(response)//4} out")
    
    def get_cost_stats(self) -> Dict[str, Any]:
        """Get current cost tracking statistics."""
        return dict(self.cost_tracker)


class ModernGeminiAPIKeyManager:
    """Manages API key retrieval from various sources."""
    
    @staticmethod
    def get_api_key(config: Dict) -> Optional[str]:
        """
        Retrieve Gemini API key from configured source.
        
        Args:
            config: Gemini configuration dictionary
            
        Returns:
            API key if found, None otherwise
        """
        source = config.get("api_key_source", "auto")
        
        # Try direct config (not recommended for production)
        if source in ["config", "auto"] and config.get("api_key"):
            return config["api_key"]
        
        # Try environment variable
        if source in ["env", "auto"]:
            env_var = config.get("api_key_env_var", "GEMINI_API_KEY")
            api_key = os.getenv(env_var)
            if api_key:
                return api_key
        
        # Try file-based key
        if source in ["file", "auto"]:
            key_file = config.get("api_key_file", ".gemini_key")
            try:
                if os.path.exists(key_file):
                    with open(key_file, 'r') as f:
                        return f.read().strip()
            except (IOError, OSError) as e:
                logger.warning(f"Could not read API key file {key_file}: {e}")
        
        return None


def create_modern_gemini_adapter(config: Dict) -> Optional[ModernGeminiAPIAdapter]:
    """
    Factory function to create modern GeminiAPIAdapter from configuration.
    
    Args:
        config: Guardian configuration dictionary
        
    Returns:
        ModernGeminiAPIAdapter instance if API key is available, None otherwise
    """
    gemini_config = config.get("guardian", {}).get("gemini", {})
    
    # Get API key
    api_key = ModernGeminiAPIKeyManager.get_api_key(gemini_config)
    if not api_key:
        logger.warning("Gemini API key not found, Gemini models will be disabled")
        return None
    
    # Get model configuration for Gemini 2.5 Flash
    model_configs = gemini_config.get("model_configs", {})
    gemini_model_config = model_configs.get("gemini-2.5-flash", {})
    
    # Create configuration
    adapter_config = GeminiConfig(
        api_key=api_key,
        model_name="gemini-2.5-flash",
        temperature=gemini_model_config.get("temperature", 0.0),
        top_p=gemini_model_config.get("top_p", 0.95),
        max_output_tokens=gemini_model_config.get("max_output_tokens", 2048),
        timeout=gemini_config.get("timeout", 30),
        cost_tracking=gemini_config.get("performance", {}).get("cost_tracking", True)
    )
    
    return ModernGeminiAPIAdapter(adapter_config)


# Backward compatibility
def create_gemini_adapter(config: Dict) -> Optional[ModernGeminiAPIAdapter]:
    """Backward compatibility wrapper."""
    return create_modern_gemini_adapter(config)
