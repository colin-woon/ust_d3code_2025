"""
Gemini LLM Provider for QuantumBaes Guardian System.
Handles cloud-based analysis with privacy-aware prompting and structured output.
"""

import os
import json
import time
import logging
from typing import Any, Dict, List, Optional
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
import threading

from ..utils.json_utils import try_parse_json, normalize_json_text

from . import LLMProvider, ProviderType, ProviderStatus, ProviderHealth
from ..models import (
    ScamAnalysisResult, ScamPattern, PatternSeverity, PatternType,
    ModelResult, ModelType, ModelSpecialization
)

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """
    Google Gemini API provider optimized for privacy-filtered content analysis.
    Uses structured output and privacy-aware prompting.
    """

    # Privacy-aware prompt for analyzing sanitized content
    PRIVACY_AWARE_SCAM_ANALYSIS_PROMPT = """You are an expert AI security analyst specializing in fraud detection and social engineering analysis. You are analyzing a conversation transcript that has been privacy-filtered to protect sensitive information.

**CRITICAL CONTEXT:**
- This text has been processed by a privacy filter to remove PII
- Placeholders like [PHONE_NUMBER], [EMAIL_ADDRESS], [PERSON_NAME], [SSN], [CREDIT_CARD], [ACCOUNT_NUMBER], [ADDRESS] represent redacted sensitive information
- The PRESENCE of these placeholders is significant data - it indicates attempts to collect personal information
- Focus on conversation patterns, manipulation tactics, and social engineering techniques

**ENHANCED SCAM DETECTION FRAMEWORK:**

🚨 **URGENCY & PRESSURE TACTICS**
- Time pressure language ("act now", "limited time", "expires today")
- Consequence threats ("account closure", "loss of money", "legal action")
- False deadlines and rushed decision-making

💰 **SUSPICIOUS FINANCIAL REQUESTS**
- Unusual payment methods (gift cards, wire transfers, cryptocurrency)
- Requests for financial data (indicated by [ACCOUNT_NUMBER], [CREDIT_CARD] placeholders)
- Investment "opportunities" with guaranteed returns
- Upfront fee requests

🎭 **AUTHORITY IMPERSONATION**
- Government agency claims (IRS, SSA, FBI, police, courts)
- Tech company impersonation (Microsoft, Apple, Amazon, Google)
- Financial institution fraud (banks, credit card companies)
- Healthcare/insurance impersonation

🖥️ **TECHNICAL MANIPULATION**
- Remote access requests (TeamViewer, AnyDesk, LogMeIn, "help desk")
- Tech support scams ("virus detected", "security breach")
- Software download requests or suspicious links

🔐 **INFORMATION HARVESTING PATTERNS**
- Systematic requests for personal data (evidenced by multiple placeholders)
- "Verification" of information they should already possess
- Phishing under false pretenses
- Sequential data collection attempts

⚡ **THREATS & INTIMIDATION**
- Arrest or legal action threats
- Financial loss intimidation
- Identity theft warnings (ironically while attempting it)
- Intimidation to prevent rational thinking

🎁 **TOO-GOOD-TO-BE-TRUE OFFERS**
- Lottery/prize notifications
- Inheritance claims
- "Free" offers requiring payment
- Unrealistic investment returns

🤫 **ISOLATION & SECRECY TACTICS**
- Instructions not to consult others
- Creating false urgency to prevent verification
- Discouraging contact with authorities or family

**PRIVACY PLACEHOLDER ANALYSIS:**
Consider these placeholder meanings:
- [PHONE_NUMBER], [EMAIL_ADDRESS] = Information harvesting
- [SSN], [CREDIT_CARD], [ACCOUNT_NUMBER] = High-risk financial data requests
- [PERSON_NAME] = Identity targeting or impersonation
- [ADDRESS] = Location targeting or verification scams
- [AMOUNT], [DATE] = Financial manipulation timing

**ANALYSIS REQUIREMENTS:**
1. Provide a risk score from 0.0 (no risk) to 1.0 (definite scam)
2. Rate your confidence from 0.0 (low) to 1.0 (high)
3. Identify specific suspicious patterns with evidence
4. Consider how privacy filtering might affect analysis accuracy
5. Provide reasoning for your assessment

**CONVERSATION TRANSCRIPT:**
{transcript}

Analyze this conversation and provide a comprehensive scam assessment in JSON format."""

    # JSON schema for structured output
    GEMINI_RESPONSE_SCHEMA = {
        "type": "object",
        "required": ["risk_score", "confidence", "patterns", "reasoning", "red_flags", "legitimacy_indicators"],
        "properties": {
            "risk_score": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Overall risk score from 0.0 (no risk) to 1.0 (definite scam)"
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence in the analysis"
            },
            "patterns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["type", "evidence", "severity", "explanation", "confidence"],
                    "properties": {
                        "type": {"type": "string", "description": "Pattern category"},
                        "evidence": {"type": "string", "description": "Quote from transcript"},
                        "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                        "explanation": {"type": "string", "description": "Why this is suspicious"},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                    }
                }
            },
            "reasoning": {
                "type": "string",
                "description": "Step-by-step analysis reasoning"
            },
            "red_flags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of key concerns identified"
            },
            "legitimacy_indicators": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of legitimate elements that suggest not a scam"
            },
            "privacy_impact_assessment": {
                "type": "string",
                "description": "How privacy filtering affected the analysis"
            }
        }
    }

    def __init__(self, config: Dict):
        """Initialize Gemini provider with configuration."""
        super().__init__(config)
        self.provider_type = ProviderType.GEMINI

        # Create Gemini config with automatic environment variable loading
        from ..config_manager import GeminiConfig
        self.gemini_config = GeminiConfig()

        # Check if API key is available
        if not self.gemini_config.api_key:
            logger.warning("Gemini API key not found in environment variables")
            logger.info("Please set GEMINI_API_KEY in your .env file or environment")

        # Create HTTP session
        self.session = self._create_session()

        # Rate limiting
        self.rate_limiter = GeminiRateLimiter()

        # Metrics
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_cost_estimate": 0.0,
            "avg_response_time": 0.0
        }

    def _create_session(self) -> requests.Session:
        """Create HTTP session with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=self.gemini_config.retry_attempts,
            read=self.gemini_config.retry_attempts,
            connect=self.gemini_config.retry_attempts,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504)
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def analyze_transcript(self, transcript: str, sanitized: bool = False,
                         detected_pii: List[Dict] = None) -> ScamAnalysisResult:
        """
        Analyze transcript using Gemini API with privacy-aware prompting.

        Args:
            transcript: Text to analyze (should be sanitized for cloud analysis)
            sanitized: Whether text has been privacy-filtered
            detected_pii: List of detected PII items for context

        Returns:
            ScamAnalysisResult with analysis details
        """
        start_time = time.time()
        self.metrics["total_requests"] += 1

        if not self.gemini_config.api_key:
            logger.warning("Gemini API key not configured - returning fallback result")
            return self._create_empty_result("Gemini provider not configured - API key missing")

        if not transcript or len(transcript.strip()) < 10:
            logger.warning("Transcript too short for analysis")
            return self._create_empty_result("Transcript too short for analysis")

        try:
            # Rate limiting
            self.rate_limiter.wait_if_needed()

            # Prepare prompt
            prompt = self.PRIVACY_AWARE_SCAM_ANALYSIS_PROMPT.format(transcript=transcript)

            # Call Gemini API
            response_data = self._call_gemini_api(prompt, detected_pii or [])

            # Parse response
            result = self._parse_gemini_response(response_data, detected_pii or [])

            # Update metrics
            processing_time = time.time() - start_time
            self.metrics["successful_requests"] += 1
            self.metrics["avg_response_time"] = (
                (self.metrics["avg_response_time"] * (self.metrics["successful_requests"] - 1) + processing_time) /
                self.metrics["successful_requests"]
            )

            # Estimate cost (rough calculation)
            input_tokens = len(prompt.split()) * 1.3  # Rough token estimate
            output_tokens = len(str(response_data).split()) * 1.3
            cost_estimate = (input_tokens * 0.000075 + output_tokens * 0.0003) / 1000  # Gemini Flash pricing
            self.metrics["total_cost_estimate"] += cost_estimate

            logger.info(f"Gemini analysis completed in {processing_time:.2f}s (risk: {result.risk_score:.2f})")
            return result

        except Exception as e:
            self.metrics["failed_requests"] += 1
            logger.error(f"Gemini analysis failed: {str(e)}")
            return self._create_empty_result(f"Analysis failed: {str(e)}")

    def _call_gemini_api(self, prompt: str, detected_pii: List[Dict]) -> Dict:
        """Call Gemini API with structured output."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_config.model_name}:generateContent"

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.gemini_config.api_key
        }

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": self.gemini_config.temperature,
                "topP": self.gemini_config.top_p,
                "maxOutputTokens": self.gemini_config.max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": self.GEMINI_RESPONSE_SCHEMA
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
            ]
        }

        if detected_pii:
            pii_summary = ", ".join(sorted({pii.get("type", "unknown").lower() for pii in detected_pii}))
            placeholder_context = f"\nDetected placeholders: {pii_summary or 'unknown'}"
            payload["contents"][0]["parts"][0]["text"] = prompt + placeholder_context
            payload["generationConfig"]["maxOutputTokens"] = min(
                self.gemini_config.max_output_tokens + 512,
                4096,
            )

        timeout_budget = self.gemini_config.timeout + (5 if detected_pii else 0)
        response = self.session.post(url, headers=headers, json=payload, timeout=timeout_budget)
        response.raise_for_status()

        result = response.json()

        # Extract content from Gemini response format
        if "candidates" in result and result["candidates"]:
            candidate = result["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                text_content = candidate["content"]["parts"][0].get("text", "{}")
                parsed = try_parse_json(text_content)
                if parsed:
                    return parsed.data
                snippet = text_content[:200].replace("\n", " ")
                logger.error("Failed to parse Gemini JSON response", extra={
                    "snippet": snippet,
                    "raw_response": text_content
                })
                return {"error": f"Invalid JSON response: {snippet}"}

        return {"error": "No valid response from Gemini API"}

    def _parse_gemini_response(self, response_data: Dict, detected_pii: List[Dict]) -> ScamAnalysisResult:
        """Parse Gemini API response into ScamAnalysisResult."""
        if "error" in response_data:
            raise RuntimeError(response_data["error"])

        # Convert patterns to Pydantic models
        patterns = self._convert_patterns(response_data.get("patterns", []))

        # Create ScamAnalysisResult
        return ScamAnalysisResult(
            risk_score=max(0.0, min(1.0, response_data.get("risk_score", 0.0))),
            confidence=max(0.0, min(1.0, response_data.get("confidence", 0.5))),
            patterns=patterns,
            reasoning=response_data.get("reasoning", "Gemini analysis completed"),
            red_flags=response_data.get("red_flags", []),
            legitimacy_indicators=response_data.get("legitimacy_indicators", [])
        )

    def _convert_patterns(self, patterns_data: List[Dict]) -> List[ScamPattern]:
        """Convert pattern dictionaries to Pydantic models."""
        patterns = []

        for pattern_dict in patterns_data:
            if not isinstance(pattern_dict, dict):
                continue

            try:
                # Map string severity to enum
                severity_str = pattern_dict.get("severity", "medium").lower()
                severity = PatternSeverity.HIGH if severity_str == "high" else \
                          PatternSeverity.LOW if severity_str == "low" else \
                          PatternSeverity.MEDIUM

                pattern = ScamPattern(
                    type=pattern_dict.get("type", "Other Suspicious Pattern"),
                    evidence=pattern_dict.get("evidence", ""),
                    severity=severity,
                    explanation=pattern_dict.get("explanation", ""),
                    confidence=max(0.0, min(1.0, float(pattern_dict.get("confidence", 0.5))))
                )
                patterns.append(pattern)
            except (ValueError, TypeError) as e:
                logger.warning(f"Failed to convert pattern: {e}")
                continue

        return patterns

    def _create_empty_result(self, error_message: str) -> ScamAnalysisResult:
        """Create empty result with error message."""
        return ScamAnalysisResult(
            risk_score=0.0,
            confidence=0.0,
            patterns=[],
            reasoning=error_message,
            red_flags=[],
            legitimacy_indicators=[]
        )

    def check_health(self) -> ProviderHealth:
        """Check health of Gemini API."""
        if not self.gemini_config.api_key:
            return ProviderHealth(
                status=ProviderStatus.HEALTHY,  # Don't mark as unavailable for missing key
                details={
                    "configured": False,
                    "reason": "API key not configured",
                    "setup_instructions": "Set GEMINI_API_KEY environment variable or see .env.example",
                    "provider_disabled": True
                },
                error=None  # Not an error, just not configured
            )

        try:
            # Simple test request
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_config.model_name}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.gemini_config.api_key
            }

            payload = {
                "contents": [{"parts": [{"text": "What is 2+2?"}]}],
                "generationConfig": {"maxOutputTokens": 10}
            }

            response = self.session.post(url, headers=headers, json=payload, timeout=10)

            if response.status_code == 200:
                return ProviderHealth(
                    status=ProviderStatus.HEALTHY,
                    details={
                        "model": self.gemini_config.model_name,
                        "api_endpoint": url,
                        "metrics": self.metrics.copy()
                    }
                )
            else:
                return ProviderHealth(
                    status=ProviderStatus.UNHEALTHY,
                    details={"status_code": response.status_code},
                    error=f"API returned status {response.status_code}"
                )

        except Exception as e:
            logger.error(f"Gemini health check failed: {str(e)}")
            return ProviderHealth(
                status=ProviderStatus.UNAVAILABLE,
                details={},
                error=str(e)
            )

    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return [self.gemini_config.model_name] if self.gemini_config.api_key else []

    def get_metrics(self) -> Dict[str, Any]:
        """Get provider metrics."""
        return self.metrics.copy()


class GeminiRateLimiter:
    """Rate limiter for Gemini API requests."""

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


# Register the provider
from . import ProviderFactory

ProviderFactory.register_provider(ProviderType.GEMINI, GeminiProvider)