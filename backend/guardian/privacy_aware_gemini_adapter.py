"""
Privacy-aware Gemini API adapter for enhanced scam detection analysis.
Specifically designed for analyzing sanitized text with privacy placeholders.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


@dataclass
class PrivacyAwareGeminiResult:
    """Result from privacy-aware Gemini API analysis."""
    risk_score: float
    confidence: float
    patterns: List[Dict]
    reasoning: str
    red_flags: List[str]
    legitimacy_indicators: List[str]
    processing_time: float
    model_used: str
    cost_estimate: float
    privacy_impact_score: float  # How much privacy filtering affected analysis
    error: Optional[str] = None


class PrivacyAwareGeminiAdapter:
    """Google Gemini API adapter optimized for privacy-filtered content analysis."""

    # Enhanced prompt specifically designed for privacy-filtered content
    PRIVACY_AWARE_SCAM_ANALYSIS_PROMPT = """You are an expert AI security analyst specializing in fraud detection and social engineering analysis. You are analyzing a conversation transcript that has been privacy-filtered to protect sensitive information.

**CRITICAL CONTEXT:**
- This text has been processed by a privacy filter to remove PII
- Placeholders like [PHONE_NUMBER], [EMAIL_ADDRESS], [PERSON_NAME], [SSN], [CREDIT_CARD], [ACCOUNT_NUMBER], [ADDRESS] represent redacted sensitive information
- The PRESENCE of these placeholders is significant data - it indicates attempts to collect personal information
- Focus on conversation patterns, manipulation tactics, and social engineering techniques
- Consider how privacy filtering might mask or reveal scam indicators

**PRIVACY PLACEHOLDER ANALYSIS:**
- [PHONE_NUMBER], [EMAIL_ADDRESS] = Information harvesting attempts
- [SSN], [CREDIT_CARD], [ACCOUNT_NUMBER] = High-risk financial data requests
- [PERSON_NAME] = Identity targeting or impersonation
- [ADDRESS] = Location targeting or verification scams
- [AMOUNT], [DATE] = Financial manipulation timing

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

**PRIVACY-SPECIFIC INDICATORS:**
- High density of privacy placeholders = intensive data harvesting
- Specific placeholder types reveal scam category
- Sequence of placeholder requests shows escalation
- Mixed placeholder types suggest sophisticated multi-vector attack

**RISK ASSESSMENT SCALE:**
- **0.0-0.2:** Legitimate conversation, minimal privacy placeholders
- **0.3-0.4:** Some suspicious elements, could be legitimate
- **0.5-0.6:** Moderate risk, multiple concerning patterns
- **0.7-0.8:** High risk, clear scam indicators present
- **0.9-1.0:** Very high risk, multiple severe indicators

**CONFIDENCE FACTORS:**
- Clarity of conversation flow
- Consistency of manipulation patterns
- Strength of evidence despite privacy filtering
- Logical coherence of the interaction

**CONVERSATION TRANSCRIPT (Privacy-Filtered):**
---
{transcript}
---

**ANALYSIS REQUIREMENTS:**
Provide a comprehensive analysis focusing on manipulation patterns visible despite privacy filtering. Consider how the presence and pattern of privacy placeholders contributes to the overall risk assessment.

Respond with a valid JSON object containing your complete analysis."""

    def __init__(self, config: Dict):
        """Initialize privacy-aware Gemini adapter."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.gemini_config = self.guardian_config.get("gemini", {})

        # API configuration
        self.api_key = self._get_api_key()
        self.base_url = self.gemini_config.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
        self.timeout = self.gemini_config.get("timeout", 30)
        self.retry_attempts = self.gemini_config.get("retry_attempts", 2)

        # Model configuration
        self.default_model = "gemini-2.5-flash"
        self.model_configs = self.gemini_config.get("model_configs", {})
        
        # Privacy-specific settings
        self.privacy_config = self.guardian_config.get("privacy_filter", {})
        self.analyze_privacy_impact = self.privacy_config.get("analyze_privacy_impact", True)

        # Performance settings
        self.performance_config = self.gemini_config.get("performance", {})
        self.rate_limit_rpm = self.performance_config.get("rate_limit_rpm", 60)
        self.cost_tracking = self.performance_config.get("cost_tracking", True)

        # Session and tracking
        self.session = self._create_session()
        self._last_request_time = 0
        self._request_count = 0
        self._total_cost = 0.0

    def _get_api_key(self) -> str:
        """Get Gemini API key from configured source."""
        source = self.gemini_config.get("api_key_source", "auto")
        
        # Try environment variable
        if source in ["env", "auto"]:
            env_var = self.gemini_config.get("api_key_env_var", "GEMINI_API_KEY") 
            api_key = os.getenv(env_var)
            if api_key:
                return api_key
        
        # Try file
        if source in ["file", "auto"]:
            key_file = self.gemini_config.get("api_key_file", ".gemini_key")
            try:
                with open(key_file, 'r') as f:
                    api_key = f.read().strip()
                if api_key:
                    return api_key
            except FileNotFoundError:
                pass
        
        # Try config (not recommended)
        if source == "config":
            api_key = self.gemini_config.get("api_key")
            if api_key:
                return api_key
        
        raise ValueError(f"Gemini API key not found. Set {self.gemini_config.get('api_key_env_var', 'GEMINI_API_KEY')} environment variable.")

    def _create_session(self) -> requests.Session:
        """Create HTTP session with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=self.retry_attempts,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504)
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def analyze_sanitized_transcript(self, sanitized_text: str, detected_pii: List = None) -> PrivacyAwareGeminiResult:
        """
        Analyze privacy-filtered transcript using Gemini API.

        Args:
            sanitized_text: Privacy-filtered transcript with placeholders
            detected_pii: List of detected PII items for impact analysis

        Returns:
            PrivacyAwareGeminiResult with enhanced analysis
        """
        if not sanitized_text or len(sanitized_text.strip()) < 10:
            return PrivacyAwareGeminiResult(
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                reasoning="Transcript too short for analysis",
                red_flags=[],
                legitimacy_indicators=[],
                processing_time=0.0,
                model_used=self.default_model,
                cost_estimate=0.0,
                privacy_impact_score=0.0,
                error="Transcript too short"
            )

        start_time = time.time()

        try:
            # Enforce rate limiting
            self._enforce_rate_limit()
            
            # Analyze privacy impact
            privacy_impact = self._analyze_privacy_impact(sanitized_text, detected_pii)
            
            # Call Gemini API with privacy-aware prompt
            response = self._call_gemini_api(sanitized_text)
            
            # Parse and validate response
            parsed_result = self._parse_gemini_response(response)
            
            processing_time = time.time() - start_time
            cost_estimate = self._estimate_cost(sanitized_text, response)

            return PrivacyAwareGeminiResult(
                risk_score=parsed_result.get("risk_score", 0.0),
                confidence=parsed_result.get("confidence", 0.0),
                patterns=parsed_result.get("patterns", []),
                reasoning=parsed_result.get("reasoning", ""),
                red_flags=parsed_result.get("red_flags", []),
                legitimacy_indicators=parsed_result.get("legitimacy_indicators", []),
                processing_time=processing_time,
                model_used=self.default_model,
                cost_estimate=cost_estimate,
                privacy_impact_score=privacy_impact,
                error=None
            )

        except Exception as e:
            logger.error(f"Privacy-aware Gemini analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return PrivacyAwareGeminiResult(
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                reasoning="",
                red_flags=[],
                legitimacy_indicators=[],
                processing_time=processing_time,
                model_used=self.default_model,
                cost_estimate=0.0,
                privacy_impact_score=0.0,
                error=str(e)
            )

    def _analyze_privacy_impact(self, sanitized_text: str, detected_pii: List = None) -> float:
        """Analyze how privacy filtering might impact scam detection."""
        if not self.analyze_privacy_impact:
            return 0.0
            
        try:
            # Count privacy placeholders
            placeholder_patterns = [
                "[PHONE_NUMBER]", "[EMAIL_ADDRESS]", "[PERSON_NAME]", "[SSN]",
                "[CREDIT_CARD]", "[ACCOUNT_NUMBER]", "[ADDRESS]", "[AMOUNT]",
                "[DATE]", "[PIN]", "[PASSWORD]", "[BANK_INFO]"
            ]
            
            total_placeholders = sum(sanitized_text.count(pattern) for pattern in placeholder_patterns)
            text_length = len(sanitized_text.split())
            
            if text_length == 0:
                return 0.0
                
            # Calculate density of redacted information
            placeholder_density = total_placeholders / text_length
            
            # Consider types of PII detected
            high_risk_types = ["ssn", "credit_card", "account_number", "pin", "password"]
            detected_high_risk = 0
            
            if detected_pii:
                for pii in detected_pii:
                    pii_type = getattr(pii, 'type', pii.get('type', '')) if hasattr(pii, 'type') or isinstance(pii, dict) else str(pii)
                    if any(risk_type in str(pii_type).lower() for risk_type in high_risk_types):
                        detected_high_risk += 1
            
            # Normalize to 0-1 scale
            privacy_impact = min(1.0, placeholder_density * 10 + detected_high_risk * 0.2)
            
            return privacy_impact
            
        except Exception as e:
            logger.warning(f"Privacy impact analysis failed: {str(e)}")
            return 0.0

    def _enforce_rate_limit(self):
        """Enforce API rate limiting."""
        current_time = time.time()
        
        # Reset counter every minute
        if current_time - self._last_request_time > 60:
            self._request_count = 0
            self._last_request_time = current_time
        
        # Check rate limit
        if self._request_count >= self.rate_limit_rpm:
            sleep_time = 60 - (current_time - self._last_request_time)
            if sleep_time > 0:
                logger.info(f"Rate limit reached, waiting {sleep_time:.2f} seconds")
                time.sleep(sleep_time)
                self._request_count = 0
                self._last_request_time = time.time()
        
        self._request_count += 1

    def _call_gemini_api(self, sanitized_text: str) -> Dict:
        """Call Gemini API with privacy-aware prompt."""
        model_config = self.model_configs.get(self.default_model, {})
        
        # Construct API endpoint
        url = f"{self.base_url}/models/{self.default_model}:generateContent"
        
        # Headers
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key
        }

        # Prepare prompt
        prompt = self.PRIVACY_AWARE_SCAM_ANALYSIS_PROMPT.format(transcript=sanitized_text)

        # Request payload
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": model_config.get("temperature", 0.0),
                "topP": model_config.get("top_p", 0.95),
                "maxOutputTokens": model_config.get("max_output_tokens", 2048),
                "responseMimeType": "application/json"
            }
        }

        # Add safety settings
        safety_settings = model_config.get("safety_settings")
        if safety_settings:
            payload["safetySettings"] = safety_settings

        try:
            response = self.session.post(url, headers=headers, json=payload, timeout=self.timeout)
            
            if response.status_code == 429:
                raise RuntimeError("Gemini API rate limit exceeded")
            elif response.status_code == 403:
                raise RuntimeError("Gemini API access denied - check API key")
            elif response.status_code != 200:
                error_details = response.text[:300]
                raise RuntimeError(f"Gemini API error {response.status_code}: {error_details}")

            result = response.json()
            
            # Extract content
            candidates = result.get("candidates", [])
            if not candidates:
                raise RuntimeError("No candidates returned from Gemini API")
            
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if not parts:
                raise RuntimeError("No content parts returned from Gemini API")
            
            return {
                "text": parts[0].get("text", ""),
                "finish_reason": candidates[0].get("finishReason", ""),
                "usage_metadata": result.get("usageMetadata", {})
            }

        except requests.exceptions.Timeout:
            raise RuntimeError(f"Gemini API request timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Gemini API request failed: {str(e)}")

    def _parse_gemini_response(self, response: Dict) -> Dict:
        """Parse Gemini API response."""
        try:
            response_text = response.get("text", "")
            
            if not response_text:
                raise ValueError("Empty response from Gemini API")

            # Parse JSON response
            try:
                parsed_json = json.loads(response_text)
                return self._validate_response_structure(parsed_json)
            except json.JSONDecodeError as e:
                logger.warning(f"JSON parsing failed: {str(e)}, attempting text extraction")
                return self._extract_data_from_text(response_text)

        except Exception as e:
            logger.error(f"Failed to parse Gemini response: {str(e)}")
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "reasoning": f"Failed to parse response: {str(e)}",
                "red_flags": [],
                "legitimacy_indicators": []
            }

    def _extract_data_from_text(self, text: str) -> Dict:
        """Extract data from text when JSON parsing fails."""
        import re
        
        # Try to extract JSON block
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Fallback: regex extraction
        risk_match = re.search(r'risk[_\s]*score["\s]*:?\s*([0-9.]+)', text, re.IGNORECASE)
        conf_match = re.search(r'confidence["\s]*:?\s*([0-9.]+)', text, re.IGNORECASE)
        
        return {
            "risk_score": float(risk_match.group(1)) if risk_match else 0.5,
            "confidence": float(conf_match.group(1)) if conf_match else 0.6,
            "patterns": [],
            "reasoning": text[:500],
            "red_flags": [],
            "legitimacy_indicators": []
        }

    def _validate_response_structure(self, data: Dict) -> Dict:
        """Validate and normalize response structure."""
        return {
            "risk_score": max(0.0, min(1.0, float(data.get("risk_score", 0.0)))),
            "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.6)))),
            "patterns": data.get("patterns", []),
            "reasoning": str(data.get("reasoning", "")),
            "red_flags": data.get("red_flags", []),
            "legitimacy_indicators": data.get("legitimacy_indicators", [])
        }

    def _estimate_cost(self, input_text: str, response: Dict) -> float:
        """Estimate API call cost."""
        if not self.cost_tracking:
            return 0.0
        
        try:
            usage = response.get("usage_metadata", {})
            prompt_tokens = usage.get("promptTokenCount", len(input_text) // 4)
            candidate_tokens = usage.get("candidatesTokenCount", len(response.get("text", "")) // 4)
            
            # Gemini 2.5 Flash pricing (approximate)
            input_cost = (prompt_tokens / 1_000_000) * 0.075
            output_cost = (candidate_tokens / 1_000_000) * 0.30
            
            total_cost = input_cost + output_cost
            self._total_cost += total_cost
            
            return total_cost
        except Exception as e:
            logger.warning(f"Cost estimation failed: {str(e)}")
            return 0.0

    def check_health(self) -> Dict[str, Any]:
        """Check health of Gemini API connection."""
        try:
            test_url = f"{self.base_url}/models"
            headers = {"x-goog-api-key": self.api_key}
            
            response = self.session.get(test_url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                models = response.json().get("models", [])
                available_models = [m.get("name", "") for m in models if "gemini" in m.get("name", "").lower()]
                
                return {
                    "status": "healthy",
                    "available_models": available_models,
                    "default_model": self.default_model,
                    "privacy_aware": True,
                    "total_cost": self._total_cost,
                    "request_count": self._request_count
                }
            elif response.status_code == 403:
                return {"status": "unhealthy", "error": "API key invalid or access denied"}
            else:
                return {"status": "unhealthy", "error": f"API returned status {response.status_code}"}

        except Exception as e:
            logger.error(f"Gemini health check failed: {str(e)}")
            return {"status": "unhealthy", "error": str(e)}


# Factory function
def create_privacy_aware_gemini_adapter(config: Dict) -> PrivacyAwareGeminiAdapter:
    """Create privacy-aware Gemini adapter from configuration."""
    return PrivacyAwareGeminiAdapter(config)
