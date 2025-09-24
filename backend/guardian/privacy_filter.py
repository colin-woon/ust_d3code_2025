"""
Privacy-preserving filter for sanitizing sensitive information before cloud analysis.
Uses local Ollama models to detect and redact PII, financial data, and personal details.
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Any
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class PIIType(Enum):
    """Types of personally identifiable information."""
    SSN = "social_security_number"
    CREDIT_CARD = "credit_card_number"
    PHONE = "phone_number"
    EMAIL = "email_address"
    NAME = "person_name"
    ADDRESS = "street_address"
    DATE_OF_BIRTH = "date_of_birth"
    ACCOUNT_NUMBER = "account_number"
    ROUTING_NUMBER = "routing_number"
    PIN = "pin_code"
    PASSWORD = "password"
    LICENSE_PLATE = "license_plate"
    DRIVER_LICENSE = "driver_license"
    PASSPORT = "passport_number"
    BANK_INFO = "banking_information"
    TAX_ID = "tax_id"


@dataclass
class PIIDetection:
    """Detected PII item with metadata."""
    type: PIIType
    value: str
    confidence: float
    start_pos: int
    end_pos: int
    replacement: str


@dataclass
class PrivacyFilterResult:
    """Result from privacy filtering operation."""
    sanitized_text: str
    detected_pii: List[PIIDetection]
    risk_level: str  # low, medium, high
    processing_time: float
    model_used: str
    confidence: float
    error: Optional[str] = None


class PrivacyFilter:
    """Privacy filter using local Ollama models for PII detection and sanitization."""

    # Enhanced PII detection prompt with specific instructions
    PII_DETECTION_PROMPT = """You are an expert privacy protection specialist. Your task is to identify and sanitize personally identifiable information (PII) and sensitive data from the following text.

**IMPORTANT INSTRUCTIONS:**
1. Identify ALL types of sensitive information
2. Replace sensitive data with appropriate placeholders
3. Preserve the meaning and context for fraud analysis
4. Be thorough but avoid false positives

**SENSITIVE DATA TYPES TO DETECT:**

🆔 **PERSONAL IDENTIFIERS**
- Full names (first, middle, last names)
- Social Security Numbers (XXX-XX-XXXX, XXXXXXXXX)
- Driver's license numbers
- Passport numbers
- Government ID numbers

💳 **FINANCIAL INFORMATION**
- Credit/debit card numbers (16-digit, 15-digit)
- Bank account numbers
- Routing numbers
- PINs and passwords
- CVV codes
- Account balances and amounts

📱 **CONTACT INFORMATION**
- Phone numbers (all formats: (XXX) XXX-XXXX, XXX-XXX-XXXX, etc.)
- Email addresses
- Physical addresses (street, city, state, zip)
- P.O. Box numbers

🏢 **LOCATION & ORGANIZATION**
- Specific company names (if personally identifying)
- Workplace addresses
- School names and addresses

**REPLACEMENT GUIDELINES:**
- Names → [PERSON_NAME]
- Phone numbers → [PHONE_NUMBER]
- Email → [EMAIL_ADDRESS]
- SSN → [SSN]
- Credit cards → [CREDIT_CARD]
- Addresses → [ADDRESS]
- Account numbers → [ACCOUNT_NUMBER]
- Dollar amounts → [AMOUNT]
- Dates → [DATE] (if personally identifying like DOB)

**OUTPUT REQUIREMENTS:**
Provide ONLY a valid JSON response with this exact structure:

{{
  "sanitized_text": "Text with PII replaced by placeholders",
  "detected_pii": [
    {{
      "type": "phone_number|email|ssn|credit_card|name|address|account_number|etc",
      "original_value": "The original sensitive value",
      "replacement": "[PLACEHOLDER_USED]",
      "confidence": 0.0-1.0,
      "reasoning": "Why this was flagged as PII"
    }}
  ],
  "risk_level": "low|medium|high",
  "confidence": 0.0-1.0,
  "reasoning": "Overall assessment of PII risk"
}}

**TEXT TO ANALYZE:**
---
{text}
---

**YOUR ANALYSIS:**"""

    # Fallback regex patterns for critical PII types
    REGEX_PATTERNS = {
        PIIType.SSN: [
            r'\b\d{3}-\d{2}-\d{4}\b',
            r'\b\d{9}\b',
            r'\b\d{3}\s\d{2}\s\d{4}\b'
        ],
        PIIType.CREDIT_CARD: [
            r'\b4\d{3}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',  # Visa
            r'\b5[1-5]\d{2}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',  # Mastercard
            r'\b3[47]\d{2}[\s-]?\d{6}[\s-]?\d{5}\b',  # Amex
            r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'  # Generic 16-digit
        ],
        PIIType.PHONE: [
            r'\b\(\d{3}\)\s?\d{3}-\d{4}\b',
            r'\b\d{3}-\d{3}-\d{4}\b',
            r'\b\d{3}\.\d{3}\.\d{4}\b',
            r'\b\d{10}\b'
        ],
        PIIType.EMAIL: [
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        ]
    }

    def __init__(self, config: Dict):
        """Initialize privacy filter with configuration."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.privacy_config = self.guardian_config.get("privacy_filter", {})
        self.ollama_config = self.guardian_config.get("ollama", {})

        # Privacy-specific settings
        self.enabled = self.privacy_config.get("enabled", True)
        self.primary_model = self.privacy_config.get("primary_model", "gemma3:4b-it-qat")
        self.fallback_model = self.privacy_config.get("fallback_model", "qwen3:4b")
        self.use_regex_fallback = self.privacy_config.get("use_regex_fallback", True)
        self.strict_mode = self.privacy_config.get("strict_mode", True)

        # Ollama connection
        self.base_url = self.ollama_config.get("base_url", "http://localhost:11434").rstrip('/')
        self.timeout = self.ollama_config.get("timeout", 30)
        self.retry_attempts = self.ollama_config.get("retry_attempts", 2)

        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        """Create HTTP session with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=self.retry_attempts,
            read=self.retry_attempts,
            connect=self.retry_attempts,
            backoff_factor=0.5,
            status_forcelist=(500, 502, 504)
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def filter_text(self, text: str) -> PrivacyFilterResult:
        """
        Filter text to remove PII and sensitive information.

        Args:
            text: Raw text to filter

        Returns:
            PrivacyFilterResult with sanitized text and detected PII
        """
        if not self.enabled:
            return PrivacyFilterResult(
                sanitized_text=text,
                detected_pii=[],
                risk_level="low",
                processing_time=0.0,
                model_used="disabled",
                confidence=1.0
            )

        start_time = time.time()

        try:
            # Try LLM-based filtering first
            result = self._llm_based_filtering(text)
            
            if result.error and self.use_regex_fallback:
                logger.warning(f"LLM filtering failed, using regex fallback: {result.error}")
                result = self._regex_based_filtering(text)

            result.processing_time = time.time() - start_time
            return result

        except Exception as e:
            logger.error(f"Privacy filtering failed completely: {str(e)}")
            processing_time = time.time() - start_time
            
            # Emergency fallback: basic regex
            if self.use_regex_fallback:
                try:
                    result = self._regex_based_filtering(text)
                    result.processing_time = processing_time
                    result.error = f"LLM failed, used regex fallback: {str(e)}"
                    return result
                except Exception as fallback_error:
                    logger.error(f"Even regex fallback failed: {str(fallback_error)}")

            # Ultimate fallback: return original text with error
            return PrivacyFilterResult(
                sanitized_text=text,
                detected_pii=[],
                risk_level="unknown",
                processing_time=processing_time,
                model_used="failed",
                confidence=0.0,
                error=f"All filtering methods failed: {str(e)}"
            )

    def _llm_based_filtering(self, text: str) -> PrivacyFilterResult:
        """Use LLM for intelligent PII detection and filtering."""
        try:
            # Try primary model first
            try:
                return self._filter_with_model(text, self.primary_model)
            except Exception as e:
                logger.warning(f"Primary model {self.primary_model} failed: {str(e)}")
                # Try fallback model
                return self._filter_with_model(text, self.fallback_model)

        except Exception as e:
            return PrivacyFilterResult(
                sanitized_text=text,
                detected_pii=[],
                risk_level="unknown",
                processing_time=0.0,
                model_used="failed",
                confidence=0.0,
                error=f"LLM filtering failed: {str(e)}"
            )

    def _filter_with_model(self, text: str, model: str) -> PrivacyFilterResult:
        """Filter text using a specific Ollama model."""
        prompt = self.PII_DETECTION_PROMPT.format(text=text)
        
        try:
            response = self._call_ollama(model, prompt)
            parsed_result = self._parse_filter_response(response)
            
            return PrivacyFilterResult(
                sanitized_text=parsed_result.get("sanitized_text", text),
                detected_pii=self._convert_detected_pii(parsed_result.get("detected_pii", [])),
                risk_level=parsed_result.get("risk_level", "medium"),
                processing_time=0.0,  # Set by caller
                model_used=model,
                confidence=parsed_result.get("confidence", 0.7),
                error=None
            )

        except Exception as e:
            raise RuntimeError(f"Model {model} filtering failed: {str(e)}")

    def _regex_based_filtering(self, text: str) -> PrivacyFilterResult:
        """Fallback regex-based PII detection and filtering."""
        sanitized_text = text
        detected_pii = []

        # Apply regex patterns
        for pii_type, patterns in self.REGEX_PATTERNS.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, sanitized_text, re.IGNORECASE))
                for match in matches:
                    replacement = self._get_replacement_token(pii_type)
                    
                    detection = PIIDetection(
                        type=pii_type,
                        value=match.group(),
                        confidence=0.8,  # Regex patterns are fairly reliable
                        start_pos=match.start(),
                        end_pos=match.end(),
                        replacement=replacement
                    )
                    detected_pii.append(detection)
                    
                    # Replace in text
                    sanitized_text = sanitized_text[:match.start()] + replacement + sanitized_text[match.end():]

        # Assess risk level
        if len(detected_pii) >= 3:
            risk_level = "high"
        elif len(detected_pii) >= 1:
            risk_level = "medium"
        else:
            risk_level = "low"

        return PrivacyFilterResult(
            sanitized_text=sanitized_text,
            detected_pii=detected_pii,
            risk_level=risk_level,
            processing_time=0.0,  # Set by caller
            model_used="regex_fallback",
            confidence=0.6  # Lower confidence for regex-only
        )

    def _convert_detected_pii(self, pii_list: List[Dict]) -> List[PIIDetection]:
        """Convert parsed PII detections to PIIDetection objects."""
        converted = []
        
        for item in pii_list:
            try:
                # Map string type to enum
                pii_type_str = item.get("type", "").lower()
                pii_type = self._map_pii_type(pii_type_str)
                
                detection = PIIDetection(
                    type=pii_type,
                    value=item.get("original_value", ""),
                    confidence=float(item.get("confidence", 0.5)),
                    start_pos=0,  # LLM doesn't provide position
                    end_pos=0,
                    replacement=item.get("replacement", "[REDACTED]")
                )
                converted.append(detection)
            except Exception as e:
                logger.warning(f"Failed to convert PII detection: {str(e)}")
                continue

        return converted

    def _map_pii_type(self, type_str: str) -> PIIType:
        """Map string PII type to enum."""
        type_mapping = {
            "phone_number": PIIType.PHONE,
            "email": PIIType.EMAIL,
            "ssn": PIIType.SSN,
            "social_security_number": PIIType.SSN,
            "credit_card": PIIType.CREDIT_CARD,
            "credit_card_number": PIIType.CREDIT_CARD,
            "name": PIIType.NAME,
            "person_name": PIIType.NAME,
            "address": PIIType.ADDRESS,
            "street_address": PIIType.ADDRESS,
            "account_number": PIIType.ACCOUNT_NUMBER,
            "banking_information": PIIType.BANK_INFO,
            "pin": PIIType.PIN,
            "pin_code": PIIType.PIN,
            "password": PIIType.PASSWORD
        }
        
        return type_mapping.get(type_str, PIIType.NAME)  # Default fallback

    def _get_replacement_token(self, pii_type: PIIType) -> str:
        """Get appropriate replacement token for PII type."""
        token_mapping = {
            PIIType.SSN: "[SSN]",
            PIIType.CREDIT_CARD: "[CREDIT_CARD]",
            PIIType.PHONE: "[PHONE_NUMBER]",
            PIIType.EMAIL: "[EMAIL_ADDRESS]",
            PIIType.NAME: "[PERSON_NAME]",
            PIIType.ADDRESS: "[ADDRESS]",
            PIIType.DATE_OF_BIRTH: "[DATE_OF_BIRTH]",
            PIIType.ACCOUNT_NUMBER: "[ACCOUNT_NUMBER]",
            PIIType.ROUTING_NUMBER: "[ROUTING_NUMBER]",
            PIIType.PIN: "[PIN]",
            PIIType.PASSWORD: "[PASSWORD]",
            PIIType.BANK_INFO: "[BANK_INFO]"
        }
        
        return token_mapping.get(pii_type, "[REDACTED]")

    def _call_ollama(self, model: str, prompt: str) -> str:
        """Call Ollama API for PII detection."""
        try:
            url = f"{self.base_url}/api/generate"
            
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,  # Deterministic for privacy
                    "top_p": 0.95,
                    "num_predict": 2000  # Allow longer responses for detailed PII analysis
                }
            }

            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()

            result = response.json()
            return result.get("response", "")

        except requests.exceptions.Timeout:
            raise RuntimeError(f"Privacy filter request timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to call Ollama API for privacy filtering: {str(e)}")

    def _parse_filter_response(self, response: str) -> Dict:
        """Parse LLM response for privacy filtering."""
        try:
            # Clean response
            cleaned_response = self._clean_response(response)
            
            # Extract JSON
            json_data = self._extract_json_robust(cleaned_response)
            
            if json_data:
                return {
                    "sanitized_text": json_data.get("sanitized_text", ""),
                    "detected_pii": json_data.get("detected_pii", []),
                    "risk_level": json_data.get("risk_level", "medium"),
                    "confidence": float(json_data.get("confidence", 0.7)),
                    "reasoning": json_data.get("reasoning", "")
                }
            else:
                raise ValueError("No valid JSON found in response")

        except Exception as e:
            logger.error(f"Failed to parse privacy filter response: {str(e)}")
            raise

    def _clean_response(self, response: str) -> str:
        """Clean response by removing extra formatting."""
        # Remove thinking tags
        cleaned = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        # Remove markdown code blocks
        cleaned = re.sub(r'```json\s*', '', cleaned)
        cleaned = re.sub(r'```\s*', '', cleaned)
        # Remove extra whitespace
        cleaned = cleaned.strip()
        return cleaned

    def _extract_json_robust(self, text: str) -> Optional[Dict]:
        """Extract JSON with multiple fallback methods."""
        # Method 1: Standard JSON extraction
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Method 2: Find largest valid JSON block
        brace_depth = 0
        start_idx = -1
        for i, char in enumerate(text):
            if char == '{':
                if brace_depth == 0:
                    start_idx = i
                brace_depth += 1
            elif char == '}':
                brace_depth -= 1
                if brace_depth == 0 and start_idx != -1:
                    try:
                        json_str = text[start_idx:i+1]
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        continue
        
        return None

    def check_health(self) -> Dict[str, Any]:
        """Check health of privacy filter components."""
        try:
            if not self.enabled:
                return {"status": "disabled", "message": "Privacy filter is disabled"}

            # Check Ollama connection
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return {"status": "unhealthy", "error": f"Ollama service not responding: {response.status_code}"}

            # Check configured models
            available_models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in available_models]
            
            primary_available = any(self.primary_model.split(':')[0] in name for name in model_names)
            fallback_available = any(self.fallback_model.split(':')[0] in name for name in model_names)

            return {
                "status": "healthy" if (primary_available or fallback_available) else "degraded",
                "enabled": self.enabled,
                "primary_model": self.primary_model,
                "primary_available": primary_available,
                "fallback_model": self.fallback_model,
                "fallback_available": fallback_available,
                "regex_fallback": self.use_regex_fallback,
                "strict_mode": self.strict_mode
            }

        except Exception as e:
            logger.error(f"Privacy filter health check failed: {str(e)}")
            return {"status": "unhealthy", "error": str(e)}


# Factory function
def create_privacy_filter(config: Dict) -> PrivacyFilter:
    """Create privacy filter from configuration."""
    return PrivacyFilter(config)
