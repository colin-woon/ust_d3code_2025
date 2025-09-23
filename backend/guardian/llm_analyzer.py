"""
LLM Analyzer for scam detection using Ollama.
Analyzes transcripts for fraud patterns with focus on financial and tech support scams.
"""

import json
import time
import logging
from typing import Dict, List, Optional, Tuple
import re
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class LLMAnalyzer:
    """Analyzes conversation transcripts for scam patterns using local LLM."""

    # Scam detection prompt template
    SCAM_DETECTION_PROMPT = """You are a meticulous security expert AI, specializing in the detection of financial and tech support scams from conversation transcripts. Your task is to analyze a given transcript, identify scam tactics, and provide a structured JSON analysis.

Your analysis process is as follows:

**Step 1: Chain of Thought Analysis (Your Internal Reasoning)**
First, formulate a step-by-step reasoning process to analyze the transcript. This is your internal monologue and will not be in the final output.
1.  **Initial Read-Through:** Briefly summarize the conversation's purpose and participants.
2.  **Pattern Identification:** Methodically scan the transcript for these specific scam patterns. For each potential pattern, quote the exact evidence.
    - **Urgency/Pressure Tactics:** (e.g., "act now," "limited time," "immediately")
    - **Unusual Money Requests:** (e.g., gift cards, wire transfers, cryptocurrency)
    - **Authority Impersonation:** (e.g., IRS, police, bank, Microsoft, Amazon)
    - **Remote Access Requests:** (e.g., TeamViewer, AnyDesk, LogMeIn)
    - **Personal Information Probing:** (e.g., SSN, passwords, OTP codes, credit card details)
    - **Threats or Intimidation:** (e.g., arrest, account closure, legal action)
    - **"Too Good to Be True" Offers:** (e.g., lottery winnings, inheritance)
    - **Isolation Tactics:** (e.g., "don't tell anyone," "keep this secret")
3.  **Risk Score Rationale:** Based on the patterns found, determine a risk score between 0.0 and 1.0. Justify your score based on the quantity and severity of the indicators using this rubric:
    - **0.0:** No indicators.
    - **0.1-0.3:** One or two low-severity indicators.
    - **0.4-0.6:** Multiple low-severity or one medium-severity indicator.
    - **0.7-0.9:** Multiple medium-severity or one high-severity indicator (e.g., threats, specific money requests).
    - **1.0:** Multiple high-severity indicators; a scam is clearly in progress.
4.  **Final Review:** Double-check your findings to ensure they are accurate and well-supported by the evidence.

**Step 2: Final JSON Output**
After completing your internal analysis, provide your findings as a single, valid JSON object. **This should be the only thing you output.** Do not include any explanatory text before or after the JSON block.

The JSON object must follow this exact schema:
{{
  "risk_score": 0.0 to 1.0 (float),
  "patterns": [
    {{
      "type": "Pattern type from the list",
      "evidence": "Exact quote from the transcript",
      "severity": "low|medium|high",
      "explanation": "Brief explanation of why this is suspicious"
    }}
  ]
}}

If no scam patterns are found, return this exact JSON:
{{
  "risk_score": 0.0,
  "patterns": []
}}

**Transcript to Analyze:**
{transcript}
"""

    def __init__(self, base_url: str = "http://localhost:11434",
                 model: str = "gemma3:1b",
                 timeout: int = 30):
        """
        Initialize LLM Analyzer.

        Args:
            base_url: Ollama API base URL
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        """Create HTTP session with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=3,
            read=3,
            connect=3,
            backoff_factor=0.3,
            status_forcelist=(500, 502, 504)
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def check_health(self) -> bool:
        """
        Check if Ollama service is running and model is available.

        Returns:
            True if service is healthy, False otherwise
        """
        try:
            # Check if Ollama is running
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                logger.warning(f"Ollama service not responding: {response.status_code}")
                return False

            # Check if required model is available
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]

            # Handle model name variations (e.g., "gemma3:1b" or "phi3")
            model_base = self.model.split(':')[0]
            if not any(model_base in name for name in model_names):
                logger.warning(f"Model {self.model} not found. Available models: {model_names}")
                return False

            return True

        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to connect to Ollama: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return False

    def analyze_transcript(self, transcript: str) -> Tuple[Dict, float]:
        """
        Analyze transcript for scam patterns.

        Args:
            transcript: Conversation transcript to analyze

        Returns:
            Tuple of (analysis_result, processing_time)
            analysis_result contains:
                - risk_score: Overall risk score (0-1)
                - patterns: List of detected patterns
                - raw_response: Raw LLM response for debugging
        """
        if not transcript or len(transcript.strip()) < 10:
            return {
                "risk_score": 0.0,
                "patterns": [],
                "error": "Transcript too short for analysis"
            }, 0.0

        start_time = time.time()

        try:
            # Check service health first
            if not self.check_health():
                raise RuntimeError("Ollama service is not available. Please ensure Ollama is running.")

            # Prepare prompt
            prompt = self.SCAM_DETECTION_PROMPT.format(transcript=transcript)

            # Call Ollama API
            logger.info(f"Analyzing transcript with {self.model}...")
            response = self._call_ollama(prompt)

            # Parse response
            analysis = self._parse_llm_response(response)

            processing_time = time.time() - start_time
            logger.info(f"LLM analysis completed in {processing_time:.2f}s")

            return analysis, processing_time

        except Exception as e:
            logger.error(f"LLM analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            return {
                "risk_score": 0.0,
                "patterns": [],
                "error": f"Analysis failed: {str(e)}"
            }, processing_time

    def _call_ollama(self, prompt: str) -> str:
        """
        Call Ollama API with prompt.

        Args:
            prompt: Prompt to send to LLM

        Returns:
            LLM response text
        """
        try:
            # Prepare request
            url = f"{self.base_url}/api/generate"
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for consistent output
                    "top_p": 0.9,
                    "num_predict": 1000,  # Limit response length
                }
            }

            # Make request
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()

            # Extract response
            result = response.json()
            return result.get("response", "")

        except requests.exceptions.Timeout:
            raise RuntimeError(f"LLM request timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to call Ollama API: {str(e)}")

    def _parse_llm_response(self, response: str) -> Dict:
        """
        Parse LLM response to extract structured data.

        Args:
            response: Raw LLM response

        Returns:
            Parsed analysis result
        """
        try:
            # Try to extract JSON from response
            # LLM might include extra text, so we look for JSON pattern
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)

                # Validate structure
                if "risk_score" not in result:
                    result["risk_score"] = 0.0
                if "patterns" not in result:
                    result["patterns"] = []

                # Ensure risk_score is in valid range
                result["risk_score"] = max(0.0, min(1.0, float(result["risk_score"])))

                # Validate patterns
                valid_patterns = []
                for pattern in result.get("patterns", []):
                    if isinstance(pattern, dict) and "type" in pattern and "evidence" in pattern:
                        # Ensure severity is valid
                        if "severity" not in pattern or pattern["severity"] not in ["low", "medium", "high"]:
                            pattern["severity"] = "medium"
                        valid_patterns.append(pattern)

                result["patterns"] = valid_patterns
                result["raw_response"] = response  # Keep for debugging

                return result

            else:
                # No JSON found, return safe default
                logger.warning(f"No JSON found in LLM response: {response[:200]}...")
                return {
                    "risk_score": 0.0,
                    "patterns": [],
                    "raw_response": response,
                    "parse_error": "No valid JSON found in response"
                }

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {str(e)}")
            return {
                "risk_score": 0.0,
                "patterns": [],
                "raw_response": response,
                "parse_error": str(e)
            }
        except Exception as e:
            logger.error(f"Unexpected error parsing LLM response: {str(e)}")
            return {
                "risk_score": 0.0,
                "patterns": [],
                "raw_response": response,
                "error": str(e)
            }


# Factory function
def create_llm_analyzer(config: Dict) -> LLMAnalyzer:
    """
    Create LLM analyzer from configuration.

    Args:
        config: Configuration dictionary with ollama settings

    Returns:
        Configured LLMAnalyzer instance
    """
    ollama_config = config.get("guardian", {}).get("ollama", {})
    return LLMAnalyzer(
        base_url=ollama_config.get("base_url", "http://localhost:11434"),
        model=ollama_config.get("model", "gemma3:1b"),
        timeout=ollama_config.get("timeout", 30)
    )