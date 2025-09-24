"""
Enhanced LLM Analyzer for scam detection using multi-model ensemble.
Supports sophisticated prompt engineering, confidence scoring, and adaptive weighting.
"""

import json
import time
import logging
import statistics
from typing import Dict, List, Optional, Tuple, Any
import re
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from dataclasses import dataclass
from enum import Enum
import concurrent.futures
import threading

logger = logging.getLogger(__name__)


class ModelSpecialization(Enum):
    REASONING = "reasoning"
    GENERAL = "general"
    COMPLEX = "complex"


@dataclass
class ModelResult:
    """Result from a single model analysis."""
    model_name: str
    risk_score: float
    confidence: float
    patterns: List[Dict]
    processing_time: float
    raw_response: str
    specialization: str
    error: Optional[str] = None


@dataclass
class EnsembleResult:
    """Final ensemble analysis result."""
    risk_score: float
    confidence: float
    uncertainty: float
    patterns: List[Dict]
    model_results: List[ModelResult]
    consensus_score: float
    decision_rationale: str
    processing_time: float


class EnhancedLLMAnalyzer:
    """Multi-model ensemble analyzer for sophisticated scam detection."""

    # Enhanced scam detection prompt with chain-of-thought reasoning
    ENHANCED_SCAM_DETECTION_PROMPT = """You are an expert AI security analyst specializing in fraud detection and social engineering analysis. Your task is to analyze a conversation transcript and determine if it contains scam patterns.

**ANALYSIS METHODOLOGY:**

**Step 1: Initial Assessment**
- Read the entire transcript carefully
- Identify the conversation context and participants
- Note any immediate red flags or suspicious elements

**Step 2: Pattern Detection**
Systematically analyze for these scam indicators:

🚨 **URGENCY & PRESSURE TACTICS**
- Time pressure ("act now", "limited time", "expires today")
- Consequences for delay ("account will be closed", "you'll lose money")
- Artificial deadlines and rush tactics

💰 **SUSPICIOUS FINANCIAL REQUESTS**
- Unusual payment methods (gift cards, wire transfers, cryptocurrency, prepaid cards)
- Requests for banking information or account access
- Investment "opportunities" with guaranteed returns
- Requests for upfront fees or taxes

🎭 **AUTHORITY IMPERSONATION**
- Claims to be from government agencies (IRS, SSA, FBI, police)
- Tech company impersonation (Microsoft, Apple, Amazon, Google)
- Financial institution impersonation (banks, credit cards)
- Healthcare or insurance claims

🖥️ **TECHNICAL MANIPULATION**
- Remote access requests (TeamViewer, AnyDesk, LogMeIn, "help desk")
- Tech support scams ("virus detected", "computer compromised")
- Requests to download software or visit suspicious websites

🔐 **INFORMATION HARVESTING**
- Requests for sensitive data (SSN, passwords, PINs, verification codes)
- Phishing for personal information under false pretenses
- "Verification" requests for information they should already have

⚡ **THREATS & INTIMIDATION**
- Threats of arrest, legal action, or account closure
- Creating fear of financial loss or identity theft
- Intimidation tactics to prevent rational thinking

🎁 **TOO-GOOD-TO-BE-TRUE OFFERS**
- Lottery winnings, inheritance notifications
- "Free" offers requiring payment for processing
- Investment schemes with unrealistic returns

🤫 **ISOLATION & SECRECY**
- Instructions not to tell family, friends, or authorities
- Creating false urgency to prevent consultation
- Discouraging verification of claims

**Step 3: Contextual Analysis**
- Consider the sophistication level of the approach
- Evaluate emotional manipulation techniques
- Assess the logical consistency of claims
- Note any linguistic anomalies or inconsistencies

**Step 4: Risk Assessment**
Determine risk score (0.0-1.0) based on:
- **0.0-0.2:** No indicators, legitimate conversation
- **0.3-0.4:** Minor suspicious elements, possibly legitimate
- **0.5-0.6:** Multiple suspicious elements, moderate risk
- **0.7-0.8:** Clear scam indicators, high risk
- **0.9-1.0:** Multiple high-severity indicators, definite scam

**Step 5: Confidence Assessment**
Rate your confidence (0.0-1.0) in the analysis based on:
- Clarity of the conversation
- Strength of evidence found
- Consistency of indicators
- Completeness of the transcript

**OUTPUT REQUIREMENTS:**
Provide ONLY a valid JSON response with this exact structure:

{{
  "risk_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "patterns": [
    {{
      "type": "Pattern category name",
      "evidence": "Exact quote from transcript",
      "severity": "low|medium|high",
      "explanation": "Why this is suspicious",
      "confidence": 0.0-1.0
    }}
  ],
  "reasoning": "Step-by-step analysis summary",
  "red_flags": ["List", "of", "key", "concerns"],
  "legitimacy_indicators": ["List", "of", "legitimate", "elements"]
}}

**CONVERSATION TRANSCRIPT TO ANALYZE:**
---
{transcript}
---

**YOUR ANALYSIS:**"""

    # Explicit JSON-only prompt with clear examples
    FAST_SCAM_DETECTION_PROMPT = """Is this text a scam? Respond with JSON only:

{{"risk_score": 0.8, "confidence": 0.9, "patterns": []}}

Text: {transcript}

JSON:"""

    # Specialized prompts for different model types (with consistent JSON format)
    REASONING_FOCUSED_PROMPT = """You are a logic and reasoning expert analyzing this conversation for scam patterns. Focus on:
- Logical inconsistencies in claims
- Reasoning fallacies used by potential scammers
- Sequential logic of the conversation flow
- Cost-benefit analysis of proposed actions

Use step-by-step reasoning to evaluate each claim made in the conversation.

**OUTPUT REQUIREMENTS:**
Provide ONLY a valid JSON response with this exact structure:

{{
  "risk_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "patterns": [
    {{
      "type": "Pattern category name",
      "evidence": "Exact quote from transcript",
      "severity": "low|medium|high",
      "explanation": "Why this is suspicious",
      "confidence": 0.0-1.0
    }}
  ],
  "reasoning": "Step-by-step analysis summary",
  "red_flags": ["List", "of", "key", "concerns"],
  "legitimacy_indicators": ["List", "of", "legitimate", "elements"]
}}

**CONVERSATION TRANSCRIPT TO ANALYZE:**
---
{transcript}
---

**YOUR ANALYSIS:**"""

    GENERAL_ANALYSIS_PROMPT = """You are a fraud detection specialist. Analyze this conversation comprehensively for scam indicators.
Focus on overall conversation patterns, language use, and standard scam tactics.

**OUTPUT REQUIREMENTS:**
Provide ONLY a valid JSON response with this exact structure:

{{
  "risk_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "patterns": [
    {{
      "type": "Pattern category name",
      "evidence": "Exact quote from transcript",
      "severity": "low|medium|high",
      "explanation": "Why this is suspicious",
      "confidence": 0.0-1.0
    }}
  ],
  "reasoning": "Step-by-step analysis summary",
  "red_flags": ["List", "of", "key", "concerns"],
  "legitimacy_indicators": ["List", "of", "legitimate", "elements"]
}}

**CONVERSATION TRANSCRIPT TO ANALYZE:**
---
{transcript}
---

**YOUR ANALYSIS:**"""

    COMPLEX_ANALYSIS_PROMPT = """You are an expert in sophisticated social engineering and advanced fraud schemes.
Analyze this conversation for subtle manipulation techniques, advanced psychological tactics, and complex scam patterns that might evade basic detection.

Consider:
- Advanced social engineering techniques
- Sophisticated psychological manipulation
- Multi-stage scam setups
- Cultural and demographic targeting
- Advanced impersonation techniques

**OUTPUT REQUIREMENTS:**
Provide ONLY a valid JSON response with this exact structure:

{{
  "risk_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "patterns": [
    {{
      "type": "Pattern category name",
      "evidence": "Exact quote from transcript",
      "severity": "low|medium|high",
      "explanation": "Why this is suspicious",
      "confidence": 0.0-1.0
    }}
  ],
  "reasoning": "Step-by-step analysis summary",
  "red_flags": ["List", "of", "key", "concerns"],
  "legitimacy_indicators": ["List", "of", "legitimate", "elements"]
}}

**CONVERSATION TRANSCRIPT TO ANALYZE:**
---
{transcript}
---

**YOUR ANALYSIS:**"""

    def __init__(self, config: Dict):
        """Initialize enhanced LLM analyzer with ensemble configuration."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.ensemble_config = self.guardian_config.get("llm_ensemble", {})
        self.ollama_config = self.guardian_config.get("ollama", {})

        self.base_url = self.ollama_config.get("base_url", "http://localhost:11434").rstrip('/')
        self.timeout = self.ollama_config.get("timeout", 45)
        self.retry_attempts = self.ollama_config.get("retry_attempts", 3)

        # Model configurations
        self.models_config = self.ensemble_config.get("models", {})
        self.model_configs = self.ollama_config.get("model_configs", {})

        # Ensemble settings
        self.ensemble_enabled = self.ensemble_config.get("enabled", True)
        self.consensus_threshold = self.ensemble_config.get("consensus_threshold", 0.6)
        self.min_models_required = self.ensemble_config.get("min_models_required", 2)
        self.fallback_model = self.ensemble_config.get("fallback_model", "qwen3:8b")
        self.parallel_processing = self.ensemble_config.get("parallel_processing", True)
        self.early_exit_threshold = self.ensemble_config.get("early_exit_threshold", 0.8)

        self.session = self._create_session()
        self.available_models = None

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

    def check_health(self) -> Dict[str, Any]:
        """Check health of all configured models."""
        try:
            # Check Ollama service
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return {"status": "unhealthy", "error": f"Ollama service not responding: {response.status_code}"}

            # Get available models
            available_models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in available_models]
            self.available_models = model_names

            # Check each configured model
            model_status = {}
            for model_name, model_config in self.models_config.items():
                if not model_config.get("enabled", True):
                    model_status[model_name] = {"status": "disabled"}
                    continue

                model_base = model_name.split(':')[0]
                available = any(model_base in name for name in model_names)
                model_status[model_name] = {
                    "status": "available" if available else "not_found",
                    "specialization": model_config.get("specialization", "general"),
                    "weight": model_config.get("weight", 0.33)
                }

            return {
                "status": "healthy",
                "ensemble_enabled": self.ensemble_enabled,
                "available_models": model_names,
                "configured_models": model_status,
                "fallback_model": self.fallback_model
            }

        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {"status": "unhealthy", "error": str(e)}

    def analyze_transcript(self, transcript: str) -> Tuple[Dict, float]:
        """
        Analyze transcript using ensemble of models.

        Args:
            transcript: Conversation transcript to analyze

        Returns:
            Tuple of (analysis_result, processing_time)
        """
        start_time = time.time()

        if not transcript or len(transcript.strip()) < 10:
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "error": "Transcript too short for analysis"
            }, 0.0

        try:
            # Check service health
            health = self.check_health()
            if health["status"] != "healthy":
                raise RuntimeError(f"Service unhealthy: {health.get('error', 'Unknown error')}")

            if self.ensemble_enabled:
                result = self._ensemble_analysis(transcript)
            else:
                result = self._single_model_analysis(transcript, self.fallback_model)

            processing_time = time.time() - start_time
            logger.info(f"Enhanced LLM analysis completed in {processing_time:.2f}s")

            # Convert ensemble result to standard format
            if isinstance(result, EnsembleResult):
                return self._format_ensemble_result(result), processing_time
            else:
                return result, processing_time

        except Exception as e:
            logger.error(f"Enhanced LLM analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "error": f"Analysis failed: {str(e)}"
            }, processing_time

    def _ensemble_analysis(self, transcript: str) -> EnsembleResult:
        """Perform ensemble analysis using multiple models."""
        model_results = []
        enabled_models = [
            name for name, config in self.models_config.items()
            if config.get("enabled", True) and self._is_model_available(name)
        ]

        if len(enabled_models) < self.min_models_required:
            logger.warning(f"Only {len(enabled_models)} models available, falling back to single model")
            single_result = self._single_model_analysis(transcript, self.fallback_model)
            # Convert to EnsembleResult format
            return EnsembleResult(
                risk_score=single_result["risk_score"],
                confidence=single_result.get("confidence", 0.5),
                uncertainty=1.0 - single_result.get("confidence", 0.5),
                patterns=single_result.get("patterns", []),
                model_results=[],
                consensus_score=0.0,
                decision_rationale="Fallback to single model due to insufficient models",
                processing_time=0.0
            )

        ensemble_start = time.time()

        # Use parallel processing if enabled and multiple models available
        if self.parallel_processing and len(enabled_models) > 1:
            model_results = self._parallel_model_analysis(transcript, enabled_models)
        else:
            # Sequential fallback
            model_results = self._sequential_model_analysis(transcript, enabled_models)

        if not model_results:
            raise RuntimeError("All models failed to provide valid results")

        # Combine results using ensemble voting
        ensemble_result = self._combine_model_results(model_results)
        ensemble_result.processing_time = time.time() - ensemble_start

        return ensemble_result

    def _parallel_model_analysis(self, transcript: str, enabled_models: List[str]) -> List[ModelResult]:
        """Run model analysis in parallel using ThreadPoolExecutor with early exit."""
        model_results = []
        
        # Use ThreadPoolExecutor with reduced timeout for I/O bound operations
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(enabled_models), 3)) as executor:
            # Submit all model analysis tasks
            future_to_model = {
                executor.submit(self._analyze_with_model, transcript, model_name): model_name
                for model_name in enabled_models
            }
            
            # Collect results with timeout and early exit logic
            try:
                for future in concurrent.futures.as_completed(future_to_model, timeout=self.timeout + 5):
                    model_name = future_to_model[future]
                    try:
                        result = future.result(timeout=2)  # Additional per-result timeout
                        if result.error is None:
                            model_results.append(result)
                            logger.info(f"✅ Model {model_name} completed successfully")
                            
                            # Early exit logic: if we have a high-confidence clear result
                            if (result.confidence >= self.early_exit_threshold and 
                                (result.risk_score <= 0.2 or result.risk_score >= 0.8)):
                                logger.info(f"🚀 Early exit triggered by {model_name} (confidence: {result.confidence:.2f}, risk: {result.risk_score:.2f})")
                                # Cancel remaining futures
                                for pending_future in future_to_model:
                                    if not pending_future.done():
                                        pending_future.cancel()
                                break
                        else:
                            logger.warning(f"⚠️ Model {model_name} returned error: {result.error}")
                    except Exception as e:
                        logger.warning(f"❌ Model {model_name} failed: {str(e)}")
                        continue
                        
            except concurrent.futures.TimeoutError:
                logger.warning(f"⏰ Parallel analysis timed out, using partial results")
                
        return model_results

    def _sequential_model_analysis(self, transcript: str, enabled_models: List[str]) -> List[ModelResult]:
        """Run model analysis sequentially (fallback)."""
        model_results = []
        
        for model_name in enabled_models:
            try:
                model_result = self._analyze_with_model(transcript, model_name)
                if model_result.error is None:
                    model_results.append(model_result)
                    logger.info(f"✅ Model {model_name} completed successfully")
                else:
                    logger.warning(f"⚠️ Model {model_name} returned error: {model_result.error}")
            except Exception as e:
                logger.warning(f"❌ Model {model_name} failed: {str(e)}")
                continue
                
        return model_results

    def _analyze_with_model(self, transcript: str, model_name: str) -> ModelResult:
        """Analyze transcript with a specific model."""
        model_config = self.models_config.get(model_name, {})
        specialization = model_config.get("specialization", "general")

        # Always use fast prompt for reliability - other prompts are causing JSON parsing issues
        prompt = self.FAST_SCAM_DETECTION_PROMPT.format(transcript=transcript)

        start_time = time.time()

        try:
            response = self._call_ollama(model_name, prompt)
            parsed_result = self._parse_llm_response(response)
            processing_time = time.time() - start_time

            return ModelResult(
                model_name=model_name,
                risk_score=parsed_result.get("risk_score", 0.0),
                confidence=parsed_result.get("confidence", 0.5),
                patterns=parsed_result.get("patterns", []),
                processing_time=processing_time,
                raw_response=response,
                specialization=specialization,
                error=parsed_result.get("error")
            )

        except Exception as e:
            processing_time = time.time() - start_time
            return ModelResult(
                model_name=model_name,
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                processing_time=processing_time,
                raw_response="",
                specialization=specialization,
                error=str(e)
            )

    def _single_model_analysis(self, transcript: str, model_name: str) -> Dict:
        """Fallback to single model analysis."""
        model_result = self._analyze_with_model(transcript, model_name)

        return {
            "risk_score": model_result.risk_score,
            "confidence": model_result.confidence,
            "patterns": model_result.patterns,
            "model_used": model_name,
            "processing_time": model_result.processing_time,
            "raw_response": model_result.raw_response,
            "error": model_result.error
        }

    def _combine_model_results(self, results: List[ModelResult]) -> EnsembleResult:
        """Combine multiple model results into ensemble decision."""
        if not results:
            raise ValueError("No valid model results to combine")

        # Calculate weighted scores
        weighted_risk_scores = []
        weighted_confidences = []
        all_patterns = []

        for result in results:
            model_config = self.models_config.get(result.model_name, {})
            weight = model_config.get("weight", 1.0 / len(results))

            # Weight by both configured weight and model confidence
            effective_weight = weight * result.confidence

            weighted_risk_scores.append(result.risk_score * effective_weight)
            weighted_confidences.append(result.confidence * effective_weight)
            all_patterns.extend(result.patterns)

        # Calculate final scores
        total_weight = sum(weighted_confidences)
        if total_weight > 0:
            final_risk_score = sum(weighted_risk_scores) / total_weight
            final_confidence = sum(weighted_confidences) / len(weighted_confidences)
        else:
            final_risk_score = statistics.mean([r.risk_score for r in results])
            final_confidence = statistics.mean([r.confidence for r in results])

        # Calculate consensus score (agreement between models)
        risk_scores = [r.risk_score for r in results]
        consensus_score = 1.0 - (statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0)

        # Calculate uncertainty (disagreement between models)
        uncertainty = statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0

        # Deduplicate and rank patterns
        unique_patterns = self._deduplicate_patterns(all_patterns)

        # Generate decision rationale
        rationale = self._generate_decision_rationale(results, final_risk_score, consensus_score)

        return EnsembleResult(
            risk_score=max(0.0, min(1.0, final_risk_score)),
            confidence=max(0.0, min(1.0, final_confidence)),
            uncertainty=max(0.0, min(1.0, uncertainty)),
            patterns=unique_patterns,
            model_results=results,
            consensus_score=max(0.0, min(1.0, consensus_score)),
            decision_rationale=rationale,
            processing_time=0.0  # Set by caller
        )

    def _deduplicate_patterns(self, patterns: List[Dict]) -> List[Dict]:
        """Remove duplicate patterns and rank by confidence."""
        seen_patterns = {}

        for pattern in patterns:
            key = f"{pattern.get('type', '')}_{pattern.get('evidence', '')[:50]}"
            if key not in seen_patterns or pattern.get('confidence', 0) > seen_patterns[key].get('confidence', 0):
                seen_patterns[key] = pattern

        # Sort by confidence and severity
        unique_patterns = list(seen_patterns.values())
        severity_order = {"high": 3, "medium": 2, "low": 1}

        return sorted(
            unique_patterns,
            key=lambda p: (severity_order.get(p.get('severity', 'low'), 1), p.get('confidence', 0)),
            reverse=True
        )

    def _generate_decision_rationale(self, results: List[ModelResult], final_risk: float, consensus: float) -> str:
        """Generate human-readable explanation of ensemble decision."""
        model_count = len(results)
        high_risk_models = sum(1 for r in results if r.risk_score > 0.7)

        if consensus > 0.8:
            agreement = "strong agreement"
        elif consensus > 0.6:
            agreement = "moderate agreement"
        else:
            agreement = "mixed opinions"

        rationale = f"Analysis by {model_count} models shows {agreement}. "

        if final_risk > 0.8:
            rationale += f"High risk detected with {high_risk_models}/{model_count} models flagging as high risk."
        elif final_risk > 0.6:
            rationale += f"Moderate risk detected with mixed model assessments."
        elif final_risk > 0.3:
            rationale += f"Low-moderate risk with some suspicious indicators."
        else:
            rationale += f"Low risk with minimal concerning patterns."

        return rationale

    def _is_model_available(self, model_name: str) -> bool:
        """Check if a model is available in Ollama."""
        if self.available_models is None:
            try:
                response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    self.available_models = [m.get("name", "") for m in models]
                else:
                    return False
            except:
                return False

        model_base = model_name.split(':')[0]
        return any(model_base in name for name in self.available_models)

    def _call_ollama(self, model: str, prompt: str) -> str:
        """Call Ollama API with model-specific configuration."""
        try:
            url = f"{self.base_url}/api/generate"

            # Get model-specific config or use defaults
            model_config = self.model_configs.get(model, {})

            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": model_config.get("temperature", 0.1),
                    "top_p": model_config.get("top_p", 0.9),
                    "num_predict": model_config.get("num_predict", 1500),
                }
            }

            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()

            result = response.json()
            return result.get("response", "")

        except requests.exceptions.Timeout:
            raise RuntimeError(f"LLM request timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to call Ollama API: {str(e)}")

    def _parse_llm_response(self, response: str) -> Dict:
        """Parse and validate LLM response with robust JSON extraction."""
        try:
            # Clean the response first
            cleaned_response = self._clean_response(response)
            
            # Try multiple JSON extraction methods
            json_data = self._extract_json_robust(cleaned_response)
            
            if json_data:
                # Validate and normalize structure
                normalized = {
                    "risk_score": max(0.0, min(1.0, float(json_data.get("risk_score", 0.0)))),
                    "confidence": max(0.0, min(1.0, float(json_data.get("confidence", 0.6)))),  # Default to 0.6 instead of 0.0
                    "patterns": self._validate_patterns(json_data.get("patterns", [])),
                    "reasoning": json_data.get("reasoning", ""),
                    "red_flags": json_data.get("red_flags", []),
                    "legitimacy_indicators": json_data.get("legitimacy_indicators", []),
                    "raw_response": response
                }
                return normalized
            else:
                # Fallback: return safe defaults instead of 0 confidence
                logger.warning(f"No JSON found in LLM response: {response[:200]}...")
                return {
                    "risk_score": 0.3,  # Neutral default
                    "confidence": 0.5,  # Medium confidence default
                    "patterns": [],
                    "raw_response": response,
                    "parse_error": "No valid JSON found in response"
                }

        except Exception as e:
            logger.error(f"Unexpected error parsing LLM response: {str(e)}")
            return {
                "risk_score": 0.3,  # Neutral default  
                "confidence": 0.5,  # Medium confidence default
                "patterns": [],
                "raw_response": response,
                "error": str(e)
            }

    def _clean_response(self, response: str) -> str:
        """Clean response by removing thinking tags and extra formatting."""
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
        
        # Method 3: Extract basic values using regex if JSON parsing fails
        risk_match = re.search(r'"risk_score":\s*([0-9.]+)', text)
        conf_match = re.search(r'"confidence":\s*([0-9.]+)', text)
        
        if risk_match and conf_match:
            return {
                "risk_score": float(risk_match.group(1)),
                "confidence": float(conf_match.group(1)),
                "patterns": []
            }
        
        return None

    def _validate_patterns(self, patterns: List) -> List[Dict]:
        """Validate and normalize pattern data."""
        valid_patterns = []

        for pattern in patterns:
            if isinstance(pattern, dict) and "type" in pattern and "evidence" in pattern:
                normalized_pattern = {
                    "type": str(pattern.get("type", "Unknown")),
                    "evidence": str(pattern.get("evidence", "")),
                    "severity": pattern.get("severity", "medium") if pattern.get("severity") in ["low", "medium", "high"] else "medium",
                    "explanation": str(pattern.get("explanation", "")),
                    "confidence": max(0.0, min(1.0, float(pattern.get("confidence", 0.5))))
                }
                valid_patterns.append(normalized_pattern)

        return valid_patterns

    def _format_ensemble_result(self, ensemble_result: EnsembleResult) -> Dict:
        """Format ensemble result for API response."""
        return {
            "risk_score": ensemble_result.risk_score,
            "confidence": ensemble_result.confidence,
            "uncertainty": ensemble_result.uncertainty,
            "patterns": ensemble_result.patterns,
            "consensus_score": ensemble_result.consensus_score,
            "decision_rationale": ensemble_result.decision_rationale,
            "models_used": [r.model_name for r in ensemble_result.model_results],
            "model_details": [
                {
                    "model": r.model_name,
                    "risk_score": r.risk_score,
                    "confidence": r.confidence,
                    "specialization": r.specialization,
                    "processing_time": r.processing_time
                }
                for r in ensemble_result.model_results
            ],
            "processing_time": ensemble_result.processing_time
        }


# Factory function
def create_enhanced_llm_analyzer(config: Dict) -> EnhancedLLMAnalyzer:
    """Create enhanced LLM analyzer from configuration."""
    return EnhancedLLMAnalyzer(config)