"""
Enhanced LLM Analyzer with Gemini Integration for QuantumBaes.
Supports mixed local/cloud model ensemble with intelligent fallback strategies.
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

from .gemini_adapter import create_gemini_adapter, GeminiAPIAdapter

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Model type enumeration."""
    OLLAMA = "ollama"
    GEMINI = "gemini"


class ModelSpecialization(Enum):
    REASONING = "reasoning"
    GENERAL = "general"
    COMPLEX = "complex"


@dataclass
class ModelResult:
    """Result from a single model analysis."""
    model_name: str
    model_type: ModelType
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


class EnhancedLLMAnalyzerWithGemini:
    """
    Multi-model ensemble analyzer supporting both Ollama and Gemini models.
    Features intelligent fallback strategies and performance optimization.
    """

    # Enhanced prompt optimized for Gemini 2.5 Flash structured output
    STRUCTURED_SCAM_DETECTION_PROMPT = """You are an expert AI security analyst specializing in fraud detection and social engineering analysis. 

Analyze the following conversation transcript for scam patterns and provide a comprehensive assessment.

Your analysis should identify:
- Urgency and pressure tactics
- Suspicious financial requests  
- Authority impersonation attempts
- Technical manipulation schemes
- Information harvesting attempts
- Threats and intimidation
- Too-good-to-be-true offers
- Isolation and secrecy instructions

Provide your assessment with:
- Overall risk score (0.0 = no risk, 1.0 = definite scam)
- Confidence in your analysis (0.0 = low confidence, 1.0 = high confidence)
- Specific patterns detected with evidence and explanations
- Step-by-step reasoning for your conclusion
- Key red flags and any legitimacy indicators

**CONVERSATION TRANSCRIPT:**
{transcript}

**YOUR ANALYSIS:**"""

    # Fallback prompt for non-structured output (local models)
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

    FAST_SCAM_DETECTION_PROMPT = """Analyze this conversation for scam patterns. Respond with ONLY valid JSON:

{{
  "risk_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "patterns": [
    {{
      "type": "Pattern name",
      "evidence": "Quote from transcript",
      "severity": "low|medium|high",
      "explanation": "Why suspicious",
      "confidence": 0.0-1.0
    }}
  ],
  "reasoning": "Analysis summary",
  "red_flags": ["Key concerns"],
  "legitimacy_indicators": ["Legitimate elements"]
}}

Transcript: {transcript}"""

    def __init__(self, config: Dict):
        """Initialize enhanced LLM analyzer with Gemini integration."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.ensemble_config = self.guardian_config.get("llm_ensemble", {})
        self.ollama_config = self.guardian_config.get("ollama", {})
        self.gemini_config = self.guardian_config.get("gemini", {})

        # Initialize Ollama configuration
        self.base_url = self.ollama_config.get("base_url", "http://localhost:11434").rstrip('/')
        self.timeout = self.ollama_config.get("timeout", 45)
        self.retry_attempts = self.ollama_config.get("retry_attempts", 3)

        # Model configurations
        self.models_config = self.ensemble_config.get("models", {})
        self.model_configs = self.ollama_config.get("model_configs", {})
        self.gemini_model_configs = self.gemini_config.get("model_configs", {})

        # Ensemble settings
        self.ensemble_enabled = self.ensemble_config.get("enabled", True)
        self.consensus_threshold = self.ensemble_config.get("ensemble_settings", {}).get("consensus_threshold", 0.6)
        self.min_models_required = self.ensemble_config.get("ensemble_settings", {}).get("min_models_required", 2)
        self.parallel_processing = self.ensemble_config.get("ensemble_settings", {}).get("parallel_processing", True)
        self.early_exit_threshold = self.ensemble_config.get("ensemble_settings", {}).get("early_exit_threshold", 0.8)
        
        # Fallback strategy
        self.fallback_strategy = self.ensemble_config.get("fallback_strategy", {})
        self.primary_fallback = self.fallback_strategy.get("primary_fallback", "gemma3:4b-it-qat")
        self.cloud_fallback = self.fallback_strategy.get("cloud_fallback", "gemini-1.5-flash")
        self.enable_cloud_fallback = self.fallback_strategy.get("enable_cloud_fallback", True)

        # Performance settings
        self.max_parallel_cloud_requests = self.ensemble_config.get("ensemble_settings", {}).get("max_parallel_cloud_requests", 1)
        self.local_model_timeout = self.ensemble_config.get("ensemble_settings", {}).get("local_model_timeout", 20)
        self.cloud_model_timeout = self.ensemble_config.get("ensemble_settings", {}).get("cloud_model_timeout", 30)

        # Initialize sessions and adapters
        self.ollama_session = self._create_ollama_session()
        self.gemini_adapter = create_gemini_adapter(config)
        self.available_models = None

    def _create_ollama_session(self) -> requests.Session:
        """Create HTTP session for Ollama with retry logic."""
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
        """Check health of all configured models (Ollama + Gemini)."""
        health_status = {
            "status": "healthy",
            "ollama": {"status": "unknown", "models": []},
            "gemini": {"status": "unknown", "models": []}
        }

        # Check Ollama health
        try:
            response = self.ollama_session.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models_data = response.json()
                available_models = [model["name"] for model in models_data.get("models", [])]
                health_status["ollama"] = {"status": "healthy", "models": available_models}
                self.available_models = available_models
            else:
                health_status["ollama"] = {"status": "unhealthy", "error": f"HTTP {response.status_code}"}
        except Exception as e:
            health_status["ollama"] = {"status": "unhealthy", "error": str(e)}

        # Check Gemini health
        if self.gemini_adapter:
            gemini_health = self.gemini_adapter.check_health()
            health_status["gemini"] = gemini_health
        else:
            health_status["gemini"] = {"status": "disabled", "reason": "No API key configured"}

        # Overall status
        if (health_status["ollama"]["status"] != "healthy" and 
            health_status["gemini"]["status"] != "healthy"):
            health_status["status"] = "unhealthy"

        return health_status

    def analyze_transcript(self, transcript: str) -> Tuple[Dict, float]:
        """
        Analyze transcript using mixed Ollama/Gemini ensemble.
        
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
                # Try fallback strategies
                result = self._fallback_analysis(transcript)
                if result:
                    processing_time = time.time() - start_time
                    return result, processing_time
                else:
                    raise RuntimeError("All models unavailable")

            if self.ensemble_enabled:
                result = self._ensemble_analysis(transcript)
            else:
                result = self._single_model_analysis(transcript, self.primary_fallback)

            processing_time = time.time() - start_time
            logger.info(f"Enhanced LLM analysis with Gemini completed in {processing_time:.2f}s")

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
        """Perform ensemble analysis using both Ollama and Gemini models."""
        # Get enabled models with priority sorting
        enabled_models = self._get_enabled_models_by_priority()
        
        if len(enabled_models) < self.min_models_required:
            logger.warning(f"Only {len(enabled_models)} models available, attempting fallback")
            return self._smart_fallback_analysis(transcript, enabled_models)

        ensemble_start = time.time()

        # Separate local and cloud models for optimized processing
        local_models = [m for m, config in enabled_models if config["type"] == "ollama"]
        cloud_models = [m for m, config in enabled_models if config["type"] == "gemini"]

        model_results = []

        # Process local models in parallel (fast)
        if local_models and self.parallel_processing:
            local_results = self._parallel_model_analysis(transcript, local_models, is_local=True)
            model_results.extend(local_results)

        # Check for early exit after local models
        if self._should_early_exit(model_results):
            logger.info("Early exit after local models due to high confidence")
        else:
            # Process cloud models (limited concurrency)
            if cloud_models and self.enable_cloud_fallback:
                cloud_results = self._parallel_model_analysis(
                    transcript, cloud_models, is_local=False,
                    max_workers=self.max_parallel_cloud_requests
                )
                model_results.extend(cloud_results)

        if not model_results:
            raise RuntimeError("All models failed to provide valid results")

        # Combine results using ensemble voting
        ensemble_result = self._combine_model_results(model_results)
        ensemble_result.processing_time = time.time() - ensemble_start

        return ensemble_result

    def _get_enabled_models_by_priority(self) -> List[Tuple[str, Dict]]:
        """Get enabled models sorted by priority (local first, then cloud)."""
        enabled_models = []
        
        for model_name, model_config in self.models_config.items():
            if not model_config.get("enabled", True):
                continue
                
            # Check availability based on model type
            if model_config.get("type") == "ollama":
                if self._is_ollama_model_available(model_name):
                    enabled_models.append((model_name, model_config))
            elif model_config.get("type") == "gemini":
                if self.gemini_adapter:
                    enabled_models.append((model_name, model_config))

        # Sort by priority (lower number = higher priority)
        enabled_models.sort(key=lambda x: x[1].get("priority", 999))
        return enabled_models

    def _parallel_model_analysis(self, transcript: str, models: List[str], 
                                is_local: bool = True, max_workers: int = None) -> List[ModelResult]:
        """Run model analysis in parallel with appropriate concurrency limits."""
        if max_workers is None:
            max_workers = min(len(models), 3) if is_local else 1
        
        timeout = self.local_model_timeout if is_local else self.cloud_model_timeout
        model_results = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_model = {
                executor.submit(self._analyze_with_model, transcript, model_name): model_name
                for model_name in models
            }

            try:
                for future in concurrent.futures.as_completed(future_to_model, timeout=timeout + 10):
                    model_name = future_to_model[future]
                    try:
                        result = future.result(timeout=5)
                        if result.error is None:
                            model_results.append(result)
                            logger.info(f"✅ Model {model_name} completed successfully")
                        else:
                            logger.warning(f"⚠️ Model {model_name} returned error: {result.error}")
                    except Exception as e:
                        logger.warning(f"❌ Model {model_name} failed: {str(e)}")
                        continue

            except concurrent.futures.TimeoutError:
                logger.warning(f"Some {'local' if is_local else 'cloud'} models timed out")

        return model_results

    def _analyze_with_model(self, transcript: str, model_name: str) -> ModelResult:
        """Analyze transcript with a specific model (Ollama or Gemini)."""
        model_config = self.models_config.get(model_name, {})
        model_type = ModelType(model_config.get("type", "ollama"))
        specialization = model_config.get("specialization", "general")

        # Choose prompt based on model type and structured output capability
        if model_type == ModelType.GEMINI and model_config.get("structured_output", False):
            prompt = self.STRUCTURED_SCAM_DETECTION_PROMPT.format(transcript=transcript)
        else:
            prompt = self.FAST_SCAM_DETECTION_PROMPT.format(transcript=transcript)
        
        start_time = time.time()

        try:
            if model_type == ModelType.OLLAMA:
                response = self._call_ollama(model_name, prompt)
                # Parse JSON response for local models
                parsed_result = self._parse_llm_response(response)
            elif model_type == ModelType.GEMINI:
                response = self._call_gemini(model_name, prompt, model_config)
                # Handle structured output for Gemini
                if model_config.get("structured_output", False):
                    parsed_result = self._parse_structured_response(response)
                else:
                    parsed_result = self._parse_llm_response(response)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            processing_time = time.time() - start_time

            return ModelResult(
                model_name=model_name,
                model_type=model_type,
                risk_score=parsed_result.get("risk_score", 0.0),
                confidence=parsed_result.get("confidence", 0.5),
                patterns=parsed_result.get("patterns", []),
                processing_time=processing_time,
                raw_response=response,
                specialization=specialization
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Model {model_name} ({model_type.value}) analysis failed: {str(e)}")
            return ModelResult(
                model_name=model_name,
                model_type=model_type,
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                processing_time=processing_time,
                raw_response="",
                specialization=specialization,
                error=str(e)
            )

    def _call_ollama(self, model: str, prompt: str) -> str:
        """Call Ollama API."""
        url = f"{self.base_url}/api/generate"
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

        response = self.ollama_session.post(url, json=payload, timeout=self.local_model_timeout)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")

    def _call_gemini(self, model: str, prompt: str, model_config: Dict) -> str:
        """Call Gemini API via adapter."""
        if not self.gemini_adapter:
            raise RuntimeError("Gemini adapter not available")
        
        # Get model-specific config for Gemini
        gemini_config = self.gemini_model_configs.get(model, {})
        return self.gemini_adapter.generate_content(
            model=model_config.get("model_name", model),
            prompt=prompt,
            model_config=gemini_config
        )

    def _is_ollama_model_available(self, model_name: str) -> bool:
        """Check if Ollama model is available."""
        if self.available_models is None:
            try:
                response = self.ollama_session.get(f"{self.base_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    models_data = response.json()
                    self.available_models = [model["name"] for model in models_data.get("models", [])]
                else:
                    return False
            except:
                return False

        return any(model_name in name for name in self.available_models)

    def _should_early_exit(self, model_results: List[ModelResult]) -> bool:
        """Check if we should exit early based on local model consensus."""
        if len(model_results) < 2:
            return False
        
        # Check confidence and consensus
        confidences = [r.confidence for r in model_results if r.error is None]
        risk_scores = [r.risk_score for r in model_results if r.error is None]
        
        if not confidences or not risk_scores:
            return False
        
        avg_confidence = statistics.mean(confidences)
        consensus = 1.0 - (statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0)
        
        return avg_confidence >= self.early_exit_threshold and consensus >= 0.7

    def _smart_fallback_analysis(self, transcript: str, available_models: List[Tuple[str, Dict]]) -> EnsembleResult:
        """Smart fallback when insufficient models are available."""
        if not available_models:
            # Ultimate fallback to cloud if available
            if self.gemini_adapter and self.enable_cloud_fallback:
                result = self._single_model_analysis(transcript, self.cloud_fallback)
                return self._convert_to_ensemble_result(result, "Cloud fallback")
            else:
                raise RuntimeError("No models available for analysis")
        
        # Use available models
        model_names = [name for name, _ in available_models]
        if len(model_names) == 1:
            result = self._single_model_analysis(transcript, model_names[0])
            return self._convert_to_ensemble_result(result, "Single model fallback")
        else:
            # Run limited ensemble
            model_results = []
            for model_name in model_names[:2]:  # Limit to first 2 models
                result = self._analyze_with_model(transcript, model_name)
                if result.error is None:
                    model_results.append(result)
            
            if model_results:
                return self._combine_model_results(model_results)
            else:
                raise RuntimeError("All fallback models failed")

    def _fallback_analysis(self, transcript: str) -> Optional[Dict]:
        """Try fallback analysis when main system is unhealthy."""
        # Try primary local fallback first
        try:
            if self._is_ollama_model_available(self.primary_fallback):
                return self._single_model_analysis(transcript, self.primary_fallback)
        except Exception as e:
            logger.warning(f"Primary fallback {self.primary_fallback} failed: {e}")

        # Try cloud fallback if enabled
        if self.gemini_adapter and self.enable_cloud_fallback:
            try:
                return self._single_model_analysis(transcript, self.cloud_fallback)
            except Exception as e:
                logger.warning(f"Cloud fallback {self.cloud_fallback} failed: {e}")

        return None

    def _single_model_analysis(self, transcript: str, model_name: str) -> Dict:
        """Fallback to single model analysis."""
        model_result = self._analyze_with_model(transcript, model_name)

        return {
            "risk_score": model_result.risk_score,
            "confidence": model_result.confidence,
            "patterns": model_result.patterns,
            "model_used": model_name,
            "model_type": model_result.model_type.value,
            "processing_time": model_result.processing_time,
            "raw_response": model_result.raw_response,
            "error": model_result.error
        }

    def _convert_to_ensemble_result(self, single_result: Dict, rationale: str) -> EnsembleResult:
        """Convert single model result to ensemble format."""
        return EnsembleResult(
            risk_score=single_result["risk_score"],
            confidence=single_result.get("confidence", 0.5),
            uncertainty=1.0 - single_result.get("confidence", 0.5),
            patterns=single_result.get("patterns", []),
            model_results=[],
            consensus_score=1.0,  # Perfect consensus for single model
            decision_rationale=rationale,
            processing_time=single_result.get("processing_time", 0.0)
        )

    # Reuse existing methods from original enhanced analyzer
    def _combine_model_results(self, results: List[ModelResult]) -> EnsembleResult:
        """Combine multiple model results into ensemble decision."""
        if not results:
            raise ValueError("No valid model results to combine")

        # Calculate weighted scores with model type consideration
        weighted_risk_scores = []
        weighted_confidences = []
        all_patterns = []

        for result in results:
            model_config = self.models_config.get(result.model_name, {})
            base_weight = model_config.get("weight", 1.0 / len(results))
            
            # Boost weight for cloud models slightly due to higher quality
            type_multiplier = 1.1 if result.model_type == ModelType.GEMINI else 1.0
            effective_weight = base_weight * result.confidence * type_multiplier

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

        # Calculate consensus score
        risk_scores = [r.risk_score for r in results]
        consensus_score = 1.0 - (statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0)
        uncertainty = statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0

        # Deduplicate patterns
        unique_patterns = self._deduplicate_patterns(all_patterns)

        # Generate decision rationale
        rationale = self._generate_decision_rationale_with_types(results, final_risk_score, consensus_score)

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

    def _generate_decision_rationale_with_types(self, results: List[ModelResult], 
                                              final_risk: float, consensus: float) -> str:
        """Generate rationale including model type information."""
        model_count = len(results)
        local_models = sum(1 for r in results if r.model_type == ModelType.OLLAMA)
        cloud_models = sum(1 for r in results if r.model_type == ModelType.GEMINI)
        high_risk_models = sum(1 for r in results if r.risk_score > 0.7)

        if consensus > 0.8:
            agreement = "strong agreement"
        elif consensus > 0.6:
            agreement = "moderate agreement"
        else:
            agreement = "mixed opinions"

        rationale = f"Analysis by {model_count} models ({local_models} local, {cloud_models} cloud) shows {agreement}. "
        
        if high_risk_models > len(results) // 2:
            rationale += f"Majority ({high_risk_models}/{model_count}) indicate high risk. "
        elif final_risk > 0.7:
            rationale += "Weighted analysis indicates high risk. "
        elif final_risk > 0.4:
            rationale += "Moderate risk detected. "
        else:
            rationale += "Low risk indicated. "

        if consensus < 0.5:
            rationale += "Note: Low consensus suggests complex case requiring human review."

        return rationale

    # Reuse utility methods from original analyzer
    def _deduplicate_patterns(self, patterns: List[Dict]) -> List[Dict]:
        """Remove duplicate patterns and rank by confidence."""
        seen_patterns = {}

        for pattern in patterns:
            key = f"{pattern.get('type', '')}_{pattern.get('evidence', '')[:50]}"
            if key not in seen_patterns or pattern.get('confidence', 0) > seen_patterns[key].get('confidence', 0):
                seen_patterns[key] = pattern

        unique_patterns = list(seen_patterns.values())
        severity_order = {"high": 3, "medium": 2, "low": 1}

        return sorted(
            unique_patterns,
            key=lambda p: (severity_order.get(p.get('severity', 'low'), 1), p.get('confidence', 0)),
            reverse=True
        )

    def _parse_llm_response(self, response: str) -> Dict:
        """Parse and validate LLM response with robust JSON extraction."""
        try:
            cleaned_response = self._clean_response(response)
            json_data = self._extract_json_robust(cleaned_response)
            
            if json_data:
                normalized = {
                    "risk_score": max(0.0, min(1.0, float(json_data.get("risk_score", 0.0)))),
                    "confidence": max(0.0, min(1.0, float(json_data.get("confidence", 0.6)))),
                    "patterns": self._validate_patterns(json_data.get("patterns", [])),
                    "reasoning": json_data.get("reasoning", ""),
                    "red_flags": json_data.get("red_flags", []),
                    "legitimacy_indicators": json_data.get("legitimacy_indicators", []),
                    "raw_response": response
                }
                return normalized
            else:
                raise ValueError("No valid JSON found in response")
                
        except Exception as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "reasoning": f"Parse error: {str(e)}",
                "red_flags": [],
                "legitimacy_indicators": [],
                "raw_response": response,
                "error": f"Parse error: {str(e)}"
            }

    def _clean_response(self, response: str) -> str:
        """Clean response text for better JSON extraction."""
        response = response.strip()
        response = re.sub(r'^.*?(?=\{)', '', response, flags=re.DOTALL)
        response = re.sub(r'\}.*?$', '}', response, flags=re.DOTALL)
        response = re.sub(r'```json\s*', '', response)
        response = re.sub(r'```\s*$', '', response)
        return response

    def _extract_json_robust(self, text: str) -> Optional[Dict]:
        """Robust JSON extraction with multiple fallback methods."""
        text = text.strip()
        
        # Method 1: Direct JSON parsing
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # Method 2: Find JSON object boundaries
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Method 3: Clean common formatting issues
        try:
            cleaned = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
            cleaned = re.sub(r',\s*}', '}', cleaned)
            cleaned = re.sub(r',\s*]', ']', cleaned)
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        
        return None

    def _parse_structured_response(self, response: str) -> Dict:
        """Parse structured JSON response from Gemini 2.5 Flash."""
        try:
            # Gemini 2.5 Flash with structured output returns clean JSON
            json_data = json.loads(response)
            
            # Validate and normalize the structured response
            normalized = {
                "risk_score": max(0.0, min(1.0, float(json_data.get("risk_score", 0.0)))),
                "confidence": max(0.0, min(1.0, float(json_data.get("confidence", 0.6)))),
                "patterns": self._validate_patterns(json_data.get("patterns", [])),
                "reasoning": json_data.get("reasoning", ""),
                "red_flags": json_data.get("red_flags", []),
                "legitimacy_indicators": json_data.get("legitimacy_indicators", []),
                "raw_response": response
            }
            
            logger.debug(f"Successfully parsed structured response with risk_score: {normalized['risk_score']}")
            return normalized
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse structured JSON response: {e}")
            logger.debug(f"Raw response: {response[:500]}...")
            # Fallback to robust parsing
            return self._parse_llm_response(response)
        except Exception as e:
            logger.error(f"Error processing structured response: {e}")
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "reasoning": f"Structured parsing error: {str(e)}",
                "red_flags": [],
                "legitimacy_indicators": [],
                "raw_response": response,
                "error": f"Structured parsing error: {str(e)}"
            }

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
                    "type": r.model_type.value,
                    "risk_score": r.risk_score,
                    "confidence": r.confidence,
                    "specialization": r.specialization,
                    "processing_time": r.processing_time
                }
                for r in ensemble_result.model_results
            ],
            "processing_time": ensemble_result.processing_time
        }

    def get_cost_stats(self) -> Dict[str, Any]:
        """Get cost statistics from Gemini adapter."""
        if self.gemini_adapter:
            return {
                "gemini": self.gemini_adapter.get_cost_stats(),
                "local_models": "No cost tracking for local models"
            }
        return {"gemini": "Not available", "local_models": "No cost tracking"}


# Factory function
def create_enhanced_llm_analyzer_with_gemini(config: Dict) -> EnhancedLLMAnalyzerWithGemini:
    """Create enhanced LLM analyzer with Gemini integration from configuration."""
    return EnhancedLLMAnalyzerWithGemini(config)
