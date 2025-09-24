"""
Modern Enhanced LLM Analyzer for QuantumBaes Guardian System.
Consolidates local Ollama and cloud Gemini models with structured output,
intelligent fallback strategies, and performance optimization.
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
import concurrent.futures
import threading

from .models import (
    ScamAnalysisResult, ScamPattern, PatternSeverity, PatternType,
    ModelResult, ModelType, ModelSpecialization, EnsembleAnalysisResult,
    RiskLevel
)
from .gemini_adapter import create_modern_gemini_adapter

logger = logging.getLogger(__name__)


class ModernEnhancedLLMAnalyzer:
    """
    Modern enhanced LLM analyzer with Pydantic models and structured output.
    Supports mixed local/cloud ensemble with intelligent model selection.
    """

    # Optimized prompt for structured output
    STRUCTURED_SCAM_ANALYSIS_PROMPT = """You are an expert AI security analyst specializing in fraud detection and social engineering analysis.

Analyze the following conversation transcript for scam patterns and provide a comprehensive assessment.

Focus on detecting these scam indicators:
- Urgency and pressure tactics
- Suspicious financial requests
- Authority impersonation attempts  
- Technical manipulation schemes
- Information harvesting attempts
- Threats and intimidation
- Too-good-to-be-true offers
- Isolation and secrecy instructions

Provide a risk score from 0.0 (no risk) to 1.0 (definite scam) and your confidence level.

**CONVERSATION TRANSCRIPT:**
{transcript}

**PROVIDE YOUR ANALYSIS:**"""

    # Fallback prompt for non-structured output (Ollama models)
    OLLAMA_JSON_PROMPT = """Analyze this conversation for scam patterns. Respond with ONLY valid JSON:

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
        """Initialize modern enhanced LLM analyzer."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.ensemble_config = self.guardian_config.get("llm_ensemble", {})
        self.ollama_config = self.guardian_config.get("ollama", {})
        self.gemini_config = self.guardian_config.get("gemini", {})

        # Initialize Ollama configuration
        self.ollama_base_url = self.ollama_config.get("base_url", "http://localhost:11434").rstrip('/')
        self.ollama_timeout = self.ollama_config.get("timeout", 45)
        self.ollama_retry_attempts = self.ollama_config.get("retry_attempts", 3)
        
        # Model configurations
        self.models_config = self.ensemble_config.get("models", {})
        self.ollama_model_configs = self.ollama_config.get("model_configs", {})

        # Ensemble settings
        self.ensemble_enabled = self.ensemble_config.get("enabled", True)
        self.consensus_threshold = self.ensemble_config.get("consensus_threshold", 0.6)
        self.min_models_required = self.ensemble_config.get("min_models_required", 2)
        self.parallel_processing = self.ensemble_config.get("parallel_processing", True)
        self.early_exit_threshold = self.ensemble_config.get("early_exit_threshold", 0.8)
        
        # Fallback strategy
        self.fallback_strategy = self.ensemble_config.get("fallback_strategy", {})
        self.primary_fallback = self.fallback_strategy.get("primary_fallback", "gemma3:4b-it-qat")
        self.cloud_fallback = self.fallback_strategy.get("cloud_fallback", "gemini-2.5-flash")
        self.enable_cloud_fallback = self.fallback_strategy.get("enable_cloud_fallback", True)

        # Performance settings
        self.max_parallel_cloud_requests = self.ensemble_config.get("max_parallel_cloud_requests", 1)
        self.local_model_timeout = self.ensemble_config.get("local_model_timeout", 20)
        self.cloud_model_timeout = self.ensemble_config.get("cloud_model_timeout", 30)

        # Initialize adapters
        self.ollama_session = self._create_ollama_session()
        self.gemini_adapter = create_modern_gemini_adapter(config)
        self.available_models = None

        # Health check lock
        self._health_check_lock = threading.Lock()
        self._last_health_check_time = 0
        self._health_cache_duration = 60

    def _create_ollama_session(self) -> requests.Session:
        """Create HTTP session for Ollama with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=self.ollama_retry_attempts,
            read=self.ollama_retry_attempts,
            connect=self.ollama_retry_attempts,
            backoff_factor=0.5,
            status_forcelist=(500, 502, 504)
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def check_health(self) -> Dict[str, Any]:
        """Check health of all configured models with caching."""
        with self._health_check_lock:
            current_time = time.time()
            if (current_time - self._last_health_check_time < self._health_cache_duration 
                and self.available_models is not None):
                return {"status": "healthy", "cached": True}

            health_status = {"status": "healthy", "ollama": {}, "gemini": {}}
            overall_healthy = True

            # Check Ollama health
            try:
                response = self.ollama_session.get(f"{self.ollama_base_url}/api/tags", timeout=10)
                if response.status_code == 200:
                    models_data = response.json()
                    available_models = [model["name"] for model in models_data.get("models", [])]
                    health_status["ollama"] = {"status": "healthy", "models": available_models}
                    
                    # Update available models for enabled Ollama models
                    self.available_models = {}
                    for model_name, model_config in self.models_config.items():
                        if (model_config.get("enabled", True) and 
                            model_config.get("type") == "ollama" and
                            any(model_name in available for available in available_models)):
                            self.available_models[model_name] = "ollama"
                else:
                    health_status["ollama"] = {"status": "unhealthy", "error": f"HTTP {response.status_code}"}
                    overall_healthy = False
            except Exception as e:
                health_status["ollama"] = {"status": "unhealthy", "error": str(e)}
                overall_healthy = False

            # Check Gemini health
            if self.gemini_adapter:
                gemini_health = self.gemini_adapter.check_health()
                health_status["gemini"] = gemini_health
                
                if gemini_health.get("status") == "healthy":
                    # Add enabled Gemini models
                    for model_name, model_config in self.models_config.items():
                        if (model_config.get("enabled", True) and 
                            model_config.get("type") == "gemini"):
                            self.available_models[model_name] = "gemini"
                else:
                    overall_healthy = False
            else:
                health_status["gemini"] = {"status": "disabled", "reason": "No API key configured"}

            health_status["status"] = "healthy" if overall_healthy else "unhealthy"
            self._last_health_check_time = current_time
            return health_status

    def analyze_transcript(self, transcript: str) -> Tuple[Dict, float]:
        """
        Main entry point for transcript analysis.
        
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
                logger.warning("Some services unhealthy, attempting fallback analysis")
                result = self._fallback_analysis(transcript)
                if result:
                    processing_time = time.time() - start_time
                    return result, processing_time

            # Perform analysis based on configuration
            if self.ensemble_enabled:
                result = self._ensemble_analysis(transcript)
            else:
                result = self._single_model_analysis(transcript, self.primary_fallback)

            processing_time = time.time() - start_time
            logger.info(f"Modern LLM analysis completed in {processing_time:.2f}s")

            # Format result
            if isinstance(result, EnsembleAnalysisResult):
                return self._format_ensemble_result(result), processing_time
            else:
                return result, processing_time

        except Exception as e:
            logger.error(f"Modern LLM analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "error": f"Analysis failed: {str(e)}"
            }, processing_time

    def _ensemble_analysis(self, transcript: str) -> EnsembleAnalysisResult:
        """Perform ensemble analysis using available models."""
        # Get enabled models sorted by priority
        enabled_models = self._get_enabled_models_by_priority()
        
        if len(enabled_models) < self.min_models_required:
            logger.warning(f"Only {len(enabled_models)} models available, attempting fallback")
            return self._smart_fallback_analysis(transcript, enabled_models)

        ensemble_start = time.time()
        model_results = []

        # Separate local and cloud models for optimized processing
        local_models = [(name, config) for name, config in enabled_models if config["type"] == "ollama"]
        cloud_models = [(name, config) for name, config in enabled_models if config["type"] == "gemini"]

        # Process local models first (fast)
        if local_models and self.parallel_processing:
            local_results = self._parallel_model_analysis(transcript, [name for name, _ in local_models], is_local=True)
            model_results.extend(local_results)

        # Check for early exit after local models
        if self._should_early_exit(model_results):
            logger.info("Early exit after local models due to high confidence")
        else:
            # Process cloud models (limited concurrency)
            if cloud_models and self.enable_cloud_fallback:
                cloud_results = self._parallel_model_analysis(
                    transcript, [name for name, _ in cloud_models], is_local=False,
                    max_workers=self.max_parallel_cloud_requests
                )
                model_results.extend(cloud_results)

        if not model_results:
            raise RuntimeError("All models failed to provide valid results")

        # Combine results
        ensemble_result = self._combine_model_results(model_results)
        ensemble_result.processing_time = time.time() - ensemble_start
        
        return ensemble_result

    def _get_enabled_models_by_priority(self) -> List[Tuple[str, Dict]]:
        """Get enabled models sorted by priority."""
        enabled_models = []
        
        for model_name, model_config in self.models_config.items():
            if not model_config.get("enabled", True):
                continue
                
            # Check availability
            if self.available_models and model_name in self.available_models:
                enabled_models.append((model_name, model_config))

        # Sort by priority (lower number = higher priority)
        enabled_models.sort(key=lambda x: x[1].get("priority", 999))
        return enabled_models

    def _parallel_model_analysis(self, transcript: str, models: List[str], 
                                is_local: bool = True, max_workers: int = None) -> List[ModelResult]:
        """Run model analysis in parallel."""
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
        """Analyze transcript with a specific model."""
        model_config = self.models_config.get(model_name, {})
        model_type = ModelType(model_config.get("type", "ollama"))
        specialization = ModelSpecialization(model_config.get("specialization", "general"))

        start_time = time.time()

        try:
            if model_type == ModelType.GEMINI:
                # Use structured output for Gemini
                prompt = self.STRUCTURED_SCAM_ANALYSIS_PROMPT.format(transcript=transcript)
                result = self.gemini_adapter.analyze_transcript(prompt)
                
                return ModelResult(
                    model_name=model_name,
                    model_type=model_type,
                    risk_score=result.risk_score,
                    confidence=result.confidence,
                    patterns=result.patterns,
                    processing_time=time.time() - start_time,
                    specialization=specialization
                )
                
            elif model_type == ModelType.OLLAMA:
                # Use JSON prompt for Ollama
                prompt = self.OLLAMA_JSON_PROMPT.format(transcript=transcript)
                response = self._call_ollama(model_name, prompt)
                parsed_result = self._parse_ollama_response(response)
                
                return ModelResult(
                    model_name=model_name,
                    model_type=model_type,
                    risk_score=parsed_result.get("risk_score", 0.0),
                    confidence=parsed_result.get("confidence", 0.5),
                    patterns=self._convert_patterns_to_pydantic(parsed_result.get("patterns", [])),
                    processing_time=time.time() - start_time,
                    specialization=specialization
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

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
                specialization=specialization,
                error=str(e)
            )

    def _call_ollama(self, model: str, prompt: str) -> str:
        """Call Ollama API."""
        url = f"{self.ollama_base_url}/api/generate"
        model_config = self.ollama_model_configs.get(model, {})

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

    def _parse_ollama_response(self, response: str) -> Dict:
        """Parse Ollama JSON response."""
        try:
            # Clean response and extract JSON
            cleaned_response = self._clean_response(response)
            json_data = self._extract_json_robust(cleaned_response)
            
            if json_data:
                return {
                    "risk_score": max(0.0, min(1.0, float(json_data.get("risk_score", 0.0)))),
                    "confidence": max(0.0, min(1.0, float(json_data.get("confidence", 0.6)))),
                    "patterns": json_data.get("patterns", []),
                    "reasoning": json_data.get("reasoning", ""),
                    "red_flags": json_data.get("red_flags", []),
                    "legitimacy_indicators": json_data.get("legitimacy_indicators", [])
                }
            else:
                raise ValueError("No valid JSON found in response")
                
        except Exception as e:
            logger.warning(f"Failed to parse Ollama response: {e}")
            return {
                "risk_score": 0.0,
                "confidence": 0.0,
                "patterns": [],
                "reasoning": f"Parse error: {str(e)}",
                "red_flags": [],
                "legitimacy_indicators": []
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
        """Robust JSON extraction."""
        text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # Find JSON object boundaries
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        return None

    def _convert_patterns_to_pydantic(self, patterns: List[Dict]) -> List[ScamPattern]:
        """Convert raw patterns to Pydantic models."""
        pydantic_patterns = []
        
        for pattern in patterns:
            if isinstance(pattern, dict) and "type" in pattern and "evidence" in pattern:
                try:
                    pydantic_pattern = ScamPattern(
                        type=pattern.get("type", "Other"),
                        evidence=pattern.get("evidence", ""),
                        severity=PatternSeverity(pattern.get("severity", "medium")),
                        explanation=pattern.get("explanation", ""),
                        confidence=max(0.0, min(1.0, float(pattern.get("confidence", 0.5))))
                    )
                    pydantic_patterns.append(pydantic_pattern)
                except Exception as e:
                    logger.warning(f"Failed to convert pattern to Pydantic: {e}")
                    continue
        
        return pydantic_patterns

    def _should_early_exit(self, model_results: List[ModelResult]) -> bool:
        """Check if we should exit early based on local model consensus."""
        if len(model_results) < 2:
            return False
        
        confidences = [r.confidence for r in model_results if r.error is None]
        risk_scores = [r.risk_score for r in model_results if r.error is None]
        
        if not confidences or not risk_scores:
            return False
        
        avg_confidence = statistics.mean(confidences)
        consensus = 1.0 - (statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0)
        
        return avg_confidence >= self.early_exit_threshold and consensus >= 0.7

    def _combine_model_results(self, results: List[ModelResult]) -> EnsembleAnalysisResult:
        """Combine multiple model results into ensemble decision."""
        if not results:
            raise ValueError("No valid model results to combine")

        # Calculate weighted scores
        weighted_risk_scores = []
        weighted_confidences = []
        all_patterns = []

        for result in results:
            model_config = self.models_config.get(result.model_name, {})
            base_weight = model_config.get("weight", 1.0 / len(results))
            
            # Boost weight for cloud models slightly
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

        # Calculate consensus and uncertainty
        risk_scores = [r.risk_score for r in results]
        consensus_score = 1.0 - (statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0)
        uncertainty = statistics.stdev(risk_scores) if len(risk_scores) > 1 else 0.0

        # Determine risk level
        risk_level = self._get_risk_level(final_risk_score)

        # Deduplicate patterns
        unique_patterns = self._deduplicate_patterns(all_patterns)

        # Generate consolidated lists
        red_flags = list(set([flag for result in results for flag in getattr(result, 'red_flags', [])]))
        legitimacy_indicators = list(set([ind for result in results for ind in getattr(result, 'legitimacy_indicators', [])]))

        # Generate rationale
        rationale = self._generate_decision_rationale(results, final_risk_score, consensus_score)
        reasoning = f"Ensemble analysis of {len(results)} models with {consensus_score:.2f} consensus. {rationale}"

        return EnsembleAnalysisResult(
            risk_score=max(0.0, min(1.0, final_risk_score)),
            confidence=max(0.0, min(1.0, final_confidence)),
            uncertainty=max(0.0, min(1.0, uncertainty)),
            risk_level=risk_level,
            patterns=unique_patterns,
            reasoning=reasoning,
            red_flags=red_flags,
            legitimacy_indicators=legitimacy_indicators,
            consensus_score=max(0.0, min(1.0, consensus_score)),
            decision_rationale=rationale,
            models_used=[r.model_name for r in results],
            model_details=results,
            processing_time=0.0  # Set by caller
        )

    def _get_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level from score."""
        if risk_score <= 0.2:
            return RiskLevel.VERY_LOW
        elif risk_score <= 0.4:
            return RiskLevel.LOW
        elif risk_score <= 0.6:
            return RiskLevel.MEDIUM
        elif risk_score <= 0.8:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH

    def _deduplicate_patterns(self, patterns: List[ScamPattern]) -> List[ScamPattern]:
        """Remove duplicate patterns and rank by confidence."""
        seen_patterns = {}

        for pattern in patterns:
            key = f"{pattern.type}_{pattern.evidence[:50]}"
            if key not in seen_patterns or pattern.confidence > seen_patterns[key].confidence:
                seen_patterns[key] = pattern

        unique_patterns = list(seen_patterns.values())
        severity_order = {"high": 3, "medium": 2, "low": 1}

        return sorted(
            unique_patterns,
            key=lambda p: (severity_order.get(p.severity.value, 1), p.confidence),
            reverse=True
        )

    def _generate_decision_rationale(self, results: List[ModelResult], 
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
            rationale += f"Majority ({high_risk_models}/{model_count}) indicate high risk."
        elif final_risk > 0.7:
            rationale += "Weighted analysis indicates high risk."
        elif final_risk > 0.4:
            rationale += "Moderate risk detected."
        else:
            rationale += "Low risk indicated."

        return rationale

    def _smart_fallback_analysis(self, transcript: str, available_models: List[Tuple[str, Dict]]) -> EnsembleAnalysisResult:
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
            "patterns": [pattern.dict() for pattern in model_result.patterns],
            "model_used": model_name,
            "model_type": model_result.model_type.value,
            "processing_time": model_result.processing_time,
            "error": model_result.error
        }

    def _convert_to_ensemble_result(self, single_result: Dict, rationale: str) -> EnsembleAnalysisResult:
        """Convert single model result to ensemble format."""
        risk_score = single_result["risk_score"]
        confidence = single_result.get("confidence", 0.5)
        patterns = [ScamPattern(**p) if isinstance(p, dict) else p for p in single_result.get("patterns", [])]
        
        return EnsembleAnalysisResult(
            risk_score=risk_score,
            confidence=confidence,
            uncertainty=1.0 - confidence,
            risk_level=self._get_risk_level(risk_score),
            patterns=patterns,
            reasoning=rationale,
            red_flags=[],
            legitimacy_indicators=[],
            consensus_score=1.0,  # Perfect consensus for single model
            decision_rationale=rationale,
            models_used=[single_result["model_used"]],
            model_details=[],
            processing_time=single_result.get("processing_time", 0.0)
        )

    def _is_ollama_model_available(self, model_name: str) -> bool:
        """Check if Ollama model is available."""
        return self.available_models and model_name in self.available_models

    def _format_ensemble_result(self, ensemble_result: EnsembleAnalysisResult) -> Dict:
        """Format ensemble result for API response."""
        return {
            "risk_score": ensemble_result.risk_score,
            "confidence": ensemble_result.confidence,
            "uncertainty": ensemble_result.uncertainty,
            "risk_level": ensemble_result.risk_level.value,
            "patterns": [pattern.dict() for pattern in ensemble_result.patterns],
            "reasoning": ensemble_result.reasoning,
            "red_flags": ensemble_result.red_flags,
            "legitimacy_indicators": ensemble_result.legitimacy_indicators,
            "consensus_score": ensemble_result.consensus_score,
            "decision_rationale": ensemble_result.decision_rationale,
            "models_used": ensemble_result.models_used,
            "model_details": [
                {
                    "model": r.model_name,
                    "type": r.model_type.value,
                    "risk_score": r.risk_score,
                    "confidence": r.confidence,
                    "specialization": r.specialization.value,
                    "processing_time": r.processing_time,
                    "error": r.error
                }
                for r in ensemble_result.model_details
            ],
            "processing_time": ensemble_result.processing_time
        }

    def get_cost_stats(self) -> Dict[str, Any]:
        """Get cost statistics from adapters."""
        stats = {"local_models": "No cost tracking for local models"}
        
        if self.gemini_adapter:
            stats["gemini"] = self.gemini_adapter.get_cost_stats()
        else:
            stats["gemini"] = "Not available"
            
        return stats


# Factory function
def create_modern_enhanced_llm_analyzer(config: Dict) -> ModernEnhancedLLMAnalyzer:
    """Create modern enhanced LLM analyzer from configuration."""
    return ModernEnhancedLLMAnalyzer(config)
