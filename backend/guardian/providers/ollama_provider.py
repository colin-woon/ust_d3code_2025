"""
Ollama LLM Provider with ensemble analysis for QuantumBaes Guardian System.
Handles multiple local models with intelligent ensemble voting and fallback strategies.
"""

import json
import time
import logging
import statistics
from typing import Dict, List, Optional, Any, Tuple
import re
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
import concurrent.futures
import threading

from . import LLMProvider, ProviderType, ProviderStatus, ProviderHealth
from ..models import (
    ScamAnalysisResult, ScamPattern, PatternSeverity, PatternType,
    ModelResult, ModelType, ModelSpecialization
)

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """
    Ollama provider with ensemble analysis capabilities.
    Coordinates multiple local models for robust scam detection.
    """

    # Optimized prompt for reliable JSON output from local models
    FAST_SCAM_DETECTION_PROMPT = """Analyze this conversation for scam patterns. Respond with JSON only:

Example response: {{"risk_score": 0.8, "confidence": 0.9, "patterns": [{{"type": "Urgency Tactics", "evidence": "act now", "severity": "high", "explanation": "Creates pressure", "confidence": 0.9}}], "reasoning": "Multiple pressure tactics detected", "red_flags": ["Urgency language"], "legitimacy_indicators": []}}

Text: {transcript}

JSON:"""

    def __init__(self, config: Dict):
        """Initialize Ollama provider with ensemble configuration."""
        super().__init__(config)
        self.provider_type = ProviderType.OLLAMA

        # Extract Ollama-specific config
        ollama_config = config.get("guardian", {}).get("ollama", {})
        ensemble_config = config.get("guardian", {}).get("llm_ensemble", {})

        self.base_url = ollama_config.get("base_url", "http://localhost:11434").rstrip('/')
        self.timeout = ollama_config.get("timeout", 20)
        self.retry_attempts = ollama_config.get("retry_attempts", 1)

        # Ensemble settings
        self.models_config = ensemble_config.get("models", {})
        self.model_configs = ollama_config.get("model_configs", {})
        self.parallel_processing = ensemble_config.get("parallel_processing", True)
        self.early_exit_threshold = ensemble_config.get("early_exit_threshold", 0.8)
        self.min_models_required = ensemble_config.get("min_models_required", 1)

        # Create HTTP session with retry logic
        self.session = self._create_session()
        self.available_models = None

        # Metrics
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "ensemble_requests": 0,
            "single_model_requests": 0,
            "early_exits": 0
        }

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

    def analyze_transcript(self, transcript: str, sanitized: bool = False,
                         detected_pii: List[Dict] = None) -> ScamAnalysisResult:
        """
        Analyze transcript using ensemble of Ollama models.

        Args:
            transcript: Text to analyze
            sanitized: Whether text has been privacy-filtered (not used for local models)
            detected_pii: List of detected PII items (not used for local models)

        Returns:
            ScamAnalysisResult with ensemble analysis
        """
        start_time = time.time()
        self.metrics["total_requests"] += 1

        if not transcript or len(transcript.strip()) < 10:
            logger.warning("Transcript too short for analysis")
            return self._create_empty_result("Transcript too short for analysis")

        try:
            # Get enabled Ollama models
            enabled_models = self._get_enabled_models()

            if not enabled_models:
                raise RuntimeError("No Ollama models available for analysis")

            if len(enabled_models) >= self.min_models_required:
                # Use ensemble analysis
                result = self._ensemble_analysis(transcript, enabled_models)
                self.metrics["ensemble_requests"] += 1
            else:
                # Fallback to single model
                model_name = enabled_models[0] if enabled_models else list(self.models_config.keys())[0]
                result = self._single_model_analysis(transcript, model_name)
                self.metrics["single_model_requests"] += 1

            self.metrics["successful_requests"] += 1

            # Add processing time
            result.processing_time = time.time() - start_time

            logger.info(f"Ollama analysis completed in {result.processing_time:.2f}s (risk: {result.risk_score:.2f})")
            return result

        except Exception as e:
            self.metrics["failed_requests"] += 1
            logger.error(f"Ollama analysis failed: {str(e)}")
            return self._create_empty_result(f"Analysis failed: {str(e)}")

    def _get_enabled_models(self) -> List[str]:
        """Get list of enabled and available Ollama models."""
        enabled_models = []

        for model_name, model_config in self.models_config.items():
            if (model_config.get("enabled", True) and
                model_config.get("type") == "ollama" and
                self._is_model_available(model_name)):
                enabled_models.append(model_name)

        return enabled_models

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

    def _ensemble_analysis(self, transcript: str, enabled_models: List[str]) -> ScamAnalysisResult:
        """Perform ensemble analysis using multiple models."""
        model_results = []

        if self.parallel_processing and len(enabled_models) > 1:
            model_results = self._parallel_model_analysis(transcript, enabled_models)
        else:
            model_results = self._sequential_model_analysis(transcript, enabled_models)

        if not model_results:
            raise RuntimeError("All models failed to provide valid results")

        return self._combine_model_results(model_results)

    def _parallel_model_analysis(self, transcript: str, enabled_models: List[str]) -> List[ModelResult]:
        """Run model analysis in parallel with early exit."""
        model_results = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(enabled_models), 3)) as executor:
            # Submit all model analysis tasks
            future_to_model = {
                executor.submit(self._analyze_with_model, transcript, model_name): model_name
                for model_name in enabled_models
            }

            try:
                for future in concurrent.futures.as_completed(future_to_model, timeout=self.timeout + 5):
                    model_name = future_to_model[future]
                    try:
                        result = future.result(timeout=2)
                        if result.error is None:
                            model_results.append(result)
                            logger.info(f"✅ Model {model_name} completed successfully")

                            # Early exit logic
                            if (result.confidence >= self.early_exit_threshold and
                                (result.risk_score <= 0.2 or result.risk_score >= 0.8)):
                                logger.info(f"🚀 Early exit triggered by {model_name}")
                                self.metrics["early_exits"] += 1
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
                logger.warning("⏰ Parallel analysis timed out, using partial results")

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

        prompt = self.FAST_SCAM_DETECTION_PROMPT.format(transcript=transcript)
        start_time = time.time()

        try:
            response = self._call_ollama(model_name, prompt)
            parsed_result = self._parse_llm_response(response)
            processing_time = time.time() - start_time

            # Convert to Pydantic models
            patterns = self._convert_patterns(parsed_result.get("patterns", []))

            return ModelResult(
                model_name=model_name,
                model_type=ModelType.OLLAMA,
                risk_score=max(0.0, min(1.0, parsed_result.get("risk_score", 0.0))),
                confidence=max(0.0, min(1.0, parsed_result.get("confidence", 0.5))),
                patterns=patterns,
                processing_time=processing_time,
                specialization=ModelSpecialization(specialization),
                error=parsed_result.get("error")
            )

        except Exception as e:
            processing_time = time.time() - start_time
            return ModelResult(
                model_name=model_name,
                model_type=ModelType.OLLAMA,
                risk_score=0.0,
                confidence=0.0,
                patterns=[],
                processing_time=processing_time,
                specialization=ModelSpecialization(specialization),
                error=str(e)
            )

    def _single_model_analysis(self, transcript: str, model_name: str) -> ScamAnalysisResult:
        """Fallback to single model analysis."""
        model_result = self._analyze_with_model(transcript, model_name)

        if model_result.error:
            raise RuntimeError(f"Single model analysis failed: {model_result.error}")

        return ScamAnalysisResult(
            risk_score=model_result.risk_score,
            confidence=model_result.confidence,
            patterns=model_result.patterns,
            reasoning=f"Single model analysis by {model_name}",
            red_flags=[p.type for p in model_result.patterns if p.severity == PatternSeverity.HIGH],
            legitimacy_indicators=[],
            processing_time=model_result.processing_time
        )

    def _combine_model_results(self, results: List[ModelResult]) -> ScamAnalysisResult:
        """Combine multiple model results into ensemble decision."""
        if not results:
            raise ValueError("No valid model results to combine")

        # Calculate weighted scores
        total_weight = 0
        weighted_risk_sum = 0
        weighted_confidence_sum = 0
        all_patterns = []
        total_processing_time = 0

        for result in results:
            model_config = self.models_config.get(result.model_name, {})
            weight = model_config.get("weight", 1.0 / len(results))

            # Weight by both configured weight and model confidence
            effective_weight = weight * result.confidence

            weighted_risk_sum += result.risk_score * effective_weight
            weighted_confidence_sum += result.confidence * effective_weight
            total_weight += effective_weight
            all_patterns.extend(result.patterns)
            total_processing_time += result.processing_time

        # Calculate final scores
        if total_weight > 0:
            final_risk_score = weighted_risk_sum / total_weight
            final_confidence = weighted_confidence_sum / total_weight
        else:
            final_risk_score = statistics.mean([r.risk_score for r in results])
            final_confidence = statistics.mean([r.confidence for r in results])

        # Deduplicate patterns
        unique_patterns = self._deduplicate_patterns(all_patterns)

        # Generate reasoning
        model_names = [r.model_name for r in results]
        reasoning = f"Ensemble analysis by {len(results)} models: {', '.join(model_names)}"

        # Extract red flags and legitimacy indicators
        red_flags = list(set([
            p.type for p in unique_patterns
            if p.severity == PatternSeverity.HIGH
        ]))

        legitimacy_indicators = []  # Local models don't typically identify legitimacy indicators

        return ScamAnalysisResult(
            risk_score=max(0.0, min(1.0, final_risk_score)),
            confidence=max(0.0, min(1.0, final_confidence)),
            patterns=unique_patterns,
            reasoning=reasoning,
            red_flags=red_flags,
            legitimacy_indicators=legitimacy_indicators,
            processing_time=total_processing_time
        )

    def _deduplicate_patterns(self, patterns: List[ScamPattern]) -> List[ScamPattern]:
        """Remove duplicate patterns and rank by confidence."""
        seen_patterns = {}

        for pattern in patterns:
            key = f"{pattern.type}_{pattern.evidence[:50]}"
            if key not in seen_patterns or pattern.confidence > seen_patterns[key].confidence:
                seen_patterns[key] = pattern

        # Sort by severity and confidence
        unique_patterns = list(seen_patterns.values())
        severity_order = {PatternSeverity.HIGH: 3, PatternSeverity.MEDIUM: 2, PatternSeverity.LOW: 1}

        return sorted(
            unique_patterns,
            key=lambda p: (severity_order.get(p.severity, 1), p.confidence),
            reverse=True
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

    def _call_ollama(self, model: str, prompt: str) -> str:
        """Call Ollama API with model-specific configuration."""
        try:
            url = f"{self.base_url}/api/generate"
            model_config = self.model_configs.get(model, {})

            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": model_config.get("temperature", 0.0),
                    "top_p": model_config.get("top_p", 0.95),
                    "num_predict": model_config.get("num_predict", 200),
                }
            }

            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()

            result = response.json()
            return result.get("response", "")

        except requests.exceptions.Timeout:
            raise RuntimeError(f"Ollama request timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to call Ollama API: {str(e)}")

    def _parse_llm_response(self, response: str) -> Dict:
        """Parse and validate LLM response with robust JSON extraction."""
        try:
            # Clean the response
            cleaned_response = self._clean_response(response)

            # Extract JSON
            json_data = self._extract_json_robust(cleaned_response)

            if json_data:
                return {
                    "risk_score": max(0.0, min(1.0, float(json_data.get("risk_score", 0.0)))),
                    "confidence": max(0.0, min(1.0, float(json_data.get("confidence", 0.5)))),
                    "patterns": json_data.get("patterns", []),
                    "reasoning": json_data.get("reasoning", ""),
                    "red_flags": json_data.get("red_flags", []),
                    "legitimacy_indicators": json_data.get("legitimacy_indicators", [])
                }
            else:
                # Fallback to safe defaults
                return {
                    "risk_score": 0.3,
                    "confidence": 0.5,
                    "patterns": [],
                    "reasoning": "Failed to parse response",
                    "red_flags": [],
                    "legitimacy_indicators": []
                }

        except Exception as e:
            logger.error(f"Failed to parse LLM response: {str(e)}")
            return {
                "risk_score": 0.3,
                "confidence": 0.5,
                "patterns": [],
                "reasoning": f"Parse error: {str(e)}",
                "red_flags": [],
                "legitimacy_indicators": [],
                "error": str(e)
            }

    def _clean_response(self, response: str) -> str:
        """Clean response by removing extra formatting."""
        # Remove markdown code blocks
        cleaned = re.sub(r'```json\s*', '', response)
        cleaned = re.sub(r'```\s*', '', cleaned)
        return cleaned.strip()

    def _extract_json_robust(self, text: str) -> Optional[Dict]:
        """Extract JSON with multiple fallback methods."""
        # Method 1: Find complete JSON object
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

        # Method 2: Extract basic values using regex
        risk_match = re.search(r'"risk_score":\s*([0-9.]+)', text)
        conf_match = re.search(r'"confidence":\s*([0-9.]+)', text)

        if risk_match and conf_match:
            return {
                "risk_score": float(risk_match.group(1)),
                "confidence": float(conf_match.group(1)),
                "patterns": []
            }

        return None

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
        """Check health of Ollama service and models."""
        try:
            # Check Ollama service
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return ProviderHealth(
                    status=ProviderStatus.UNHEALTHY,
                    details={},
                    error=f"Ollama service not responding: {response.status_code}"
                )

            # Get available models
            available_models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in available_models]
            self.available_models = model_names

            # Check configured models
            enabled_models = self._get_enabled_models()

            return ProviderHealth(
                status=ProviderStatus.HEALTHY,
                details={
                    "available_models": model_names,
                    "enabled_models": enabled_models,
                    "models_count": len(enabled_models),
                    "ensemble_enabled": len(enabled_models) >= self.min_models_required,
                    "metrics": self.metrics.copy()
                }
            )

        except Exception as e:
            logger.error(f"Ollama health check failed: {str(e)}")
            return ProviderHealth(
                status=ProviderStatus.UNAVAILABLE,
                details={},
                error=str(e)
            )

    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        if self.available_models is None:
            health = self.check_health()
            if health.status == ProviderStatus.HEALTHY:
                return health.details.get("available_models", [])
            return []
        return self.available_models

    def get_metrics(self) -> Dict[str, Any]:
        """Get provider metrics."""
        return self.metrics.copy()


# Register the provider
from . import ProviderFactory
from ..providers import ProviderType

ProviderFactory.register_provider(ProviderType.OLLAMA, OllamaProvider)