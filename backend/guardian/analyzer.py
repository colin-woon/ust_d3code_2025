"""
Ensemble Analyzer for QuantumBaes Guardian System.
Coordinates multiple LLM providers with intelligent fallback strategies.
"""

import logging
import time
from typing import Dict, List, Optional, Any
from enum import Enum

from .providers import LLMProvider, ProviderFactory, ProviderType, ProviderStatus
from .config_manager import ConfigManager
from .models import ScamAnalysisResult, RiskLevel

logger = logging.getLogger(__name__)


class AnalysisStrategy(str, Enum):
    """Different analysis strategies."""
    LOCAL_FIRST = "local_first"          # Try local models first, cloud as fallback
    CLOUD_FIRST = "cloud_first"          # Try cloud first, local as fallback
    LOCAL_ONLY = "local_only"            # Only use local models
    CLOUD_ONLY = "cloud_only"            # Only use cloud models (with privacy filtering)


class EnsembleAnalyzer:
    """
    Ensemble analyzer that coordinates multiple LLM providers.
    Implements intelligent fallback strategies and provider selection.
    """

    def __init__(self, config_manager: ConfigManager):
        """Initialize ensemble analyzer with configuration."""
        self.config_manager = config_manager
        self.providers = {}
        self.strategy = self._determine_strategy()

        # Performance metrics
        self.metrics = {
            "total_analyses": 0,
            "successful_analyses": 0,
            "failed_analyses": 0,
            "local_analyses": 0,
            "cloud_analyses": 0,
            "fallback_uses": 0,
            "avg_processing_time": 0.0
        }

        self._initialize_providers()

    def _determine_strategy(self) -> AnalysisStrategy:
        """Determine analysis strategy based on configuration."""
        pipeline_config = self.config_manager.guardian_config.pipeline

        if not pipeline_config.enabled:
            return AnalysisStrategy.LOCAL_ONLY

        # Only prefer cloud if we actually have a valid API key
        has_gemini_key = bool(self.config_manager.guardian_config.gemini.api_key)
        if pipeline_config.prefer_cloud and has_gemini_key:
            return AnalysisStrategy.LOCAL_FIRST  # Local ensemble first, cloud fallback
        else:
            return AnalysisStrategy.LOCAL_ONLY

    def _initialize_providers(self):
        """Initialize all available providers."""
        raw_config = self.config_manager.raw_config

        # Initialize Ollama provider
        try:
            ollama_models = self.config_manager.get_ollama_models()
            if ollama_models:
                self.providers[ProviderType.OLLAMA] = ProviderFactory.create_provider(
                    ProviderType.OLLAMA, raw_config
                )
                logger.info(f"✅ Ollama provider initialized with {len(ollama_models)} models")
        except Exception as e:
            logger.warning(f"Failed to initialize Ollama provider: {e}")

        # Initialize Gemini provider (always initialize for status reporting)
        try:
            # Always initialize Gemini provider so we can report its status
            self.providers[ProviderType.GEMINI] = ProviderFactory.create_provider(
                ProviderType.GEMINI, raw_config
            )
            if self.config_manager.guardian_config.gemini.api_key:
                logger.info("✅ Gemini provider initialized")
            else:
                logger.info("⚠️ Gemini provider initialized (API key not configured)")
        except Exception as e:
            logger.warning(f"Failed to initialize Gemini provider: {e}")

        if not self.providers:
            raise RuntimeError("No LLM providers could be initialized")

        logger.info(f"Ensemble analyzer initialized with strategy: {self.strategy}")

    def analyze_transcript(self, transcript: str, sanitized: bool = False,
                         detected_pii: List[Dict] = None) -> ScamAnalysisResult:
        """
        Analyze transcript using the configured strategy.

        Args:
            transcript: Text to analyze
            sanitized: Whether text has been privacy-filtered
            detected_pii: List of detected PII items

        Returns:
            ScamAnalysisResult from the best available provider
        """
        start_time = time.time()
        self.metrics["total_analyses"] += 1

        try:
            if self.strategy == AnalysisStrategy.LOCAL_FIRST:
                result = self._local_first_analysis(transcript, sanitized, detected_pii)
            elif self.strategy == AnalysisStrategy.CLOUD_FIRST:
                result = self._cloud_first_analysis(transcript, sanitized, detected_pii)
            elif self.strategy == AnalysisStrategy.LOCAL_ONLY:
                result = self._local_only_analysis(transcript, sanitized, detected_pii)
            elif self.strategy == AnalysisStrategy.CLOUD_ONLY:
                result = self._cloud_only_analysis(transcript, sanitized, detected_pii)
            else:
                raise ValueError(f"Unknown analysis strategy: {self.strategy}")

            # Update metrics
            processing_time = time.time() - start_time
            self.metrics["successful_analyses"] += 1
            self.metrics["avg_processing_time"] = (
                (self.metrics["avg_processing_time"] * (self.metrics["successful_analyses"] - 1) + processing_time) /
                self.metrics["successful_analyses"]
            )

            # Add processing time to result
            result.processing_time = processing_time

            logger.info(f"Ensemble analysis completed in {processing_time:.2f}s (risk: {result.risk_score:.2f})")
            return result

        except Exception as e:
            self.metrics["failed_analyses"] += 1
            logger.error(f"Ensemble analysis failed: {str(e)}")
            return self._create_fallback_result(str(e))

    def _local_first_analysis(self, transcript: str, sanitized: bool,
                            detected_pii: List[Dict]) -> ScamAnalysisResult:
        """Try local models first, fallback to cloud if needed."""
        # First, try local ensemble
        if ProviderType.OLLAMA in self.providers:
            try:
                result = self.providers[ProviderType.OLLAMA].analyze_transcript(
                    transcript, sanitized, detected_pii
                )
                self.metrics["local_analyses"] += 1

                # Check if result is satisfactory (high confidence or clear decision)
                if result.confidence >= 0.7 or result.risk_score <= 0.2 or result.risk_score >= 0.8:
                    return result

                # If local result has low confidence, try cloud as enhancement
                if ProviderType.GEMINI in self.providers and sanitized and self._is_gemini_configured():
                    logger.info("Local analysis has low confidence, trying cloud enhancement...")
                    cloud_result = self._try_cloud_analysis(transcript, detected_pii)
                    if cloud_result:
                        # Combine insights (simple strategy: take higher confidence result)
                        if cloud_result.confidence > result.confidence:
                            self.metrics["fallback_uses"] += 1
                            return cloud_result

                return result

            except Exception as e:
                logger.warning(f"Local analysis failed: {e}, trying cloud fallback")

        # Fallback to cloud if local fails
        if ProviderType.GEMINI in self.providers and sanitized and self._is_gemini_configured():
            cloud_result = self._try_cloud_analysis(transcript, detected_pii)
            if cloud_result:
                self.metrics["fallback_uses"] += 1
                return cloud_result

        raise RuntimeError("All analysis methods failed")

    def _cloud_first_analysis(self, transcript: str, sanitized: bool,
                            detected_pii: List[Dict]) -> ScamAnalysisResult:
        """Try cloud first, fallback to local if needed."""
        # First, try cloud (only if data is sanitized and configured)
        if ProviderType.GEMINI in self.providers and sanitized and self._is_gemini_configured():
            cloud_result = self._try_cloud_analysis(transcript, detected_pii)
            if cloud_result:
                self.metrics["cloud_analyses"] += 1
                return cloud_result

        # Fallback to local
        if ProviderType.OLLAMA in self.providers:
            result = self.providers[ProviderType.OLLAMA].analyze_transcript(
                transcript, sanitized, detected_pii
            )
            self.metrics["fallback_uses"] += 1
            self.metrics["local_analyses"] += 1
            return result

        raise RuntimeError("All analysis methods failed")

    def _local_only_analysis(self, transcript: str, sanitized: bool,
                           detected_pii: List[Dict]) -> ScamAnalysisResult:
        """Use only local models."""
        if ProviderType.OLLAMA not in self.providers:
            raise RuntimeError("Local analysis requested but Ollama provider not available")

        result = self.providers[ProviderType.OLLAMA].analyze_transcript(
            transcript, sanitized, detected_pii
        )
        self.metrics["local_analyses"] += 1
        return result

    def _cloud_only_analysis(self, transcript: str, sanitized: bool,
                           detected_pii: List[Dict]) -> ScamAnalysisResult:
        """Use only cloud models (requires sanitized data)."""
        if not sanitized:
            raise RuntimeError("Cloud-only analysis requires sanitized data")

        if ProviderType.GEMINI not in self.providers or not self._is_gemini_configured():
            raise RuntimeError("Cloud analysis requested but Gemini provider not available or not configured")

        result = self.providers[ProviderType.GEMINI].analyze_transcript(
            transcript, sanitized, detected_pii
        )
        self.metrics["cloud_analyses"] += 1
        return result

    def _try_cloud_analysis(self, transcript: str, detected_pii: List[Dict]) -> Optional[ScamAnalysisResult]:
        """Try cloud analysis with error handling."""
        try:
            result = self.providers[ProviderType.GEMINI].analyze_transcript(
                transcript, sanitized=True, detected_pii=detected_pii
            )
            self.metrics["cloud_analyses"] += 1
            return result
        except Exception as e:
            logger.warning(f"Cloud analysis failed: {e}")
            return None

    def _create_fallback_result(self, error_message: str) -> ScamAnalysisResult:
        """Create a fallback result when all providers fail."""
        return ScamAnalysisResult(
            risk_score=0.5,  # Neutral risk score when uncertain
            confidence=0.0,  # Zero confidence since analysis failed
            patterns=[],
            reasoning=f"Analysis failed: {error_message}",
            red_flags=["Analysis system unavailable"],
            legitimacy_indicators=[]
        )

    def check_health(self) -> Dict[str, Any]:
        """Check health of all providers and overall system."""
        health_report = {
            "strategy": self.strategy.value,
            "providers": {},
            "overall_status": "healthy",
            "metrics": self.metrics.copy()
        }

        all_healthy = True

        for provider_type, provider in self.providers.items():
            provider_health = provider.check_health()
            health_report["providers"][provider_type.value] = {
                "status": provider_health.status.value,
                "details": provider_health.details,
                "error": provider_health.error
            }

            if provider_health.status != ProviderStatus.HEALTHY:
                all_healthy = False

        # Determine overall status
        if not all_healthy:
            if not self.providers:
                health_report["overall_status"] = "critical"
            elif any(p.check_health().status == ProviderStatus.HEALTHY for p in self.providers.values()):
                health_report["overall_status"] = "degraded"
            else:
                health_report["overall_status"] = "unhealthy"

        return health_report

    def get_available_models(self) -> Dict[str, List[str]]:
        """Get available models from all providers."""
        models = {}
        for provider_type, provider in self.providers.items():
            models[provider_type.value] = provider.get_available_models()
        return models

    def get_metrics(self) -> Dict[str, Any]:
        """Get ensemble analyzer metrics."""
        provider_metrics = {}
        for provider_type, provider in self.providers.items():
            if hasattr(provider, 'get_metrics'):
                provider_metrics[provider_type.value] = provider.get_metrics()

        return {
            "ensemble": self.metrics.copy(),
            "providers": provider_metrics,
            "strategy": self.strategy.value,
            "active_providers": list(self.providers.keys())
        }

    def update_strategy(self, new_strategy: AnalysisStrategy):
        """Update analysis strategy at runtime."""
        old_strategy = self.strategy
        self.strategy = new_strategy
        logger.info(f"Analysis strategy updated from {old_strategy} to {new_strategy}")

    def get_risk_level(self, risk_score: float) -> RiskLevel:
        """Convert risk score to categorical risk level."""
        if risk_score >= 0.8:
            return RiskLevel.VERY_HIGH
        elif risk_score >= 0.6:
            return RiskLevel.HIGH
        elif risk_score >= 0.4:
            return RiskLevel.MEDIUM
        elif risk_score >= 0.2:
            return RiskLevel.LOW
        else:
            return RiskLevel.VERY_LOW

    def _is_gemini_configured(self) -> bool:
        """Check if Gemini provider is properly configured with API key."""
        return (
            ProviderType.GEMINI in self.providers and
            bool(self.config_manager.guardian_config.gemini.api_key)
        )


def create_ensemble_analyzer(config_manager: ConfigManager) -> EnsembleAnalyzer:
    """Factory function to create EnsembleAnalyzer."""
    return EnsembleAnalyzer(config_manager)