"""
Privacy-Preserving Analysis Pipeline for QuantumBaes Guardian System.
Orchestrates: Audio → STT → Privacy Filter → Enhanced Analysis → Trust Calculation
Clean architecture with proper separation of concerns.
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple

from .stt_processor import STTProcessor, create_stt_processor
from .privacy_filter import PrivacyFilter, PrivacyFilterResult, create_privacy_filter
from .analyzer import EnsembleAnalyzer, create_ensemble_analyzer
from .config_manager import ConfigManager, create_config_manager
from .models import TrustMetrics, RiskLevel, ScamAnalysisResult

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    """Pipeline stage identifiers."""
    STT = "stt"
    PRIVACY_FILTER = "privacy_filter"
    ANALYSIS = "analysis"
    TRUST_CALCULATION = "trust_calculation"


class PipelineStatus(str, Enum):
    """Pipeline execution status."""
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILURE = "failure"


@dataclass
class StageResult:
    """Result from a single pipeline stage."""
    stage: PipelineStage
    success: bool
    data: Any
    processing_time: float
    error: Optional[str] = None
    warnings: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


@dataclass
class PipelineResult:
    """Complete pipeline execution result."""
    # Final results
    trust_metrics: TrustMetrics
    analysis_result: Optional[ScamAnalysisResult] = None

    # Stage results
    stt_result: Optional[StageResult] = None
    privacy_result: Optional[StageResult] = None
    analysis_stage_result: Optional[StageResult] = None

    # Pipeline metadata
    status: PipelineStatus = PipelineStatus.SUCCESS
    total_processing_time: float = 0.0
    stages_completed: List[str] = None
    privacy_protected: bool = False
    errors: List[str] = None
    warnings: List[str] = None

    def __post_init__(self):
        if self.stages_completed is None:
            self.stages_completed = []
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []


class GuardianPipeline:
    """
    Main orchestrator for the privacy-preserving analysis pipeline.
    Coordinates all stages with clean separation of concerns.
    """

    def __init__(self, raw_config: Dict):
        """Initialize pipeline with configuration."""
        self.config_manager = create_config_manager(raw_config)

        # Initialize components
        self.stt_processor = None
        self.privacy_filter = None
        self.analyzer = None

        # Pipeline settings
        self.privacy_required = self.config_manager.is_privacy_required()
        self.trust_weights = self.config_manager.get_trust_weights()

        # Performance metrics
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "privacy_protected_requests": 0,
            "avg_processing_time": 0.0
        }

        self._initialize_components()

    def _initialize_components(self):
        """Initialize all pipeline components."""
        try:
            # Initialize STT processor
            logger.info("Initializing STT processor...")
            self.stt_processor = create_stt_processor(self.config_manager.raw_config)
            logger.info("✅ STT processor initialized")

            # Initialize privacy filter if required
            if self.privacy_required:
                logger.info("Initializing privacy filter...")
                self.privacy_filter = create_privacy_filter(self.config_manager.raw_config)
                logger.info("✅ Privacy filter initialized")

            # Initialize ensemble analyzer
            logger.info("Initializing ensemble analyzer...")
            self.analyzer = create_ensemble_analyzer(self.config_manager)
            logger.info("✅ Ensemble analyzer initialized")

        except Exception as e:
            logger.error(f"Pipeline initialization failed: {str(e)}")
            raise RuntimeError(f"Failed to initialize Guardian pipeline: {str(e)}")

    def analyze_audio(self, audio_path: str, voice_auth_score: float = 0.5) -> PipelineResult:
        """
        Run complete privacy-preserving analysis pipeline on audio file.

        Args:
            audio_path: Path to audio file
            voice_auth_score: Voice authentication score from quantum models

        Returns:
            PipelineResult with complete analysis and trust metrics
        """
        start_time = time.time()
        self.metrics["total_requests"] += 1

        logger.info(f"🚀 Starting Guardian pipeline analysis for: {audio_path}")

        # Initialize result
        result = PipelineResult(
            trust_metrics=self._create_default_trust_metrics(voice_auth_score)
        )

        try:
            # Stage 1: Speech-to-Text
            stt_result = self._run_stt_stage(audio_path)
            result.stt_result = stt_result

            if not stt_result.success:
                result.errors.append(f"STT failed: {stt_result.error}")
                return self._finalize_error_result(result, start_time, "STT stage failed")

            transcript = stt_result.data.get("text", "")
            if not transcript or len(transcript.strip()) < 10:
                result.errors.append("Transcript too short for analysis")
                return self._finalize_error_result(result, start_time, "Insufficient transcript")

            result.stages_completed.append("stt")

            # Stage 2: Privacy Filtering (if enabled)
            sanitized_text = transcript
            detected_pii = []

            if self.privacy_required and self.privacy_filter:
                privacy_result = self._run_privacy_stage(transcript)
                result.privacy_result = privacy_result

                if privacy_result.success:
                    filter_data = privacy_result.data
                    sanitized_text = filter_data.sanitized_text
                    detected_pii = filter_data.detected_pii
                    result.privacy_protected = True
                    result.stages_completed.append("privacy_filter")

                    if len(detected_pii) > 0:
                        self.metrics["privacy_protected_requests"] += 1
                        logger.info(f"Privacy filter protected {len(detected_pii)} PII items")
                else:
                    # Privacy filtering failed - decide whether to continue
                    strict_mode = self.config_manager.guardian_config.privacy.strict_mode
                    if strict_mode:
                        result.errors.append(f"Privacy filtering failed: {privacy_result.error}")
                        return self._finalize_error_result(result, start_time, "Privacy filtering required but failed")
                    else:
                        result.warnings.append(f"Privacy filtering failed, using original text: {privacy_result.error}")

            # Stage 3: Enhanced Analysis
            analysis_result = self._run_analysis_stage(sanitized_text, result.privacy_protected, detected_pii)
            result.analysis_stage_result = analysis_result

            if not analysis_result.success:
                result.errors.append(f"Analysis failed: {analysis_result.error}")
                return self._finalize_error_result(result, start_time, "Analysis stage failed")

            analysis_data = analysis_result.data
            result.analysis_result = analysis_data
            result.stages_completed.append("analysis")

            # Stage 4: Trust Calculation
            result.trust_metrics = self._calculate_trust_metrics(
                voice_auth_score, analysis_data, detected_pii
            )
            result.stages_completed.append("trust_calculation")

            # Finalize successful result
            result.status = PipelineStatus.SUCCESS
            self.metrics["successful_requests"] += 1

            logger.info("✅ Guardian pipeline completed successfully")
            return self._finalize_result(result, start_time)

        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            result.errors.append(f"Pipeline execution failed: {str(e)}")
            return self._finalize_error_result(result, start_time, str(e))

    def _run_stt_stage(self, audio_path: str) -> StageResult:
        """Run Speech-to-Text stage."""
        logger.info("🎙️ Running STT stage...")
        start_time = time.time()

        try:
            if not self.stt_processor:
                raise RuntimeError("STT processor not initialized")

            transcript_data, processing_time = self.stt_processor.process_audio(audio_path)

            return StageResult(
                stage=PipelineStage.STT,
                success=True,
                data=transcript_data,
                processing_time=time.time() - start_time
            )

        except Exception as e:
            logger.error(f"STT stage failed: {str(e)}")
            return StageResult(
                stage=PipelineStage.STT,
                success=False,
                data={},
                processing_time=time.time() - start_time,
                error=str(e)
            )

    def _run_privacy_stage(self, transcript: str) -> StageResult:
        """Run Privacy Filtering stage."""
        logger.info("🛡️ Running privacy filter stage...")
        start_time = time.time()

        try:
            if not self.privacy_filter:
                raise RuntimeError("Privacy filter not initialized")

            filter_result = self.privacy_filter.filter_text(transcript)

            if filter_result.error:
                raise RuntimeError(filter_result.error)

            return StageResult(
                stage=PipelineStage.PRIVACY_FILTER,
                success=True,
                data=filter_result,
                processing_time=time.time() - start_time
            )

        except Exception as e:
            logger.error(f"Privacy filter stage failed: {str(e)}")
            return StageResult(
                stage=PipelineStage.PRIVACY_FILTER,
                success=False,
                data=None,
                processing_time=time.time() - start_time,
                error=str(e)
            )

    def _run_analysis_stage(self, text: str, sanitized: bool, detected_pii: List[Dict]) -> StageResult:
        """Run Enhanced Analysis stage."""
        logger.info(f"🧠 Running analysis stage (sanitized: {sanitized})...")
        start_time = time.time()

        try:
            if not self.analyzer:
                raise RuntimeError("Analyzer not initialized")

            analysis_result = self.analyzer.analyze_transcript(text, sanitized, detected_pii)

            return StageResult(
                stage=PipelineStage.ANALYSIS,
                success=True,
                data=analysis_result,
                processing_time=time.time() - start_time
            )

        except Exception as e:
            logger.error(f"Analysis stage failed: {str(e)}")
            return StageResult(
                stage=PipelineStage.ANALYSIS,
                success=False,
                data=None,
                processing_time=time.time() - start_time,
                error=str(e)
            )

    def _calculate_trust_metrics(self, voice_auth_score: float, analysis_result: ScamAnalysisResult,
                               detected_pii: List[Dict]) -> TrustMetrics:
        """Calculate final trust metrics from all stages."""
        try:
            # Extract content risk score
            content_risk_score = analysis_result.risk_score
            content_confidence = analysis_result.confidence

            # Calculate privacy impact bonus
            privacy_bonus = 0.0
            if detected_pii:
                # Small bonus for successfully protecting sensitive data
                pii_count = len(detected_pii)
                privacy_bonus = min(0.05, pii_count * 0.01)

            # Get trust weights
            voice_weight = self.trust_weights.get("voice", 0.6)
            content_weight = self.trust_weights.get("content", 0.4)

            # Calculate content trust score (inverse of risk)
            content_trust_score = 1.0 - content_risk_score

            # Calculate weighted trust score
            trust_score = (
                voice_weight * voice_auth_score +
                content_weight * content_trust_score +
                privacy_bonus
            )
            trust_score = max(0.0, min(1.0, trust_score))

            # Calculate overall confidence
            overall_confidence = (
                voice_weight * 0.8 + content_weight * content_confidence
            ) / (voice_weight + content_weight)

            # Calculate uncertainty
            uncertainty = 1.0 - overall_confidence

            # Determine risk level
            risk_level = self._get_risk_level(trust_score)

            # Generate explanation
            pii_info = f" {len(detected_pii)} PII items protected." if detected_pii else ""
            explanation = (
                f"Trust assessment based on voice authentication ({voice_auth_score:.2f}) "
                f"and content analysis (risk: {content_risk_score:.2f}).{pii_info}"
            )

            return TrustMetrics(
                trust_score=trust_score,
                confidence=overall_confidence,
                uncertainty=uncertainty,
                risk_level=risk_level,
                voice_component=voice_auth_score,
                content_component=content_trust_score,
                voice_auth_score=voice_auth_score,
                content_risk_score=content_risk_score,
                explanation=explanation
            )

        except Exception as e:
            logger.error(f"Trust metrics calculation failed: {str(e)}")
            return self._create_default_trust_metrics(voice_auth_score, f"Trust calculation failed: {str(e)}")

    def _get_risk_level(self, trust_score: float) -> RiskLevel:
        """Convert trust score to categorical risk level."""
        if trust_score >= 0.8:
            return RiskLevel.VERY_LOW
        elif trust_score >= 0.6:
            return RiskLevel.LOW
        elif trust_score >= 0.4:
            return RiskLevel.MEDIUM
        elif trust_score >= 0.2:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH

    def _create_default_trust_metrics(self, voice_auth_score: float,
                                    error_message: str = "Analysis in progress") -> TrustMetrics:
        """Create default trust metrics."""
        return TrustMetrics(
            trust_score=0.0,
            confidence=0.0,
            uncertainty=1.0,
            risk_level=RiskLevel.MEDIUM,
            voice_component=voice_auth_score,
            content_component=0.0,
            voice_auth_score=voice_auth_score,
            content_risk_score=1.0,
            explanation=error_message
        )

    def _finalize_result(self, result: PipelineResult, start_time: float) -> PipelineResult:
        """Finalize successful pipeline result with metadata."""
        processing_time = time.time() - start_time
        result.total_processing_time = processing_time

        # Update average processing time
        self.metrics["avg_processing_time"] = (
            (self.metrics["avg_processing_time"] * (self.metrics["successful_requests"] - 1) + processing_time) /
            self.metrics["successful_requests"]
        )

        logger.info(f"Pipeline completed in {processing_time:.2f}s, stages: {result.stages_completed}")
        return result

    def _finalize_error_result(self, result: PipelineResult, start_time: float,
                             error_message: str) -> PipelineResult:
        """Finalize failed pipeline result."""
        processing_time = time.time() - start_time
        result.total_processing_time = processing_time
        result.status = PipelineStatus.FAILURE
        result.trust_metrics = self._create_default_trust_metrics(
            result.trust_metrics.voice_auth_score, error_message
        )

        self.metrics["failed_requests"] += 1
        logger.error(f"Pipeline failed in {processing_time:.2f}s: {error_message}")
        return result

    def check_health(self) -> Dict[str, Any]:
        """Check health of all pipeline components."""
        health_report = {
            "pipeline_status": "healthy",
            "components": {},
            "configuration": self.config_manager.get_debug_info(),
            "performance": self.metrics.copy()
        }

        all_healthy = True

        # Check STT processor
        if self.stt_processor:
            health_report["components"]["stt"] = {"status": "healthy", "processor": "whisper"}
        else:
            health_report["components"]["stt"] = {"status": "not_initialized"}
            all_healthy = False

        # Check privacy filter
        if self.privacy_filter:
            filter_health = self.privacy_filter.check_health()
            health_report["components"]["privacy_filter"] = filter_health
            if filter_health.get("status") != "healthy":
                all_healthy = False
        else:
            health_report["components"]["privacy_filter"] = {"status": "disabled"}

        # Check analyzer
        if self.analyzer:
            analyzer_health = self.analyzer.check_health()
            health_report["components"]["analyzer"] = analyzer_health
            if analyzer_health.get("overall_status") != "healthy":
                all_healthy = False
        else:
            health_report["components"]["analyzer"] = {"status": "not_initialized"}
            all_healthy = False

        # Set overall status
        if not all_healthy:
            health_report["pipeline_status"] = "degraded" if self.analyzer else "critical"

        return health_report

    def get_metrics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline metrics."""
        metrics = {
            "pipeline": self.metrics.copy(),
            "configuration": {
                "privacy_required": self.privacy_required,
                "trust_weights": self.trust_weights,
                "strategy": getattr(self.analyzer, 'strategy', None)
            }
        }

        # Add component metrics
        if self.analyzer:
            metrics["analyzer"] = self.analyzer.get_metrics()

        if self.privacy_filter and hasattr(self.privacy_filter, 'get_metrics'):
            metrics["privacy_filter"] = self.privacy_filter.get_metrics()

        return metrics


class GuardianSystem:
    """
    Main Guardian system that provides a simplified interface.
    Factory-pattern entry point for the entire system.
    """

    def __init__(self, raw_config: Dict):
        """Initialize Guardian system."""
        self.pipeline = GuardianPipeline(raw_config)

    def analyze_audio(self, audio_path: str, voice_auth_score: float = 0.5) -> PipelineResult:
        """Analyze audio file and return complete results."""
        return self.pipeline.analyze_audio(audio_path, voice_auth_score)

    def check_health(self) -> Dict[str, Any]:
        """Check system health."""
        return self.pipeline.check_health()

    def get_metrics(self) -> Dict[str, Any]:
        """Get system metrics."""
        return self.pipeline.get_metrics()


# Factory functions
def create_guardian_system(raw_config: Dict) -> GuardianSystem:
    """Create Guardian system from configuration."""
    return GuardianSystem(raw_config)


def create_guardian_pipeline(raw_config: Dict) -> GuardianPipeline:
    """Create Guardian pipeline from configuration."""
    return GuardianPipeline(raw_config)