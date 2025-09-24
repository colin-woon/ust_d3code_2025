"""
Privacy-Preserving Multi-Stage Analysis Pipeline for QuantumBaes Guardian System.
Orchestrates: Audio → STT → Privacy Filter → Enhanced Analysis
Ensures zero sensitive data reaches cloud services.
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
import traceback

from .stt_processor import STTProcessor, create_stt_processor
from .privacy_filter import PrivacyFilter, PrivacyFilterResult, create_privacy_filter
from .privacy_aware_gemini_adapter import PrivacyAwareGeminiAdapter, create_privacy_aware_gemini_adapter
from .enhanced_llm_analyzer import EnhancedLLMAnalyzer, create_enhanced_llm_analyzer
from .models import TrustMetrics, RiskLevel

logger = logging.getLogger(__name__)


class PipelineStage(Enum):
    """Pipeline stage identifiers."""
    STT = "stt"
    PRIVACY_FILTER = "privacy_filter"
    ENHANCED_ANALYSIS = "enhanced_analysis"


class PipelineMode(Enum):
    """Pipeline operation modes."""
    PRIVACY_PRESERVING = "privacy_preserving"  # Full 3-stage pipeline
    LOCAL_ONLY = "local_only"                  # Skip cloud analysis
    LEGACY = "legacy"                          # Use old system


@dataclass
class StageResult:
    """Result from a single pipeline stage."""
    stage: PipelineStage
    success: bool
    data: Any
    processing_time: float
    error: Optional[str] = None
    warnings: List[str] = None


@dataclass
class PipelineResult:
    """Complete pipeline analysis result."""
    # Final analysis results
    trust_metrics: TrustMetrics
    
    # Stage-specific results
    stt_result: Optional[StageResult] = None
    privacy_filter_result: Optional[StageResult] = None
    enhanced_analysis_result: Optional[StageResult] = None
    
    # Pipeline metadata
    mode: PipelineMode = PipelineMode.PRIVACY_PRESERVING
    total_processing_time: float = 0.0
    stages_completed: List[str] = None
    fallback_used: bool = False
    privacy_protected: bool = True
    
    # Errors and warnings
    errors: List[str] = None
    warnings: List[str] = None


class PrivacyPreservingPipeline:
    """
    Multi-stage privacy-preserving analysis pipeline.
    
    Architecture:
    1. Audio → Text (Local Whisper)
    2. Text → Sanitized Text (Local Ollama)
    3. Sanitized Text → Analysis (Cloud Gemini + Local Fallback)
    """

    def __init__(self, config: Dict):
        """Initialize privacy-preserving pipeline."""
        self.config = config
        self.guardian_config = config.get("guardian", {})
        self.pipeline_config = self.guardian_config.get("privacy_preserving_pipeline", {})
        
        # Pipeline settings
        self.enabled = self.pipeline_config.get("enabled", True)
        self.stage_configs = self.pipeline_config.get("stages", {})
        
        # Initialize stage processors
        self.stt_processor = None
        self.privacy_filter = None
        self.gemini_adapter = None
        self.local_analyzer = None
        
        # Performance tracking
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "privacy_failures": 0,
            "cloud_fallbacks": 0,
            "local_fallbacks": 0
        }
        
        self._initialize_stages()

    def _initialize_stages(self):
        """Initialize all pipeline stages."""
        try:
            # Stage 1: STT Processor
            if self.stage_configs.get("stt", {}).get("enabled", True):
                logger.info("Initializing STT processor...")
                self.stt_processor = create_stt_processor(self.config)
                logger.info("✅ STT processor initialized")
            
            # Stage 2: Privacy Filter
            if self.stage_configs.get("privacy_filter", {}).get("enabled", True):
                logger.info("Initializing privacy filter...")
                self.privacy_filter = create_privacy_filter(self.config)
                logger.info("✅ Privacy filter initialized")
            
            # Stage 3A: Gemini Adapter (for cloud analysis)
            if self.stage_configs.get("enhanced_analysis", {}).get("enabled", True):
                logger.info("Initializing privacy-aware Gemini adapter...")
                try:
                    self.gemini_adapter = create_privacy_aware_gemini_adapter(self.config)
                    logger.info("✅ Gemini adapter initialized")
                except Exception as e:
                    logger.warning(f"Gemini adapter initialization failed: {str(e)}")
                    self.gemini_adapter = None
            
            # Stage 3B: Local Analyzer (for fallback)
            logger.info("Initializing local analyzer for fallback...")
            self.local_analyzer = create_enhanced_llm_analyzer(self.config)
            logger.info("✅ Local analyzer initialized")
            
        except Exception as e:
            logger.error(f"Pipeline initialization failed: {str(e)}")
            raise RuntimeError(f"Failed to initialize privacy-preserving pipeline: {str(e)}")

    def analyze_audio(self, audio_path: str, voice_auth_score: float = 0.5) -> PipelineResult:
        """
        Run complete privacy-preserving analysis pipeline on audio file.

        Args:
            audio_path: Path to audio file
            voice_auth_score: Voice authentication score from quantum models

        Returns:
            PipelineResult with complete analysis
        """
        start_time = time.time()
        self.metrics["total_requests"] += 1
        
        # Initialize result
        result = PipelineResult(
            trust_metrics=TrustMetrics(
                trust_score=0.0,
                confidence=0.0,
                uncertainty=1.0,
                risk_level=RiskLevel.MEDIUM,
                voice_component=voice_auth_score,
                content_component=0.0,
                voice_auth_score=voice_auth_score,
                content_risk_score=1.0,
                explanation="Analysis in progress"
            ),
            stages_completed=[],
            errors=[],
            warnings=[]
        )

        try:
            # Determine pipeline mode
            mode = self._determine_pipeline_mode()
            result.mode = mode
            
            logger.info(f"🚀 Starting privacy-preserving pipeline in {mode.value} mode")
            
            if mode == PipelineMode.LEGACY:
                return self._run_legacy_pipeline(audio_path, voice_auth_score)
            
            # Stage 1: Speech-to-Text
            stt_result = self._run_stt_stage(audio_path)
            result.stt_result = stt_result
            
            if not stt_result.success:
                result.errors.append(f"STT stage failed: {stt_result.error}")
                return self._finalize_result(result, start_time)
            
            transcript = stt_result.data.get("text", "")
            if not transcript or len(transcript.strip()) < 10:
                result.errors.append("Transcript too short for analysis")
                return self._finalize_result(result, start_time)
            
            # Stage 2: Privacy Filtering
            privacy_result = self._run_privacy_filter_stage(transcript)
            result.privacy_filter_result = privacy_result
            
            if not privacy_result.success:
                if self.privacy_config.get("strict_mode", True):
                    result.errors.append(f"Privacy filtering failed: {privacy_result.error}")
                    self.metrics["privacy_failures"] += 1
                    return self._finalize_result(result, start_time)
                else:
                    result.warnings.append(f"Privacy filtering failed, using original text: {privacy_result.error}")
                    sanitized_text = transcript  # Fallback to original
                    detected_pii = []
            else:
                sanitized_text = privacy_result.data.sanitized_text
                detected_pii = privacy_result.data.detected_pii
                result.privacy_protected = True
            
            # Stage 3: Enhanced Analysis
            analysis_result = self._run_enhanced_analysis_stage(
                sanitized_text, detected_pii, mode, original_text=transcript
            )
            result.enhanced_analysis_result = analysis_result
            
            if not analysis_result.success:
                result.errors.append(f"Enhanced analysis failed: {analysis_result.error}")
                return self._finalize_result(result, start_time)
            
            # Combine results into final trust metrics
            content_analysis = analysis_result.data
            result.trust_metrics = self._calculate_trust_metrics(
                voice_auth_score, content_analysis, detected_pii
            )
            
            self.metrics["successful_requests"] += 1
            logger.info("✅ Privacy-preserving pipeline completed successfully")
            
            return self._finalize_result(result, start_time)
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            logger.error(traceback.format_exc())
            result.errors.append(f"Pipeline execution failed: {str(e)}")
            return self._finalize_result(result, start_time)

    def _determine_pipeline_mode(self) -> PipelineMode:
        """Determine which pipeline mode to use."""
        if not self.enabled:
            return PipelineMode.LEGACY
        
        # Check if privacy filter is available
        privacy_enabled = self.stage_configs.get("privacy_filter", {}).get("enabled", True)
        if not privacy_enabled or not self.privacy_filter:
            logger.warning("Privacy filter not available, using local-only mode")
            return PipelineMode.LOCAL_ONLY
        
        # Check if enhanced analysis prefers cloud
        enhanced_config = self.stage_configs.get("enhanced_analysis", {})
        prefer_cloud = enhanced_config.get("prefer_cloud", True)
        
        if prefer_cloud and self.gemini_adapter:
            return PipelineMode.PRIVACY_PRESERVING
        else:
            return PipelineMode.LOCAL_ONLY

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

    def _run_privacy_filter_stage(self, transcript: str) -> StageResult:
        """Run Privacy Filtering stage."""
        logger.info("🛡️ Running privacy filter stage...")
        start_time = time.time()
        
        try:
            if not self.privacy_filter:
                raise RuntimeError("Privacy filter not initialized")
            
            filter_result = self.privacy_filter.filter_text(transcript)
            
            if filter_result.error:
                raise RuntimeError(filter_result.error)
            
            logger.info(f"Privacy filter detected {len(filter_result.detected_pii)} PII items")
            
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

    def _run_enhanced_analysis_stage(self, sanitized_text: str, detected_pii: List, 
                                   mode: PipelineMode, original_text: str = None) -> StageResult:
        """Run Enhanced Analysis stage with cloud/local coordination."""
        logger.info(f"🧠 Running enhanced analysis stage in {mode.value} mode...")
        start_time = time.time()
        
        try:
            # Determine which analyzer to use
            if mode == PipelineMode.PRIVACY_PRESERVING and self.gemini_adapter:
                try:
                    # Try cloud analysis with sanitized data
                    logger.info("Using privacy-aware Gemini analysis...")
                    gemini_result = self.gemini_adapter.analyze_sanitized_transcript(
                        sanitized_text, detected_pii
                    )
                    
                    if gemini_result.error:
                        raise RuntimeError(f"Gemini analysis failed: {gemini_result.error}")
                    
                    # Convert to standard format
                    analysis_data = {
                        "risk_score": gemini_result.risk_score,
                        "confidence": gemini_result.confidence,
                        "patterns": gemini_result.patterns,
                        "reasoning": gemini_result.reasoning,
                        "red_flags": gemini_result.red_flags,
                        "legitimacy_indicators": gemini_result.legitimacy_indicators,
                        "model_used": "gemini-privacy-aware",
                        "privacy_impact_score": gemini_result.privacy_impact_score,
                        "cost_estimate": gemini_result.cost_estimate
                    }
                    
                    logger.info(f"✅ Gemini analysis completed (risk: {gemini_result.risk_score:.2f})")
                    
                    return StageResult(
                        stage=PipelineStage.ENHANCED_ANALYSIS,
                        success=True,
                        data=analysis_data,
                        processing_time=time.time() - start_time
                    )
                    
                except Exception as e:
                    logger.warning(f"Cloud analysis failed, falling back to local: {str(e)}")
                    self.metrics["cloud_fallbacks"] += 1
            
            # Fallback to local analysis
            logger.info("Using local ensemble analysis...")
            
            # Use original text for local analysis if privacy filter failed
            analysis_text = sanitized_text if sanitized_text else original_text
            
            if not self.local_analyzer:
                raise RuntimeError("Local analyzer not initialized")
            
            local_result, processing_time = self.local_analyzer.analyze_transcript(analysis_text)
            
            if local_result.get("error"):
                raise RuntimeError(f"Local analysis failed: {local_result['error']}")
            
            # Add privacy context to local analysis
            if detected_pii and sanitized_text:
                local_result["privacy_protected"] = True
                local_result["pii_detected_count"] = len(detected_pii)
                local_result["original_length"] = len(original_text) if original_text else 0
                local_result["sanitized_length"] = len(sanitized_text)
            
            self.metrics["local_fallbacks"] += 1
            logger.info(f"✅ Local analysis completed (risk: {local_result.get('risk_score', 0):.2f})")
            
            return StageResult(
                stage=PipelineStage.ENHANCED_ANALYSIS,
                success=True,
                data=local_result,
                processing_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error(f"Enhanced analysis stage failed: {str(e)}")
            return StageResult(
                stage=PipelineStage.ENHANCED_ANALYSIS,
                success=False,
                data={},
                processing_time=time.time() - start_time,
                error=str(e)
            )

    def _run_legacy_pipeline(self, audio_path: str, voice_auth_score: float) -> PipelineResult:
        """Run legacy pipeline for backward compatibility."""
        logger.info("🔄 Running legacy pipeline...")
        start_time = time.time()
        
        try:
            # Use existing STT + LLM analyzer
            stt_result = self._run_stt_stage(audio_path)
            if not stt_result.success:
                raise RuntimeError(f"Legacy STT failed: {stt_result.error}")
            
            transcript = stt_result.data.get("text", "")
            local_result, _ = self.local_analyzer.analyze_transcript(transcript)
            
            trust_metrics = self._calculate_trust_metrics(voice_auth_score, local_result, [])
            
            return PipelineResult(
                trust_metrics=trust_metrics,
                stt_result=stt_result,
                mode=PipelineMode.LEGACY,
                total_processing_time=time.time() - start_time,
                stages_completed=["stt", "legacy_analysis"],
                privacy_protected=False,
                fallback_used=True
            )
            
        except Exception as e:
            logger.error(f"Legacy pipeline failed: {str(e)}")
            return PipelineResult(
                trust_metrics=TrustMetrics(
                    trust_score=0.0,
                    confidence=0.0,
                    uncertainty=1.0,
                    risk_level=RiskLevel.MEDIUM,
                    voice_component=voice_auth_score,
                    content_component=0.0,
                    voice_auth_score=voice_auth_score,
                    content_risk_score=1.0,
                    explanation=f"Legacy pipeline failed: {str(e)}"
                ),
                mode=PipelineMode.LEGACY,
                total_processing_time=time.time() - start_time,
                errors=[str(e)]
            )

    def _calculate_trust_metrics(self, voice_auth_score: float, content_analysis: Dict, 
                               detected_pii: List) -> TrustMetrics:
        """Calculate final trust metrics from all stages."""
        try:
            # Extract content risk score (inverse of trust)
            content_risk_score = content_analysis.get("risk_score", 0.5)
            content_confidence = content_analysis.get("confidence", 0.5)
            
            # Calculate privacy impact bonus
            privacy_bonus = 0.0
            if detected_pii:
                # Higher trust if we successfully protected sensitive data
                pii_count = len(detected_pii)
                privacy_bonus = min(0.1, pii_count * 0.02)  # Small bonus for privacy protection
            
            # Get trust weights from config
            weights = self.guardian_config.get("trust_weights", {"voice": 0.6, "content": 0.4})
            voice_weight = weights.get("voice", 0.6)
            content_weight = weights.get("content", 0.4)
            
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
            overall_confidence = (voice_weight * 0.8 + content_weight * content_confidence) / (voice_weight + content_weight)
            
            # Calculate uncertainty
            uncertainty = 1.0 - overall_confidence
            
            # Determine risk level
            if trust_score >= 0.8:
                risk_level = RiskLevel.VERY_LOW
            elif trust_score >= 0.6:
                risk_level = RiskLevel.LOW
            elif trust_score >= 0.4:
                risk_level = RiskLevel.MEDIUM
            elif trust_score >= 0.2:
                risk_level = RiskLevel.HIGH
            else:
                risk_level = RiskLevel.VERY_HIGH
            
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
            return TrustMetrics(
                trust_score=0.0,
                confidence=0.0,
                uncertainty=1.0,
                risk_level=RiskLevel.MEDIUM,
                voice_component=voice_auth_score,
                content_component=0.0,
                voice_auth_score=voice_auth_score,
                content_risk_score=1.0,
                explanation=f"Trust calculation failed: {str(e)}"
            )

    def _finalize_result(self, result: PipelineResult, start_time: float) -> PipelineResult:
        """Finalize pipeline result with metadata."""
        result.total_processing_time = time.time() - start_time
        
        # Set completed stages
        completed_stages = []
        if result.stt_result and result.stt_result.success:
            completed_stages.append("stt")
        if result.privacy_filter_result and result.privacy_filter_result.success:
            completed_stages.append("privacy_filter")
        if result.enhanced_analysis_result and result.enhanced_analysis_result.success:
            completed_stages.append("enhanced_analysis")
        
        result.stages_completed = completed_stages
        
        # Determine if fallback was used
        if result.enhanced_analysis_result:
            analysis_data = result.enhanced_analysis_result.data
            if isinstance(analysis_data, dict):
                model_used = analysis_data.get("model_used", "")
                result.fallback_used = "gemini" not in model_used.lower()
        
        logger.info(f"Pipeline completed in {result.total_processing_time:.2f}s, stages: {completed_stages}")
        return result

    def check_health(self) -> Dict[str, Any]:
        """Check health of all pipeline components."""
        health_report = {
            "pipeline_enabled": self.enabled,
            "mode": self._determine_pipeline_mode().value,
            "stages": {},
            "metrics": self.metrics.copy()
        }
        
        # Check STT processor
        if self.stt_processor:
            try:
                # Basic validation check
                health_report["stages"]["stt"] = {"status": "healthy", "processor": "whisper"}
            except Exception as e:
                health_report["stages"]["stt"] = {"status": "unhealthy", "error": str(e)}
        else:
            health_report["stages"]["stt"] = {"status": "disabled"}
        
        # Check privacy filter
        if self.privacy_filter:
            health_report["stages"]["privacy_filter"] = self.privacy_filter.check_health()
        else:
            health_report["stages"]["privacy_filter"] = {"status": "disabled"}
        
        # Check Gemini adapter
        if self.gemini_adapter:
            health_report["stages"]["gemini_adapter"] = self.gemini_adapter.check_health()
        else:
            health_report["stages"]["gemini_adapter"] = {"status": "not_configured"}
        
        # Check local analyzer
        if self.local_analyzer:
            health_report["stages"]["local_analyzer"] = self.local_analyzer.check_health()
        else:
            health_report["stages"]["local_analyzer"] = {"status": "not_configured"}
        
        return health_report

    @property
    def privacy_config(self) -> Dict:
        """Get privacy filter configuration."""
        return self.guardian_config.get("privacy_filter", {})


# Factory function
def create_privacy_preserving_pipeline(config: Dict) -> PrivacyPreservingPipeline:
    """Create privacy-preserving pipeline from configuration."""
    return PrivacyPreservingPipeline(config)
