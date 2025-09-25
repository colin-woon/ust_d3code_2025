"""
QuantumBaes Guardian System - Refactored Privacy-Preserving Architecture.
Clean OOP design with proper separation of concerns and Factory patterns.
"""

# Core system components
from .pipeline import GuardianSystem, GuardianPipeline, create_guardian_system, create_guardian_pipeline
from .analyzer import EnsembleAnalyzer, create_ensemble_analyzer, AnalysisStrategy
from .config_manager import ConfigManager, create_config_manager

# LLM Providers
from .providers import LLMProvider, ProviderFactory, ProviderType, ProviderStatus, ProviderHealth
from .providers.ollama_provider import OllamaProvider
from .providers.gemini_provider import GeminiProvider

# Data models (Pydantic)
from .models import (
    ScamAnalysisResult, ScamPattern, PatternSeverity, PatternType,
    ModelResult, ModelType, ModelSpecialization, EnsembleAnalysisResult,
    RiskLevel, TrustMetrics
)

# Pipeline components (keep existing ones that work)
from .stt_processor import STTProcessor, create_stt_processor
from .privacy_filter import PrivacyFilter, PrivacyFilterResult, create_privacy_filter

# Performance monitoring
from .monitor import (
    PerformanceMonitor, AnalysisMetrics, SystemMetrics,
    get_performance_monitor, record_analysis_metrics, create_analysis_metrics
)

# Backward compatibility functions
def create_guardian_components(config: dict):
    """
    Create Guardian system components with new architecture.
    Replaces the old create_guardian_system function.
    """
    guardian_system = create_guardian_system(config)

    return {
        "system": guardian_system,
        "pipeline": guardian_system.pipeline,
        "analyzer": guardian_system.pipeline.analyzer,
        "stt_processor": guardian_system.pipeline.stt_processor,
        "privacy_filter": guardian_system.pipeline.privacy_filter,
        "performance_monitor": get_performance_monitor(),
        "enhanced": True,  # Always enhanced now
        "analyzer_type": "ensemble"
    }


# Legacy compatibility - maps old function names to new ones
create_llm_analyzer = lambda config: create_guardian_system(config).pipeline.analyzer
create_trust_calculator = lambda config: None  # Trust calculation is now integrated into pipeline
create_enhanced_llm_analyzer = create_llm_analyzer
create_enhanced_trust_calculator = create_trust_calculator


# Main factory function (new interface)
def create_guardian_system_v2(config: dict) -> GuardianSystem:
    """
    Create Guardian system with new architecture.
    This is the recommended way to initialize the system.
    """
    return create_guardian_system(config)


# Health check function
def check_guardian_health(config: dict) -> dict:
    """Quick health check without initializing full system."""
    try:
        config_manager = create_config_manager(config)
        validation_issues = config_manager.validate_config()

        return {
            "status": "healthy" if not validation_issues else "configuration_issues",
            "configuration": config_manager.get_debug_info(),
            "validation_issues": validation_issues
        }
    except Exception as e:
        return {
            "status": "critical",
            "error": str(e),
            "configuration": {},
            "validation_issues": [str(e)]
        }


__all__ = [
    # Main system components
    "GuardianSystem",
    "GuardianPipeline",
    "EnsembleAnalyzer",
    "ConfigManager",
    "create_guardian_system",
    "create_guardian_system_v2",
    "create_guardian_components",

    # LLM Providers
    "LLMProvider",
    "ProviderFactory",
    "ProviderType",
    "OllamaProvider",
    "GeminiProvider",

    # Data models
    "ScamAnalysisResult",
    "ScamPattern",
    "PatternSeverity",
    "PatternType",
    "ModelResult",
    "ModelType",
    "TrustMetrics",
    "RiskLevel",

    # Pipeline components
    "STTProcessor",
    "PrivacyFilter",
    "create_stt_processor",
    "create_privacy_filter",

    # Performance monitoring
    "PerformanceMonitor",
    "AnalysisMetrics",
    "get_performance_monitor",
    "record_analysis_metrics",

    # Utility functions
    "check_guardian_health",
    "AnalysisStrategy",

    # Legacy compatibility
    "create_llm_analyzer",
    "create_trust_calculator",
    "create_enhanced_llm_analyzer",
    "create_enhanced_trust_calculator"
]