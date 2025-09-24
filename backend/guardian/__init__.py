"""
Guardian module for conversational analysis and scam detection.
Enhanced with multi-model ensemble analysis and adaptive trust scoring.
"""

# Original components (for backward compatibility)
from .stt_processor import STTProcessor, create_stt_processor
from .llm_analyzer import LLMAnalyzer, create_llm_analyzer
from .trust_calculator import TrustCalculator, create_trust_calculator

# Enhanced components
from .enhanced_llm_analyzer import EnhancedLLMAnalyzer, create_enhanced_llm_analyzer
from .enhanced_trust_calculator import EnhancedTrustCalculator, create_enhanced_trust_calculator
from .performance_monitor import (
    PerformanceMonitor, get_performance_monitor, record_analysis_metrics,
    AnalysisMetrics
)

# Modern components with Pydantic models and structured output
from .modern_llm_analyzer import ModernEnhancedLLMAnalyzer, create_modern_enhanced_llm_analyzer
from .models import (
    ScamAnalysisResult, ScamPattern, PatternSeverity, PatternType,
    ModelResult, ModelType, ModelSpecialization, EnsembleAnalysisResult,
    RiskLevel, TrustMetrics
)

# Factory functions that choose between enhanced and legacy based on config
def create_guardian_system(config: dict):
    """
    Create Guardian system components based on configuration.

    Returns enhanced components if ensemble is enabled, otherwise legacy components.
    """
    guardian_config = config.get("guardian", {})
    ensemble_config = guardian_config.get("llm_ensemble", {})

    # Always use the same STT processor
    stt_processor = create_stt_processor(config)

    # Choose LLM analyzer based on ensemble configuration
    # Prefer modern analyzer with structured output support
    use_modern = config.get("guardian", {}).get("use_modern_analyzer", True)
    
    if ensemble_config.get("enabled", False):
        if use_modern:
            llm_analyzer = create_modern_enhanced_llm_analyzer(config)
            analyzer_type = "modern"
        else:
            llm_analyzer = create_enhanced_llm_analyzer(config)
            analyzer_type = "enhanced"
        trust_calculator = create_enhanced_trust_calculator(config)
        enhanced = True
    else:
        llm_analyzer = create_llm_analyzer(config)
        trust_calculator = create_trust_calculator(config)
        enhanced = False
        analyzer_type = "legacy"

    return {
        "stt_processor": stt_processor,
        "llm_analyzer": llm_analyzer,
        "trust_calculator": trust_calculator,
        "performance_monitor": get_performance_monitor(),
        "enhanced": enhanced,
        "analyzer_type": analyzer_type
    }

# Backward compatibility - use modern by default
def create_llm_analyzer_auto(config: dict):
    """Create LLM analyzer - modern preferred, enhanced fallback, legacy last resort."""
    guardian_config = config.get("guardian", {})
    ensemble_config = guardian_config.get("llm_ensemble", {})
    use_modern = guardian_config.get("use_modern_analyzer", True)

    if ensemble_config.get("enabled", True):  # Default to ensemble
        if use_modern:
            return create_modern_enhanced_llm_analyzer(config)
        else:
            return create_enhanced_llm_analyzer(config)
    else:
        return create_llm_analyzer(config)

def create_trust_calculator_auto(config: dict):
    """Create trust calculator - enhanced if available, otherwise legacy."""
    guardian_config = config.get("guardian", {})
    ensemble_config = guardian_config.get("llm_ensemble", {})

    if ensemble_config.get("enabled", True):  # Default to enhanced
        return create_enhanced_trust_calculator(config)
    else:
        return create_trust_calculator(config)

__all__ = [
    # Original components
    'STTProcessor',
    'LLMAnalyzer',
    'TrustCalculator',
    'create_stt_processor',
    'create_llm_analyzer',
    'create_trust_calculator',

    # Enhanced components
    'EnhancedLLMAnalyzer',
    'EnhancedTrustCalculator',
    'create_enhanced_llm_analyzer',
    'create_enhanced_trust_calculator',

    # Modern components with Pydantic models
    'ModernEnhancedLLMAnalyzer',
    'create_modern_enhanced_llm_analyzer',
    
    # Pydantic models
    'ScamAnalysisResult',
    'ScamPattern',
    'PatternSeverity',
    'PatternType',
    'ModelResult',
    'ModelType',
    'ModelSpecialization',
    'EnsembleAnalysisResult',
    'RiskLevel',
    'TrustMetrics',

    # Performance monitoring
    'PerformanceMonitor',
    'get_performance_monitor',
    'record_analysis_metrics',
    'AnalysisMetrics',

    # Convenience functions
    'create_guardian_system',
    'create_llm_analyzer_auto',
    'create_trust_calculator_auto'
]