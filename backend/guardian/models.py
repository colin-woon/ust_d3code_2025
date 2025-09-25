"""
Pydantic models for structured LLM responses in QuantumBaes Guardian system.
These models ensure reliable, validated output from Gemini 2.5 Flash.
"""

from enum import Enum
from typing import List, Optional, Union
from pydantic import BaseModel, Field, ConfigDict


class PatternSeverity(str, Enum):
    """Severity levels for detected scam patterns."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PatternType(str, Enum):
    """Common scam pattern categories."""
    URGENCY_PRESSURE = "Urgency & Pressure Tactics"
    FINANCIAL_REQUEST = "Suspicious Financial Request"
    AUTHORITY_IMPERSONATION = "Authority Impersonation"
    TECHNICAL_MANIPULATION = "Technical Manipulation"
    INFORMATION_HARVESTING = "Information Harvesting"
    THREATS_INTIMIDATION = "Threats & Intimidation"
    TOO_GOOD_TO_BE_TRUE = "Too Good to be True Offer"
    ISOLATION_SECRECY = "Isolation & Secrecy"
    EMOTIONAL_MANIPULATION = "Emotional Manipulation"
    IDENTITY_THEFT = "Identity Theft Attempt"
    ROMANCE_SCAM = "Romance Scam"
    INVESTMENT_FRAUD = "Investment Fraud"
    TECH_SUPPORT_SCAM = "Tech Support Scam"
    PHONE_VERIFICATION = "Phone Verification Scam"
    OTHER = "Other Suspicious Pattern"


class ScamPattern(BaseModel):
    """Individual scam pattern detected in the conversation."""
    
    type: Union[PatternType, str] = Field(
        description="Category of suspicious pattern detected"
    )
    evidence: str = Field(
        description="Exact quote or evidence from transcript",
        min_length=1
    )
    severity: PatternSeverity = Field(
        description="Severity level of the pattern"
    )
    explanation: str = Field(
        description="Explanation of why this pattern is suspicious",
        min_length=1
    )
    confidence: float = Field(
        description="Confidence in this specific pattern detection",
        ge=0.0,
        le=1.0
    )
    
    model_config = ConfigDict(
        title="Scam Pattern",
        use_enum_values=True
    )


class ScamAnalysisResult(BaseModel):
    """Complete structured result from scam analysis."""
    
    risk_score: float = Field(
        description="Overall risk score from 0.0 (no risk) to 1.0 (high risk)",
        ge=0.0,
        le=1.0
    )
    confidence: float = Field(
        description="Confidence in the analysis from 0.0 (low) to 1.0 (high)",
        ge=0.0,
        le=1.0
    )
    patterns: List[ScamPattern] = Field(
        description="List of suspicious patterns detected in the transcript",
        default_factory=list
    )
    reasoning: str = Field(
        description="Step-by-step analysis reasoning and summary",
        min_length=10
    )
    red_flags: List[str] = Field(
        description="List of key concerns and red flags identified",
        default_factory=list
    )
    legitimacy_indicators: List[str] = Field(
        description="List of legitimate elements that suggest the conversation is not a scam",
        default_factory=list
    )
    processing_time: float = Field(
        description="Time taken for analysis in seconds",
        ge=0.0,
        default=0.0
    )
    
    model_config = ConfigDict(
        title="Scam Analysis Result",
        json_schema_extra={
            "examples": [
                {
                    "risk_score": 0.85,
                    "confidence": 0.92,
                    "patterns": [
                        {
                            "type": "Urgency & Pressure Tactics",
                            "evidence": "You need to act immediately or your account will be closed",
                            "severity": "high",
                            "explanation": "Creates artificial urgency to prevent rational thinking",
                            "confidence": 0.95
                        }
                    ],
                    "reasoning": "The conversation exhibits multiple high-risk indicators including urgent language, authority impersonation, and unusual payment requests",
                    "red_flags": ["Immediate action required", "Unusual payment method", "Authority impersonation"],
                    "legitimacy_indicators": [],
                    "processing_time": 2.5
                }
            ]
        }
    )


class RiskLevel(str, Enum):
    """Risk assessment levels."""
    VERY_LOW = "very_low"
    LOW = "low" 
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ModelType(str, Enum):
    """Types of models in the ensemble."""
    OLLAMA = "ollama"
    GEMINI = "gemini"


class ModelSpecialization(str, Enum):
    """Model specialization areas."""
    GENERAL = "general"
    REASONING = "reasoning"
    COMPLEX = "complex"


class ModelResult(BaseModel):
    """Result from a single model analysis."""
    
    model_name: str = Field(description="Name of the model used")
    model_type: ModelType = Field(description="Type of model (ollama/gemini)")
    risk_score: float = Field(description="Risk score from this model", ge=0.0, le=1.0)
    confidence: float = Field(description="Confidence from this model", ge=0.0, le=1.0)
    patterns: List[ScamPattern] = Field(description="Patterns detected by this model")
    processing_time: float = Field(description="Time taken for analysis in seconds", ge=0.0)
    specialization: ModelSpecialization = Field(description="Model's specialization area")
    error: Optional[str] = Field(description="Error message if analysis failed", default=None)
    
    model_config = ConfigDict(use_enum_values=True)


class EnsembleAnalysisResult(BaseModel):
    """Final result from ensemble analysis combining multiple models."""
    
    risk_score: float = Field(
        description="Final weighted risk score",
        ge=0.0,
        le=1.0
    )
    confidence: float = Field(
        description="Overall confidence in the analysis",
        ge=0.0,
        le=1.0
    )
    uncertainty: float = Field(
        description="Uncertainty/disagreement between models",
        ge=0.0,
        le=1.0
    )
    risk_level: RiskLevel = Field(
        description="Categorical risk assessment"
    )
    patterns: List[ScamPattern] = Field(
        description="Consolidated patterns from all models"
    )
    reasoning: str = Field(
        description="Final ensemble reasoning"
    )
    red_flags: List[str] = Field(
        description="Consolidated red flags"
    )
    legitimacy_indicators: List[str] = Field(
        description="Consolidated legitimacy indicators"
    )
    consensus_score: float = Field(
        description="Agreement level between models",
        ge=0.0,
        le=1.0
    )
    decision_rationale: str = Field(
        description="Explanation of ensemble decision process"
    )
    models_used: List[str] = Field(
        description="Names of models that contributed to analysis"
    )
    model_details: List[ModelResult] = Field(
        description="Detailed results from each model"
    )
    processing_time: float = Field(
        description="Total processing time in seconds",
        ge=0.0
    )
    
    model_config = ConfigDict(
        title="Ensemble Analysis Result",
        use_enum_values=True
    )


class TrustMetrics(BaseModel):
    """Comprehensive trust assessment metrics."""
    
    trust_score: float = Field(
        description="Overall trust score (0-1, higher is more trustworthy)",
        ge=0.0,
        le=1.0
    )
    confidence: float = Field(
        description="Confidence in trust assessment",
        ge=0.0,
        le=1.0
    )
    uncertainty: float = Field(
        description="Uncertainty in assessment",
        ge=0.0,
        le=1.0
    )
    risk_level: RiskLevel = Field(
        description="Categorical risk level"
    )
    voice_component: float = Field(
        description="Voice authentication contribution to trust score",
        ge=0.0,
        le=1.0
    )
    content_component: float = Field(
        description="Content analysis contribution to trust score",
        ge=0.0,
        le=1.0
    )
    voice_auth_score: float = Field(
        description="Voice authentication score",
        ge=0.0,
        le=1.0
    )
    content_risk_score: float = Field(
        description="Content risk score",
        ge=0.0,
        le=1.0
    )
    explanation: str = Field(
        description="Human-readable explanation of trust assessment"
    )
    
    model_config = ConfigDict(
        title="Trust Metrics",
        use_enum_values=True
    )


# Export all models for easy importing
__all__ = [
    "PatternSeverity",
    "PatternType", 
    "ScamPattern",
    "ScamAnalysisResult",
    "RiskLevel",
    "ModelType",
    "ModelSpecialization",
    "ModelResult",
    "EnsembleAnalysisResult",
    "TrustMetrics"
]

