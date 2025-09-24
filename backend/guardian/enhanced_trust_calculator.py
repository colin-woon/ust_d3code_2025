"""
Enhanced Trust Score Calculator with adaptive weighting and uncertainty quantification.
Supports dynamic weighting based on model confidence, consensus, and conversation complexity.
"""

import logging
import math
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level classifications with thresholds."""
    VERY_LOW = ("very_low", 0.0, 0.2)
    LOW = ("low", 0.2, 0.4)
    MEDIUM = ("medium", 0.4, 0.6)
    HIGH = ("high", 0.6, 0.8)
    VERY_HIGH = ("very_high", 0.8, 1.0)

    def __init__(self, name: str, min_score: float, max_score: float):
        self.display_name = name
        self.min_score = min_score
        self.max_score = max_score

    @classmethod
    def from_score(cls, score: float) -> 'RiskLevel':
        """Get risk level from trust score."""
        for level in cls:
            if level.min_score <= score < level.max_score:
                return level
        return cls.VERY_HIGH if score >= 0.8 else cls.VERY_LOW


@dataclass
class TrustMetrics:
    """Comprehensive trust metrics."""
    trust_score: float
    confidence: float
    uncertainty: float
    risk_level: RiskLevel
    voice_component: float
    content_component: float
    voice_auth_score: float
    content_risk_score: float
    adaptive_weights: Dict[str, float]
    consensus_factor: float
    complexity_factor: float
    explanation: str
    detailed_breakdown: Dict[str, any]


class EnhancedTrustCalculator:
    """Enhanced trust calculator with adaptive weighting and uncertainty handling."""

    def __init__(self, config: Dict):
        """Initialize enhanced trust calculator."""
        self.config = config
        guardian_config = config.get("guardian", {})
        trust_config = guardian_config.get("trust_weights", {})

        # Base weights (can be adapted dynamically)
        self.base_voice_weight = trust_config.get("voice", 0.6)
        self.base_content_weight = trust_config.get("content", 0.4)

        # Adaptive weighting parameters
        self.confidence_sensitivity = trust_config.get("confidence_sensitivity", 0.3)
        self.consensus_weight = trust_config.get("consensus_weight", 0.2)
        self.complexity_adjustment = trust_config.get("complexity_adjustment", 0.15)

        # Risk thresholds (can be dynamic)
        self.risk_thresholds = {
            "very_low": trust_config.get("very_low_threshold", 0.2),
            "low": trust_config.get("low_threshold", 0.4),
            "medium": trust_config.get("medium_threshold", 0.6),
            "high": trust_config.get("high_threshold", 0.8)
        }

        # Uncertainty handling
        self.uncertainty_penalty = trust_config.get("uncertainty_penalty", 0.1)
        self.min_confidence_threshold = trust_config.get("min_confidence_threshold", 0.3)

        logger.info(f"Enhanced trust calculator initialized with adaptive weighting")

    def calculate_trust_score(self,
                            voice_auth_score: Optional[float] = None,
                            content_risk_score: Optional[float] = None,
                            confidence: Optional[float] = None,
                            uncertainty: Optional[float] = None,
                            consensus_score: Optional[float] = None,
                            patterns: Optional[List[Dict]] = None,
                            transcript_length: Optional[int] = None) -> TrustMetrics:
        """
        Calculate enhanced trust score with adaptive weighting.

        Args:
            voice_auth_score: Voice authentication score (0-1, higher = more authentic)
            content_risk_score: Content risk score (0-1, higher = more risky)
            confidence: Model confidence in the analysis (0-1)
            uncertainty: Model uncertainty/disagreement (0-1)
            consensus_score: Agreement between multiple models (0-1)
            patterns: Detected scam patterns for complexity analysis
            transcript_length: Length of transcript for complexity estimation

        Returns:
            TrustMetrics object with comprehensive trust assessment
        """
        # Handle missing scores with intelligent defaults
        voice_auth_score, content_risk_score = self._handle_missing_scores(
            voice_auth_score, content_risk_score, confidence
        )

        # Set defaults for enhanced metrics
        confidence = confidence if confidence is not None else 0.5
        uncertainty = uncertainty if uncertainty is not None else 0.0
        consensus_score = consensus_score if consensus_score is not None else 1.0

        # Calculate adaptive weights
        adaptive_weights = self._calculate_adaptive_weights(
            voice_auth_score=voice_auth_score,
            content_risk_score=content_risk_score,
            confidence=confidence,
            uncertainty=uncertainty,
            consensus_score=consensus_score,
            patterns=patterns,
            transcript_length=transcript_length
        )

        # Calculate weighted components
        voice_component = adaptive_weights["voice"] * voice_auth_score
        content_component = adaptive_weights["content"] * (1 - content_risk_score)

        # Base trust score
        base_trust_score = voice_component + content_component

        # Apply uncertainty penalty
        uncertainty_penalty = uncertainty * self.uncertainty_penalty
        adjusted_trust_score = base_trust_score * (1 - uncertainty_penalty)

        # Apply consensus bonus/penalty
        consensus_factor = self._calculate_consensus_factor(consensus_score, confidence)
        final_trust_score = adjusted_trust_score * consensus_factor

        # Ensure score is in valid range
        final_trust_score = max(0.0, min(1.0, final_trust_score))

        # Determine risk level
        risk_level = RiskLevel.from_score(1.0 - final_trust_score)  # Invert for risk

        # Calculate final confidence (adjusted by uncertainty)
        final_confidence = confidence * (1 - uncertainty * 0.5)

        # Generate explanation
        explanation = self._generate_enhanced_explanation(
            final_trust_score, risk_level, voice_auth_score, content_risk_score,
            confidence, uncertainty, consensus_score, adaptive_weights, patterns
        )

        # Create detailed breakdown
        detailed_breakdown = {
            "base_trust_score": round(base_trust_score, 3),
            "uncertainty_penalty": round(uncertainty_penalty, 3),
            "consensus_factor": round(consensus_factor, 3),
            "pattern_count": len(patterns) if patterns else 0,
            "high_severity_patterns": len([p for p in (patterns or []) if p.get("severity") == "high"]),
            "transcript_complexity": self._assess_transcript_complexity(patterns, transcript_length),
            "model_agreement": "high" if consensus_score > 0.8 else "medium" if consensus_score > 0.6 else "low"
        }

        return TrustMetrics(
            trust_score=round(final_trust_score, 3),
            confidence=round(final_confidence, 3),
            uncertainty=round(uncertainty, 3),
            risk_level=risk_level,
            voice_component=round(voice_component, 3),
            content_component=round(content_component, 3),
            voice_auth_score=round(voice_auth_score, 3),
            content_risk_score=round(content_risk_score, 3),
            adaptive_weights=adaptive_weights,
            consensus_factor=round(consensus_factor, 3),
            complexity_factor=detailed_breakdown["transcript_complexity"],
            explanation=explanation,
            detailed_breakdown=detailed_breakdown
        )

    def _handle_missing_scores(self, voice_auth_score: Optional[float],
                             content_risk_score: Optional[float],
                             confidence: Optional[float]) -> Tuple[float, float]:
        """Handle missing scores with intelligent defaults."""
        if voice_auth_score is None and content_risk_score is None:
            logger.warning("Both voice and content scores missing, using neutral defaults")
            return 0.5, 0.5

        if voice_auth_score is None:
            # Estimate voice score based on content analysis confidence
            if confidence and confidence > 0.7:
                voice_auth_score = 0.6  # Assume moderate authenticity if high confidence
            else:
                voice_auth_score = 0.4  # More conservative if low confidence
            logger.warning(f"Voice auth score missing, estimated as {voice_auth_score}")

        if content_risk_score is None:
            # Estimate content risk based on voice authenticity
            if voice_auth_score > 0.7:
                content_risk_score = 0.3  # Lower risk if voice seems authentic
            else:
                content_risk_score = 0.6  # Higher risk if voice suspicious
            logger.warning(f"Content risk score missing, estimated as {content_risk_score}")

        return float(voice_auth_score), float(content_risk_score)

    def _calculate_adaptive_weights(self, **kwargs) -> Dict[str, float]:
        """Calculate adaptive weights based on context and confidence."""
        voice_auth_score = kwargs.get("voice_auth_score", 0.5)
        content_risk_score = kwargs.get("content_risk_score", 0.5)
        confidence = kwargs.get("confidence", 0.5)
        uncertainty = kwargs.get("uncertainty", 0.0)
        consensus_score = kwargs.get("consensus_score", 1.0)
        patterns = kwargs.get("patterns", []) or []
        transcript_length = kwargs.get("transcript_length", 0)

        # Start with base weights
        voice_weight = self.base_voice_weight
        content_weight = self.base_content_weight

        # Adjust based on confidence - if we're more confident in content analysis,
        # give it more weight
        if confidence > 0.7:
            content_adjustment = (confidence - 0.7) * self.confidence_sensitivity
            content_weight += content_adjustment
            voice_weight -= content_adjustment

        # Adjust based on uncertainty - if there's high uncertainty,
        # be more conservative and rely more on voice analysis
        if uncertainty > 0.3:
            uncertainty_adjustment = (uncertainty - 0.3) * 0.2
            voice_weight += uncertainty_adjustment
            content_weight -= uncertainty_adjustment

        # Adjust based on pattern complexity
        if patterns:
            high_severity_count = len([p for p in patterns if p.get("severity") == "high"])
            if high_severity_count > 2:
                # Many high-severity patterns - trust content analysis more
                content_weight += 0.1
                voice_weight -= 0.1

        # Adjust based on consensus
        if consensus_score < 0.5:
            # Low consensus - be more conservative, rely more on voice
            voice_weight += 0.1
            content_weight -= 0.1

        # Normalize weights to ensure they sum to 1
        total_weight = voice_weight + content_weight
        if total_weight > 0:
            voice_weight /= total_weight
            content_weight /= total_weight
        else:
            voice_weight = self.base_voice_weight
            content_weight = self.base_content_weight

        return {
            "voice": round(voice_weight, 3),
            "content": round(content_weight, 3)
        }

    def _calculate_consensus_factor(self, consensus_score: float, confidence: float) -> float:
        """Calculate factor to adjust trust based on model consensus."""
        if consensus_score > 0.8:
            # High consensus - boost confidence slightly
            return 1.0 + (consensus_score - 0.8) * 0.1
        elif consensus_score < 0.5:
            # Low consensus - apply penalty based on confidence
            penalty = (0.5 - consensus_score) * 0.2
            return 1.0 - penalty * (1 - confidence)  # Less penalty if we're confident
        else:
            # Medium consensus - neutral
            return 1.0

    def _assess_transcript_complexity(self, patterns: Optional[List[Dict]],
                                   transcript_length: Optional[int]) -> str:
        """Assess complexity of the conversation for context."""
        if not patterns:
            return "simple"

        # Count patterns by severity
        high_count = len([p for p in patterns if p.get("severity") == "high"])
        medium_count = len([p for p in patterns if p.get("severity") == "medium"])
        total_patterns = len(patterns)

        # Length factor
        length_factor = "short" if (transcript_length or 0) < 200 else "medium" if (transcript_length or 0) < 500 else "long"

        # Complexity assessment
        if high_count >= 3 or total_patterns >= 5:
            return "very_complex"
        elif high_count >= 2 or total_patterns >= 3:
            return "complex"
        elif medium_count >= 2 or total_patterns >= 2:
            return "moderate"
        else:
            return "simple"

    def _generate_enhanced_explanation(self, trust_score: float, risk_level: RiskLevel,
                                     voice_auth_score: float, content_risk_score: float,
                                     confidence: float, uncertainty: float,
                                     consensus_score: float, adaptive_weights: Dict[str, float],
                                     patterns: Optional[List[Dict]]) -> str:
        """Generate comprehensive explanation of trust assessment."""
        explanations = []

        # Overall risk assessment
        risk_icons = {
            "very_low": "✅",
            "low": "🟢",
            "medium": "🟡",
            "high": "🟠",
            "very_high": "🔴"
        }

        risk_messages = {
            "very_low": "VERY LOW RISK: This conversation appears highly legitimate.",
            "low": "LOW RISK: This conversation appears mostly legitimate with minimal concerns.",
            "medium": "MODERATE RISK: This conversation has some concerning elements that warrant caution.",
            "high": "HIGH RISK: This conversation shows significant warning signs of potential scam activity.",
            "very_high": "CRITICAL RISK: This conversation exhibits multiple strong indicators of scam activity."
        }

        icon = risk_icons.get(risk_level.display_name, "⚠️")
        message = risk_messages.get(risk_level.display_name, "Risk assessment unavailable")
        explanations.append(f"{icon} {message}")

        # Voice authentication assessment
        if voice_auth_score < 0.3:
            explanations.append(f"🎙️ Voice analysis indicates likely deepfake or synthetic audio (authenticity: {voice_auth_score:.1%}).")
        elif voice_auth_score < 0.6:
            explanations.append(f"🎙️ Voice authenticity is uncertain (authenticity: {voice_auth_score:.1%}).")
        elif voice_auth_score < 0.8:
            explanations.append(f"🎙️ Voice appears mostly authentic (authenticity: {voice_auth_score:.1%}).")
        else:
            explanations.append(f"🎙️ Voice appears highly authentic (authenticity: {voice_auth_score:.1%}).")

        # Content analysis assessment
        if content_risk_score > 0.8:
            explanations.append(f"📝 Content analysis detected multiple high-risk scam indicators (risk: {content_risk_score:.1%}).")
        elif content_risk_score > 0.6:
            explanations.append(f"📝 Content shows several concerning patterns (risk: {content_risk_score:.1%}).")
        elif content_risk_score > 0.4:
            explanations.append(f"📝 Content has some suspicious elements (risk: {content_risk_score:.1%}).")
        elif content_risk_score > 0.2:
            explanations.append(f"📝 Content appears mostly legitimate with minor concerns (risk: {content_risk_score:.1%}).")
        else:
            explanations.append(f"📝 Content appears legitimate (risk: {content_risk_score:.1%}).")

        # Model confidence and consensus
        if uncertainty > 0.3:
            explanations.append(f"🤔 Analysis shows significant uncertainty (uncertainty: {uncertainty:.1%}), indicating complex or ambiguous patterns.")
        elif uncertainty > 0.1:
            explanations.append(f"🤔 Moderate uncertainty in analysis (uncertainty: {uncertainty:.1%}).")

        if consensus_score < 0.6:
            explanations.append(f"⚖️ Models show mixed agreement on assessment (consensus: {consensus_score:.1%}).")
        elif consensus_score > 0.8:
            explanations.append(f"⚖️ Strong model consensus on assessment (consensus: {consensus_score:.1%}).")

        # Adaptive weighting explanation
        if abs(adaptive_weights["voice"] - self.base_voice_weight) > 0.05:
            weight_direction = "increased" if adaptive_weights["voice"] > self.base_voice_weight else "decreased"
            explanations.append(f"⚖️ Voice analysis weight {weight_direction} to {adaptive_weights['voice']:.1%} based on confidence factors.")

        # Pattern summary
        if patterns:
            high_severity = len([p for p in patterns if p.get("severity") == "high"])
            if high_severity > 0:
                explanations.append(f"🚨 {high_severity} high-severity scam pattern{'s' if high_severity != 1 else ''} detected.")

        # Final trust score
        explanations.append(f"📊 Overall trust score: {trust_score:.1%} (confidence: {confidence:.1%})")

        return " ".join(explanations)

    def get_risk_recommendations(self, trust_metrics: TrustMetrics) -> Dict[str, any]:
        """Get actionable recommendations based on trust assessment."""
        recommendations = {
            "immediate_actions": [],
            "verification_steps": [],
            "general_advice": [],
            "risk_factors": []
        }

        risk_level = trust_metrics.risk_level.display_name

        if risk_level in ["high", "very_high"]:
            recommendations["immediate_actions"].extend([
                "🛑 STOP: Do not proceed with any requested actions",
                "🚫 Do not provide personal information, passwords, or financial details",
                "📞 Hang up immediately if on a phone call",
                "🔒 Do not download software or allow remote access"
            ])

            recommendations["verification_steps"].extend([
                "📞 Contact the organization directly using official contact information",
                "🔍 Verify claims through official websites or trusted sources",
                "👥 Consult with family, friends, or professionals before taking action",
                "🏛️ Report suspected scam to appropriate authorities"
            ])

        elif risk_level == "medium":
            recommendations["immediate_actions"].extend([
                "⚠️ CAUTION: Proceed with extreme care",
                "🤔 Take time to think before responding or taking action",
                "🔍 Verify any claims independently"
            ])

            recommendations["verification_steps"].extend([
                "📞 Contact the organization through official channels",
                "🔍 Research the claims being made",
                "👥 Get a second opinion from someone you trust"
            ])

        # General advice based on specific risks
        if trust_metrics.voice_auth_score < 0.5:
            recommendations["risk_factors"].append("Voice may be artificially generated (deepfake)")
            recommendations["general_advice"].append("🎙️ Be especially cautious of voice-based verification requests")

        if trust_metrics.content_risk_score > 0.6:
            recommendations["risk_factors"].append("Content contains multiple scam indicators")
            recommendations["general_advice"].append("📝 Language patterns suggest potential fraudulent intent")

        if trust_metrics.uncertainty > 0.3:
            recommendations["risk_factors"].append("Analysis shows significant uncertainty")
            recommendations["general_advice"].append("🤔 Situation is complex - seek additional verification")

        return recommendations


# Factory function
def create_enhanced_trust_calculator(config: Dict) -> EnhancedTrustCalculator:
    """Create enhanced trust calculator from configuration."""
    return EnhancedTrustCalculator(config)