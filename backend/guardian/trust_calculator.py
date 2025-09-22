"""
Trust Score Calculator for combining voice authentication and content analysis.
"""

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class TrustCalculator:
    """Calculates composite trust score from voice and content analysis."""

    def __init__(self, voice_weight: float = 0.6, content_weight: float = 0.4):
        """
        Initialize trust calculator with configurable weights.

        Args:
            voice_weight: Weight for voice authentication score (0-1)
            content_weight: Weight for content analysis score (0-1)
        """
        # Validate weights
        if not (0 <= voice_weight <= 1):
            raise ValueError(f"Invalid voice_weight: {voice_weight} (must be 0-1)")
        if not (0 <= content_weight <= 1):
            raise ValueError(f"Invalid content_weight: {content_weight} (must be 0-1)")

        # Ensure weights sum to 1
        total_weight = voice_weight + content_weight
        if abs(total_weight - 1.0) > 0.001:  # Allow small floating point errors
            logger.warning(f"Weights don't sum to 1.0 ({total_weight}), normalizing...")
            self.voice_weight = voice_weight / total_weight
            self.content_weight = content_weight / total_weight
        else:
            self.voice_weight = voice_weight
            self.content_weight = content_weight

        logger.info(f"Trust calculator initialized with weights - Voice: {self.voice_weight:.2f}, Content: {self.content_weight:.2f}")

    def calculate_trust_score(self,
                            voice_auth_score: Optional[float] = None,
                            content_risk_score: Optional[float] = None) -> Dict:
        """
        Calculate composite trust score.

        Formula: Trust Score = (voice_weight × voice_auth_score) + (content_weight × (1 - content_risk_score))

        Args:
            voice_auth_score: Voice authentication score (0-1, higher is more authentic)
            content_risk_score: Content risk score (0-1, higher is more risky)

        Returns:
            Dictionary containing:
                - trust_score: Composite trust score (0-1)
                - voice_component: Voice contribution to trust score
                - content_component: Content contribution to trust score
                - risk_level: Categorical risk level (low, medium, high)
                - explanation: Human-readable explanation
        """
        # Handle missing scores
        if voice_auth_score is None and content_risk_score is None:
            return {
                "trust_score": 0.5,
                "voice_component": 0.0,
                "content_component": 0.0,
                "risk_level": "unknown",
                "explanation": "Insufficient data for trust score calculation"
            }

        # Default scores if one is missing
        if voice_auth_score is None:
            voice_auth_score = 0.5
            logger.warning("Voice auth score not provided, using default 0.5")

        if content_risk_score is None:
            content_risk_score = 0.5
            logger.warning("Content risk score not provided, using default 0.5")

        # Validate score ranges
        voice_auth_score = max(0.0, min(1.0, float(voice_auth_score)))
        content_risk_score = max(0.0, min(1.0, float(content_risk_score)))

        # Calculate components
        voice_component = self.voice_weight * voice_auth_score
        content_component = self.content_weight * (1 - content_risk_score)

        # Calculate composite trust score
        trust_score = voice_component + content_component

        # Ensure trust score is in valid range
        trust_score = max(0.0, min(1.0, trust_score))

        # Determine risk level
        risk_level = self._get_risk_level(trust_score)

        # Generate explanation
        explanation = self._generate_explanation(
            trust_score,
            voice_auth_score,
            content_risk_score,
            risk_level
        )

        return {
            "trust_score": round(trust_score, 3),
            "voice_component": round(voice_component, 3),
            "content_component": round(content_component, 3),
            "voice_auth_score": round(voice_auth_score, 3),
            "content_risk_score": round(content_risk_score, 3),
            "risk_level": risk_level,
            "explanation": explanation,
            "weights": {
                "voice": self.voice_weight,
                "content": self.content_weight
            }
        }

    def _get_risk_level(self, trust_score: float) -> str:
        """
        Determine categorical risk level from trust score.

        Args:
            trust_score: Composite trust score (0-1)

        Returns:
            Risk level: "high", "medium", or "low"
        """
        if trust_score <= 0.4:
            return "high"
        elif trust_score <= 0.7:
            return "medium"
        else:
            return "low"

    def _generate_explanation(self,
                             trust_score: float,
                             voice_auth_score: float,
                             content_risk_score: float,
                             risk_level: str) -> str:
        """
        Generate human-readable explanation of trust score.

        Args:
            trust_score: Composite trust score
            voice_auth_score: Voice authentication score
            content_risk_score: Content risk score
            risk_level: Categorical risk level

        Returns:
            Explanation string
        """
        explanations = []

        # Overall assessment
        if risk_level == "high":
            explanations.append("⚠️ HIGH RISK: This conversation shows significant warning signs.")
        elif risk_level == "medium":
            explanations.append("⚡ CAUTION: This conversation has some concerning elements.")
        else:
            explanations.append("✅ LOW RISK: This conversation appears legitimate.")

        # Voice assessment
        if voice_auth_score < 0.3:
            explanations.append(f"Voice analysis indicates likely deepfake (confidence: {voice_auth_score:.1%}).")
        elif voice_auth_score < 0.7:
            explanations.append(f"Voice authenticity is uncertain (confidence: {voice_auth_score:.1%}).")
        else:
            explanations.append(f"Voice appears authentic (confidence: {voice_auth_score:.1%}).")

        # Content assessment
        if content_risk_score > 0.7:
            explanations.append(f"Content analysis detected multiple scam indicators (risk: {content_risk_score:.1%}).")
        elif content_risk_score > 0.3:
            explanations.append(f"Content has some suspicious patterns (risk: {content_risk_score:.1%}).")
        else:
            explanations.append(f"Content appears legitimate (risk: {content_risk_score:.1%}).")

        # Trust score
        explanations.append(f"Overall trust score: {trust_score:.1%}")

        return " ".join(explanations)


# Factory function
def create_trust_calculator(config: Dict) -> TrustCalculator:
    """
    Create trust calculator from configuration.

    Args:
        config: Configuration dictionary with trust weights

    Returns:
        Configured TrustCalculator instance
    """
    trust_config = config.get("guardian", {}).get("trust_weights", {})
    return TrustCalculator(
        voice_weight=trust_config.get("voice", 0.6),
        content_weight=trust_config.get("content", 0.4)
    )