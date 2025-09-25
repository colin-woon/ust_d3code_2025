"""
LLM Providers for QuantumBaes Guardian System.
Provides local and cloud LLM analysis with clean interfaces.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

from ..models import ScamAnalysisResult, ModelResult, ModelType


class ProviderType(str, Enum):
    """Types of LLM providers."""
    OLLAMA = "ollama"
    GEMINI = "gemini"


class ProviderStatus(str, Enum):
    """Provider health status."""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    UNAVAILABLE = "unavailable"


@dataclass
class ProviderHealth:
    """Health status of a provider."""
    status: ProviderStatus
    details: Dict[str, Any]
    error: Optional[str] = None


class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    def __init__(self, config: Dict):
        self.config = config
        self.provider_type = None
        self.available_models = []

    @abstractmethod
    def analyze_transcript(self, transcript: str, sanitized: bool = False,
                         detected_pii: List[Dict] = None) -> ScamAnalysisResult:
        """
        Analyze transcript for scam patterns.

        Args:
            transcript: Text to analyze
            sanitized: Whether text has been privacy-filtered
            detected_pii: List of detected PII items for context

        Returns:
            ScamAnalysisResult with analysis details
        """
        pass

    @abstractmethod
    def check_health(self) -> ProviderHealth:
        """Check provider health and availability."""
        pass

    @abstractmethod
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        pass


class ProviderFactory:
    """Factory for creating LLM providers."""

    _providers = {}

    @classmethod
    def register_provider(cls, provider_type: ProviderType, provider_class):
        """Register a provider class."""
        cls._providers[provider_type] = provider_class

    @classmethod
    def create_provider(cls, provider_type: ProviderType, config: Dict) -> LLMProvider:
        """Create a provider instance."""
        if provider_type not in cls._providers:
            raise ValueError(f"Unknown provider type: {provider_type}")

        provider_class = cls._providers[provider_type]
        return provider_class(config)

    @classmethod
    def get_available_providers(cls) -> List[ProviderType]:
        """Get list of registered provider types."""
        return list(cls._providers.keys())


# Re-export key classes
__all__ = [
    "LLMProvider",
    "ProviderFactory",
    "ProviderType",
    "ProviderStatus",
    "ProviderHealth"
]