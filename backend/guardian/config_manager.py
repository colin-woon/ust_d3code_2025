"""
Configuration Manager for QuantumBaes Guardian System.
Centralized configuration handling with validation, defaults, and .env file support.
"""

import os
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


@dataclass
class OllamaConfig:
    """Configuration for Ollama provider."""
    base_url: str = "http://localhost:11434"
    timeout: int = 20
    retry_attempts: int = 1
    models: Dict[str, Dict] = field(default_factory=dict)
    model_configs: Dict[str, Dict] = field(default_factory=dict)


@dataclass
class GeminiConfig:
    """Configuration for Gemini provider."""
    api_key: Optional[str] = None
    api_key_source: str = "auto"  # auto, env, file, config
    api_key_env_var: str = "GEMINI_API_KEY"
    api_key_file: str = ".gemini_key"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.0
    top_p: float = 0.95
    max_output_tokens: int = 2048
    timeout: int = 30
    retry_attempts: int = 2
    retry_delay: float = 1.0
    privacy_aware_mode: bool = True
    analyze_privacy_placeholders: bool = True
    enhanced_reasoning: bool = True
    model_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self):
        """Load API key from environment if not provided."""
        source = (self.api_key_source or "auto").lower()

        def _read_key_file(path: str) -> Optional[str]:
            key_path = Path(path)
            if key_path.exists():
                try:
                    return key_path.read_text().strip()
                except Exception as exc:
                    logger.warning(f"Failed to read Gemini API key file {path}: {exc}")
            return None

        if source == "config":
            # Use provided api_key as-is (may still be None)
            pass
        elif source == "env":
            self.api_key = os.getenv(self.api_key_env_var, self.api_key)
        elif source == "file":
            self.api_key = _read_key_file(self.api_key_file) or self.api_key
        else:  # auto or unknown
            if not self.api_key:
                self.api_key = os.getenv(self.api_key_env_var)
            if not self.api_key:
                # Fall back to common env names
                self.api_key = (
                    os.getenv("GOOGLE_API_KEY") or
                    os.getenv("GENERATIVE_AI_API_KEY") or
                    self.api_key
                )
            if not self.api_key:
                self.api_key = _read_key_file(self.api_key_file)

        # Override defaults with environment variables if present
        self.model_name = os.getenv("GEMINI_MODEL", self.model_name)
        self.temperature = float(os.getenv("GEMINI_TEMPERATURE", str(self.temperature)))
        self.top_p = float(os.getenv("GEMINI_TOP_P", str(self.top_p)))
        self.max_output_tokens = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", str(self.max_output_tokens)))
        self.timeout = int(os.getenv("GEMINI_TIMEOUT", str(self.timeout)))
        self.retry_delay = float(os.getenv("GEMINI_RETRY_DELAY", str(self.retry_delay)))

        # Ensure model configs include the primary model for quick lookup
        if self.model_name and self.model_name not in self.model_configs:
            self.model_configs.setdefault(
                self.model_name,
                {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_output_tokens": self.max_output_tokens,
                }
            )


@dataclass
class PrivacyConfig:
    """Configuration for privacy filtering."""
    enabled: bool = True
    primary_model: str = "gemma3:4b-it-qat"
    fallback_model: str = "qwen3:4b"
    strict_mode: bool = True
    use_regex_fallback: bool = True
    timeout: int = 15
    min_confidence: float = 0.7

    def __post_init__(self):
        """Override with environment variables if present."""
        self.enabled = os.getenv("PRIVACY_FILTER_ENABLED", str(self.enabled)).lower() == "true"
        self.primary_model = os.getenv("PRIVACY_PRIMARY_MODEL", self.primary_model)
        self.fallback_model = os.getenv("PRIVACY_FALLBACK_MODEL", self.fallback_model)
        self.strict_mode = os.getenv("PRIVACY_STRICT_MODE", str(self.strict_mode)).lower() == "true"


@dataclass
class PipelineConfig:
    """Configuration for privacy-preserving pipeline."""
    enabled: bool = True
    prefer_cloud: bool = True
    cloud_only_for_sanitized: bool = True
    fallback_strategy: str = "local_first"
    max_local_attempts: int = 2

    def __post_init__(self):
        """Override with environment variables if present."""
        self.prefer_cloud = os.getenv("PIPELINE_PREFER_CLOUD", str(self.prefer_cloud)).lower() == "true"
        self.cloud_only_for_sanitized = os.getenv("PIPELINE_CLOUD_ONLY_FOR_SANITIZED", str(self.cloud_only_for_sanitized)).lower() == "true"
        self.max_local_attempts = int(os.getenv("PIPELINE_MAX_LOCAL_ATTEMPTS", str(self.max_local_attempts)))


@dataclass
class GuardianConfig:
    """Complete Guardian system configuration."""
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    trust_weights: Dict[str, float] = field(default_factory=lambda: {"voice": 0.6, "content": 0.4})
    performance_monitoring: bool = True

    def __post_init__(self):
        """Override with environment variables if present."""
        self.performance_monitoring = os.getenv("PERFORMANCE_MONITORING", str(self.performance_monitoring)).lower() == "true"


class ConfigManager:
    """Centralized configuration manager with validation and defaults."""

    def __init__(self, raw_config: Dict):
        """Initialize with raw configuration dictionary."""
        self.raw_config = raw_config
        self.guardian_config = self._parse_guardian_config()

    def _parse_guardian_config(self) -> GuardianConfig:
        """Parse and validate Guardian configuration."""
        guardian_raw = self.raw_config.get("guardian", {})

        # Parse Ollama config
        ollama_raw = guardian_raw.get("ollama", {})
        ollama_config = OllamaConfig(
            base_url=ollama_raw.get("base_url", "http://localhost:11434"),
            timeout=ollama_raw.get("timeout", 20),
            retry_attempts=ollama_raw.get("retry_attempts", 1),
            models=guardian_raw.get("llm_ensemble", {}).get("models", {}),
            model_configs=ollama_raw.get("model_configs", {})
        )

        # Parse Gemini config
        gemini_raw = guardian_raw.get("gemini", {})
        gemini_config = GeminiConfig(
            api_key=gemini_raw.get("api_key"),
            api_key_source=gemini_raw.get("api_key_source", "auto"),
            api_key_env_var=gemini_raw.get("api_key_env_var", "GEMINI_API_KEY"),
            api_key_file=gemini_raw.get("api_key_file", ".gemini_key"),
            base_url=gemini_raw.get("base_url", "https://generativelanguage.googleapis.com/v1beta"),
            timeout=gemini_raw.get("timeout", 30),
            retry_attempts=gemini_raw.get("retry_attempts", 2),
            retry_delay=gemini_raw.get("retry_delay", 1.0),
            model_name=gemini_raw.get("model_configs", {}).get("gemini-2.5-flash", {}).get("model_name", gemini_raw.get("primary_model", "gemini-2.5-flash")),
            temperature=gemini_raw.get("model_configs", {}).get("gemini-2.5-flash", {}).get("temperature", 0.0),
            top_p=gemini_raw.get("model_configs", {}).get("gemini-2.5-flash", {}).get("top_p", 0.95),
            max_output_tokens=gemini_raw.get("model_configs", {}).get("gemini-2.5-flash", {}).get("max_output_tokens", 2048),
            privacy_aware_mode=gemini_raw.get("privacy_aware_mode", True),
            analyze_privacy_placeholders=gemini_raw.get("analyze_privacy_placeholders", True),
            enhanced_reasoning=gemini_raw.get("enhanced_reasoning", True),
            model_configs=gemini_raw.get("model_configs", {})
        )

        # Parse Privacy config
        privacy_raw = guardian_raw.get("privacy_filter", {})
        privacy_config = PrivacyConfig(
            enabled=privacy_raw.get("enabled", True),
            primary_model=privacy_raw.get("primary_model", "gemma3:4b-it-qat"),
            fallback_model=privacy_raw.get("fallback_model", "qwen3:4b"),
            strict_mode=privacy_raw.get("strict_mode", True),
            use_regex_fallback=privacy_raw.get("use_regex_fallback", True),
            timeout=privacy_raw.get("timeout", 15),
            min_confidence=privacy_raw.get("detection_settings", {}).get("min_confidence", 0.7)
        )

        # Parse Pipeline config
        pipeline_raw = guardian_raw.get("privacy_preserving_pipeline", {})
        enhanced_analysis = pipeline_raw.get("stages", {}).get("enhanced_analysis", {})
        pipeline_config = PipelineConfig(
            enabled=pipeline_raw.get("enabled", True),
            prefer_cloud=enhanced_analysis.get("prefer_cloud", True),
            cloud_only_for_sanitized=enhanced_analysis.get("cloud_only_for_sanitized", True),
            fallback_strategy=guardian_raw.get("llm_ensemble", {}).get("fallback_strategy", {}).get("primary_fallback", "local_first"),
            max_local_attempts=guardian_raw.get("llm_ensemble", {}).get("fallback_strategy", {}).get("max_local_attempts", 2)
        )

        return GuardianConfig(
            ollama=ollama_config,
            gemini=gemini_config,
            privacy=privacy_config,
            pipeline=pipeline_config,
            trust_weights=guardian_raw.get("trust_weights", {"voice": 0.6, "content": 0.4}),
            performance_monitoring=guardian_raw.get("performance_monitoring", True)
        )

    def get_ollama_models(self) -> Dict[str, Dict]:
        """Get enabled Ollama models configuration."""
        models = {}
        for model_name, model_config in self.guardian_config.ollama.models.items():
            if model_config.get("enabled", True) and model_config.get("type") == "ollama":
                models[model_name] = model_config
        return models

    def get_gemini_models(self) -> Dict[str, Dict]:
        """Get enabled Gemini models configuration."""
        models = {}
        gemini_models = {}
        for model_name, model_config in self.guardian_config.ollama.models.items():
            if model_config.get("enabled", True) and model_config.get("type") == "gemini":
                models[model_name] = model_config
        # Include gemini model configs defined under guardian.gemini.model_configs
        for model_name, model_config in self.guardian_config.gemini.model_configs.items():
            enabled = model_config.get("enabled", True)
            if enabled:
                gemini_models[model_name] = {
                    **model_config,
                    "type": "gemini"
                }
        return {**models, **gemini_models}

    def get_privacy_models(self) -> List[str]:
        """Get models available for privacy filtering."""
        return [
            self.guardian_config.privacy.primary_model,
            self.guardian_config.privacy.fallback_model
        ]

    def should_use_cloud(self) -> bool:
        """Determine if cloud providers should be used."""
        return (
            self.guardian_config.pipeline.enabled and
            self.guardian_config.pipeline.prefer_cloud and
            len(self.get_gemini_models()) > 0 and
            bool(self.guardian_config.gemini.api_key)
        )

    def get_trust_weights(self) -> Dict[str, float]:
        """Get trust calculation weights."""
        return self.guardian_config.trust_weights

    def is_privacy_required(self) -> bool:
        """Check if privacy filtering is required."""
        return self.guardian_config.privacy.enabled

    def get_performance_config(self) -> Dict[str, Any]:
        """Get performance monitoring configuration."""
        return {
            "enabled": self.guardian_config.performance_monitoring,
            "metrics_retention_hours": 24,
            "export_format": "json"
        }

    def validate_config(self) -> List[str]:
        """Validate configuration and return list of issues."""
        issues = []

        # Check Ollama models
        ollama_models = self.get_ollama_models()
        if not ollama_models and not self.get_gemini_models():
            issues.append("No LLM models configured for analysis")

        # Check privacy models
        if self.guardian_config.privacy.enabled:
            privacy_models = self.get_privacy_models()
            if not any(model in ollama_models for model in privacy_models):
                issues.append("Privacy filtering enabled but no suitable local models configured")

        # Check Gemini API key if cloud is preferred
        if self.guardian_config.pipeline.enabled and self.guardian_config.pipeline.prefer_cloud:
            gemini_config = self.guardian_config.gemini
            if not gemini_config.api_key:
                issues.append("Gemini API key is not configured")

        return issues

    def get_debug_info(self) -> Dict[str, Any]:
        """Get debug information about configuration."""
        return {
            "ollama_models": list(self.get_ollama_models().keys()),
            "gemini_models": list(self.get_gemini_models().keys()),
            "privacy_enabled": self.guardian_config.privacy.enabled,
            "pipeline_enabled": self.guardian_config.pipeline.enabled,
            "cloud_preferred": self.should_use_cloud(),
            "validation_issues": self.validate_config()
        }


def create_config_manager(raw_config: Dict) -> ConfigManager:
    """Factory function to create ConfigManager."""
    return ConfigManager(raw_config)