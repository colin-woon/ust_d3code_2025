"""
Error Handling Strategy for Mixed Local/Cloud LLM Ensemble.
Provides robust error handling, retry logic, and graceful degradation.
"""

import time
import logging
from typing import Dict, List, Optional, Callable, Any
from enum import Enum
from dataclasses import dataclass
import threading

logger = logging.getLogger(__name__)


class ErrorType(Enum):
    """Types of errors that can occur in the ensemble."""
    NETWORK_ERROR = "network_error"
    API_KEY_ERROR = "api_key_error"
    RATE_LIMIT_ERROR = "rate_limit_error"
    QUOTA_EXCEEDED = "quota_exceeded"
    MODEL_UNAVAILABLE = "model_unavailable"
    TIMEOUT_ERROR = "timeout_error"
    PARSE_ERROR = "parse_error"
    VALIDATION_ERROR = "validation_error"
    PRIVACY_FILTER_ERROR = "privacy_filter_error"  # New: Privacy filtering failed
    STT_ERROR = "stt_error"                        # New: Speech-to-text failed
    SANITIZATION_ERROR = "sanitization_error"     # New: Text sanitization failed
    UNKNOWN_ERROR = "unknown_error"


@dataclass
class ErrorContext:
    """Context information for error handling."""
    error_type: ErrorType
    model_name: str
    model_type: str
    error_message: str
    timestamp: float
    retry_count: int = 0


class CircuitBreaker:
    """Circuit breaker pattern for model health management."""
    
    def __init__(self, failure_threshold: int = 5, recovery_time: int = 300):
        self.failure_threshold = failure_threshold
        self.recovery_time = recovery_time
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = "closed"  # closed, open, half-open
        self.lock = threading.Lock()
    
    def call(self, func: Callable, *args, **kwargs):
        """Execute function with circuit breaker protection."""
        with self.lock:
            if self.state == "open":
                if time.time() - self.last_failure_time > self.recovery_time:
                    self.state = "half-open"
                    logger.info("Circuit breaker moving to half-open state")
                else:
                    raise RuntimeError("Circuit breaker is open")
            
            try:
                result = func(*args, **kwargs)
                if self.state == "half-open":
                    self.reset()
                return result
            except Exception as e:
                self.record_failure()
                raise e
    
    def record_failure(self):
        """Record a failure and potentially open the circuit."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "open"
            logger.warning(f"Circuit breaker opened after {self.failure_count} failures")
    
    def reset(self):
        """Reset the circuit breaker."""
        self.failure_count = 0
        self.state = "closed"
        logger.info("Circuit breaker reset")


class ErrorHandlingStrategy:
    """Comprehensive error handling strategy for mixed model ensemble."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.error_history: List[ErrorContext] = []
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self.model_health: Dict[str, Dict] = {}
        
        # Configuration
        self.max_retry_attempts = config.get("max_retry_attempts", 3)
        self.retry_delay_base = config.get("retry_delay_base", 1.0)
        self.circuit_breaker_threshold = config.get("circuit_breaker_threshold", 5)
        self.circuit_breaker_recovery_time = config.get("circuit_breaker_recovery_time", 300)
        
    def get_circuit_breaker(self, model_name: str) -> CircuitBreaker:
        """Get or create circuit breaker for a model."""
        if model_name not in self.circuit_breakers:
            self.circuit_breakers[model_name] = CircuitBreaker(
                failure_threshold=self.circuit_breaker_threshold,
                recovery_time=self.circuit_breaker_recovery_time
            )
        return self.circuit_breakers[model_name]
    
    def classify_error(self, error: Exception, model_name: str, model_type: str) -> ErrorContext:
        """Classify error and create context."""
        error_message = str(error)
        error_type = ErrorType.UNKNOWN_ERROR
        
        # Network and connection errors
        if any(keyword in error_message.lower() for keyword in 
               ["connection", "network", "dns", "unreachable", "refused"]):
            error_type = ErrorType.NETWORK_ERROR
        
        # API key and authentication errors
        elif any(keyword in error_message.lower() for keyword in 
                ["api key", "authentication", "unauthorized", "403"]):
            error_type = ErrorType.API_KEY_ERROR
        
        # Rate limiting
        elif any(keyword in error_message.lower() for keyword in 
                ["rate limit", "too many requests", "429"]):
            error_type = ErrorType.RATE_LIMIT_ERROR
        
        # Quota exceeded
        elif any(keyword in error_message.lower() for keyword in 
                ["quota", "billing", "exceeded"]):
            error_type = ErrorType.QUOTA_EXCEEDED
        
        # Model availability
        elif any(keyword in error_message.lower() for keyword in 
                ["model not found", "unavailable", "not available"]):
            error_type = ErrorType.MODEL_UNAVAILABLE
        
        # Timeout errors
        elif any(keyword in error_message.lower() for keyword in 
                ["timeout", "timed out"]):
            error_type = ErrorType.TIMEOUT_ERROR
        
        # Parse errors
        elif any(keyword in error_message.lower() for keyword in 
                ["json", "parse", "invalid format"]):
            error_type = ErrorType.PARSE_ERROR
        
        # Validation errors
        elif any(keyword in error_message.lower() for keyword in 
                ["validation", "invalid", "malformed"]):
            error_type = ErrorType.VALIDATION_ERROR
        
        # Privacy filter errors
        elif any(keyword in error_message.lower() for keyword in 
                ["privacy", "pii", "sanitization", "redaction"]):
            error_type = ErrorType.PRIVACY_FILTER_ERROR
        
        # STT errors
        elif any(keyword in error_message.lower() for keyword in 
                ["whisper", "speech", "audio", "transcription"]):
            error_type = ErrorType.STT_ERROR
        
        # Sanitization errors
        elif any(keyword in error_message.lower() for keyword in 
                ["sanitization", "filtering", "redact"]):
            error_type = ErrorType.SANITIZATION_ERROR
        
        return ErrorContext(
            error_type=error_type,
            model_name=model_name,
            model_type=model_type,
            error_message=error_message,
            timestamp=time.time()
        )
    
    def should_retry(self, error_context: ErrorContext) -> bool:
        """Determine if an error should be retried."""
        # Never retry these error types
        if error_context.error_type in [ErrorType.API_KEY_ERROR, ErrorType.QUOTA_EXCEEDED]:
            return False
        
        # Privacy-sensitive errors: be more conservative
        if error_context.error_type == ErrorType.PRIVACY_FILTER_ERROR:
            return error_context.retry_count < 1  # Only one retry for privacy errors
        
        # STT errors: limited retries
        if error_context.error_type == ErrorType.STT_ERROR:
            return error_context.retry_count < 2
        
        # Check retry count
        if error_context.retry_count >= self.max_retry_attempts:
            return False
        
        # Check error type specific rules
        if error_context.error_type == ErrorType.RATE_LIMIT_ERROR:
            return error_context.retry_count < 2  # Limited retries for rate limits
        
        if error_context.error_type == ErrorType.MODEL_UNAVAILABLE:
            return False  # Don't retry if model is unavailable
        
        return True
    
    def get_retry_delay(self, error_context: ErrorContext) -> float:
        """Calculate retry delay with exponential backoff."""
        if error_context.error_type == ErrorType.RATE_LIMIT_ERROR:
            # Longer delay for rate limits
            return self.retry_delay_base * (3 ** error_context.retry_count)
        else:
            # Standard exponential backoff
            return self.retry_delay_base * (2 ** error_context.retry_count)
    
    def handle_error(self, error: Exception, model_name: str, model_type: str) -> Optional[Dict]:
        """
        Handle error with comprehensive strategy.
        
        Returns:
            Dict with error handling decision or None if should propagate
        """
        error_context = self.classify_error(error, model_name, model_type)
        self.record_error(error_context)
        
        # Update model health
        self.update_model_health(model_name, False, error_context.error_type)
        
        logger.warning(f"Error in {model_name} ({model_type}): {error_context.error_type.value} - {error_context.error_message}")
        
        # Determine handling strategy
        if self.should_retry(error_context):
            delay = self.get_retry_delay(error_context)
            return {
                "action": "retry",
                "delay": delay,
                "retry_count": error_context.retry_count + 1,
                "error_context": error_context
            }
        else:
            return {
                "action": "skip",
                "reason": f"Non-retryable error: {error_context.error_type.value}",
                "error_context": error_context
            }
    
    def record_error(self, error_context: ErrorContext):
        """Record error for analysis and monitoring."""
        self.error_history.append(error_context)
        
        # Keep only recent errors (last 1000)
        if len(self.error_history) > 1000:
            self.error_history = self.error_history[-1000:]
    
    def update_model_health(self, model_name: str, success: bool, error_type: Optional[ErrorType] = None):
        """Update model health status."""
        if model_name not in self.model_health:
            self.model_health[model_name] = {
                "success_count": 0,
                "error_count": 0,
                "last_success": None,
                "last_error": None,
                "recent_errors": []
            }
        
        health = self.model_health[model_name]
        
        if success:
            health["success_count"] += 1
            health["last_success"] = time.time()
            # Clear recent errors on success
            health["recent_errors"] = []
        else:
            health["error_count"] += 1
            health["last_error"] = time.time()
            health["recent_errors"].append({
                "type": error_type.value if error_type else "unknown",
                "timestamp": time.time()
            })
            
            # Keep only recent errors (last 10)
            health["recent_errors"] = health["recent_errors"][-10:]
    
    def get_model_reliability_score(self, model_name: str) -> float:
        """Calculate reliability score for a model (0.0 - 1.0)."""
        if model_name not in self.model_health:
            return 1.0  # No data means assume reliable
        
        health = self.model_health[model_name]
        total_calls = health["success_count"] + health["error_count"]
        
        if total_calls == 0:
            return 1.0
        
        # Basic success rate
        success_rate = health["success_count"] / total_calls
        
        # Penalize recent errors
        recent_errors = len(health["recent_errors"])
        recent_penalty = min(recent_errors * 0.1, 0.5)  # Max 50% penalty
        
        # Time-based recovery
        current_time = time.time()
        if health["last_error"]:
            time_since_error = current_time - health["last_error"]
            recovery_bonus = min(time_since_error / 3600, 0.2)  # Max 20% bonus after 1 hour
        else:
            recovery_bonus = 0
        
        reliability = max(0.0, min(1.0, success_rate - recent_penalty + recovery_bonus))
        return reliability
    
    def get_model_health_summary(self) -> Dict[str, Any]:
        """Get comprehensive health summary for all models."""
        summary = {}
        
        for model_name, health in self.model_health.items():
            reliability_score = self.get_model_reliability_score(model_name)
            circuit_breaker = self.circuit_breakers.get(model_name)
            
            summary[model_name] = {
                "reliability_score": reliability_score,
                "success_count": health["success_count"],
                "error_count": health["error_count"],
                "recent_errors": len(health["recent_errors"]),
                "circuit_breaker_state": circuit_breaker.state if circuit_breaker else "closed",
                "last_success": health["last_success"],
                "last_error": health["last_error"]
            }
        
        return summary
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get error statistics for monitoring."""
        if not self.error_history:
            return {"total_errors": 0, "error_types": {}, "models_affected": {}}
        
        current_time = time.time()
        recent_errors = [e for e in self.error_history if current_time - e.timestamp < 3600]  # Last hour
        
        error_types = {}
        models_affected = {}
        
        for error in recent_errors:
            error_type = error.error_type.value
            error_types[error_type] = error_types.get(error_type, 0) + 1
            models_affected[error.model_name] = models_affected.get(error.model_name, 0) + 1
        
        return {
            "total_errors": len(self.error_history),
            "recent_errors_1h": len(recent_errors),
            "error_types": error_types,
            "models_affected": models_affected,
            "most_common_error": max(error_types.keys(), key=error_types.get) if error_types else None
        }


class GracefulDegradationManager:
    """Manages graceful degradation strategies when models fail."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.fallback_hierarchy = self._build_fallback_hierarchy(config)
    
    def _build_fallback_hierarchy(self, config: Dict) -> List[Dict]:
        """Build fallback hierarchy from configuration."""
        models_config = config.get("guardian", {}).get("llm_ensemble", {}).get("models", {})
        
        # Sort models by priority and reliability preference
        hierarchy = []
        
        # Local models first (fast, no cost)
        local_models = [
            (name, cfg) for name, cfg in models_config.items() 
            if cfg.get("type") == "ollama" and cfg.get("enabled", True)
        ]
        local_models.sort(key=lambda x: x[1].get("priority", 999))
        hierarchy.extend([{"name": name, "config": cfg} for name, cfg in local_models])
        
        # Cloud models second (higher quality, has cost)
        cloud_models = [
            (name, cfg) for name, cfg in models_config.items() 
            if cfg.get("type") == "gemini" and cfg.get("enabled", True)
        ]
        cloud_models.sort(key=lambda x: x[1].get("priority", 999))
        hierarchy.extend([{"name": name, "config": cfg} for name, cfg in cloud_models])
        
        return hierarchy
    
    def get_fallback_sequence(self, failed_models: List[str]) -> List[str]:
        """Get fallback sequence excluding failed models."""
        available_models = [
            model["name"] for model in self.fallback_hierarchy 
            if model["name"] not in failed_models
        ]
        return available_models
    
    def should_use_minimal_analysis(self, available_models: List[str], 
                                   error_rate: float) -> bool:
        """Determine if should fall back to minimal analysis."""
        # If less than 25% models available or high error rate
        total_models = len(self.fallback_hierarchy)
        availability_ratio = len(available_models) / max(total_models, 1)
        
        return availability_ratio < 0.25 or error_rate > 0.8
    
    def get_minimal_analysis_result(self, transcript: str) -> Dict:
        """Provide minimal rule-based analysis when all models fail."""
        # Simple rule-based scam detection
        risk_indicators = [
            "urgent", "immediate", "expire", "suspended", "verify", "confirm",
            "gift card", "wire transfer", "bitcoin", "social security",
            "microsoft", "windows", "virus", "malware", "refund",
            "irs", "tax", "arrest", "legal action", "lawsuit"
        ]
        
        transcript_lower = transcript.lower()
        detected_indicators = [indicator for indicator in risk_indicators 
                             if indicator in transcript_lower]
        
        risk_score = min(len(detected_indicators) * 0.15, 1.0)
        confidence = 0.3  # Low confidence for rule-based analysis
        
        patterns = [
            {
                "type": "Keyword Detection",
                "evidence": f"Found {len(detected_indicators)} risk indicators",
                "severity": "medium" if risk_score > 0.5 else "low",
                "explanation": f"Rule-based detection found: {', '.join(detected_indicators[:3])}",
                "confidence": confidence
            }
        ] if detected_indicators else []
        
        return {
            "risk_score": risk_score,
            "confidence": confidence,
            "patterns": patterns,
            "reasoning": "Fallback rule-based analysis due to model failures",
            "red_flags": detected_indicators[:5],
            "legitimacy_indicators": [],
            "fallback_mode": True,
            "error": "All AI models failed, using rule-based fallback"
        }
