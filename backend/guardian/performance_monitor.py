"""
Performance monitoring and metrics collection for Guardian system.
"""

import time
import logging
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from collections import defaultdict, deque
import threading

logger = logging.getLogger(__name__)


@dataclass
class AnalysisMetrics:
    """Metrics for a single analysis operation."""
    timestamp: str
    session_id: str
    total_time: float
    stt_time: float
    llm_time: float
    trust_calc_time: float
    voice_auth_time: float
    transcript_length: int
    models_used: List[str]
    ensemble_enabled: bool
    risk_score: float
    confidence: float
    uncertainty: float
    consensus_score: float
    pattern_count: int
    high_severity_patterns: int
    error_occurred: bool
    error_type: Optional[str] = None


class PerformanceMonitor:
    """Comprehensive performance monitoring for Guardian system."""

    def __init__(self, max_history: int = 1000):
        """Initialize performance monitor."""
        self.max_history = max_history
        self.metrics_history = deque(maxlen=max_history)
        self.error_counts = defaultdict(int)
        self.model_performance = defaultdict(list)
        self.lock = threading.Lock()

        # Real-time stats
        self._reset_realtime_stats()

        logger.info(f"Performance monitor initialized with history size {max_history}")

    def _reset_realtime_stats(self):
        """Reset real-time statistics."""
        self.total_analyses = 0
        self.successful_analyses = 0
        self.failed_analyses = 0
        self.average_response_time = 0.0
        self.average_confidence = 0.0
        self.model_usage_count = defaultdict(int)
        self.start_time = datetime.now()

    def record_analysis(self, metrics: AnalysisMetrics):
        """Record analysis metrics."""
        with self.lock:
            self.metrics_history.append(metrics)
            self._update_realtime_stats(metrics)

    def _update_realtime_stats(self, metrics: AnalysisMetrics):
        """Update real-time statistics."""
        self.total_analyses += 1

        if metrics.error_occurred:
            self.failed_analyses += 1
            if metrics.error_type:
                self.error_counts[metrics.error_type] += 1
        else:
            self.successful_analyses += 1

        # Update averages (exponential moving average)
        alpha = 0.1  # Smoothing factor
        self.average_response_time = (
            alpha * metrics.total_time + (1 - alpha) * self.average_response_time
        )
        self.average_confidence = (
            alpha * metrics.confidence + (1 - alpha) * self.average_confidence
        )

        # Update model usage
        for model in metrics.models_used:
            self.model_usage_count[model] += 1

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        with self.lock:
            if not self.metrics_history:
                return {"status": "no_data", "message": "No analysis data available"}

            recent_metrics = list(self.metrics_history)[-100:]  # Last 100 analyses

            # Calculate statistics
            total_time_stats = self._calculate_time_stats(recent_metrics, "total_time")
            llm_time_stats = self._calculate_time_stats(recent_metrics, "llm_time")
            confidence_stats = self._calculate_score_stats(recent_metrics, "confidence")
            risk_score_stats = self._calculate_score_stats(recent_metrics, "risk_score")

            # Model performance
            model_performance = self._analyze_model_performance(recent_metrics)

            # Error analysis
            error_analysis = self._analyze_errors(recent_metrics)

            # Trend analysis
            trend_analysis = self._calculate_trends()

            uptime = datetime.now() - self.start_time

            return {
                "status": "healthy",
                "uptime_seconds": uptime.total_seconds(),
                "total_analyses": self.total_analyses,
                "success_rate": self.successful_analyses / max(self.total_analyses, 1),
                "current_stats": {
                    "average_response_time": round(self.average_response_time, 3),
                    "average_confidence": round(self.average_confidence, 3),
                    "analyses_last_hour": self._count_recent_analyses(3600),
                    "analyses_last_24h": self._count_recent_analyses(86400)
                },
                "performance_metrics": {
                    "response_time": total_time_stats,
                    "llm_processing_time": llm_time_stats,
                    "confidence_scores": confidence_stats,
                    "risk_scores": risk_score_stats
                },
                "model_performance": model_performance,
                "error_analysis": error_analysis,
                "trends": trend_analysis,
                "system_health": self._assess_system_health(recent_metrics)
            }

    def _calculate_time_stats(self, metrics: List[AnalysisMetrics], field: str) -> Dict[str, float]:
        """Calculate time-based statistics."""
        values = [getattr(m, field) for m in metrics if not m.error_occurred]
        if not values:
            return {"count": 0}

        values.sort()
        n = len(values)

        return {
            "count": n,
            "mean": round(sum(values) / n, 3),
            "median": round(values[n // 2], 3),
            "p95": round(values[int(n * 0.95)], 3),
            "p99": round(values[int(n * 0.99)], 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3)
        }

    def _calculate_score_stats(self, metrics: List[AnalysisMetrics], field: str) -> Dict[str, float]:
        """Calculate score-based statistics."""
        values = [getattr(m, field) for m in metrics if not m.error_occurred]
        if not values:
            return {"count": 0}

        n = len(values)
        return {
            "count": n,
            "mean": round(sum(values) / n, 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "std": round(self._calculate_std(values), 3)
        }

    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5

    def _analyze_model_performance(self, metrics: List[AnalysisMetrics]) -> Dict[str, Any]:
        """Analyze performance by model."""
        model_stats = defaultdict(lambda: {
            "usage_count": 0,
            "avg_confidence": 0.0,
            "avg_risk_score": 0.0,
            "avg_processing_time": 0.0,
            "error_count": 0
        })

        for metric in metrics:
            for model in metric.models_used:
                stats = model_stats[model]
                stats["usage_count"] += 1

                if not metric.error_occurred:
                    # Update averages
                    n = stats["usage_count"]
                    stats["avg_confidence"] = (
                        (stats["avg_confidence"] * (n - 1) + metric.confidence) / n
                    )
                    stats["avg_risk_score"] = (
                        (stats["avg_risk_score"] * (n - 1) + metric.risk_score) / n
                    )
                    stats["avg_processing_time"] = (
                        (stats["avg_processing_time"] * (n - 1) + metric.llm_time) / n
                    )
                else:
                    stats["error_count"] += 1

        # Round values
        for model, stats in model_stats.items():
            for key in ["avg_confidence", "avg_risk_score", "avg_processing_time"]:
                stats[key] = round(stats[key], 3)

        return dict(model_stats)

    def _analyze_errors(self, metrics: List[AnalysisMetrics]) -> Dict[str, Any]:
        """Analyze error patterns."""
        error_types = defaultdict(int)
        total_errors = 0

        for metric in metrics:
            if metric.error_occurred:
                total_errors += 1
                error_type = metric.error_type or "unknown"
                error_types[error_type] += 1

        return {
            "total_errors": total_errors,
            "error_rate": total_errors / max(len(metrics), 1),
            "error_types": dict(error_types),
            "most_common_error": max(error_types.items(), key=lambda x: x[1])[0] if error_types else None
        }

    def _calculate_trends(self) -> Dict[str, Any]:
        """Calculate performance trends."""
        if len(self.metrics_history) < 10:
            return {"status": "insufficient_data"}

        recent = list(self.metrics_history)[-50:]  # Last 50 analyses
        older = list(self.metrics_history)[-100:-50] if len(self.metrics_history) >= 100 else []

        if not older:
            return {"status": "insufficient_historical_data"}

        # Calculate trend indicators
        recent_avg_time = sum(m.total_time for m in recent if not m.error_occurred) / len([m for m in recent if not m.error_occurred])
        older_avg_time = sum(m.total_time for m in older if not m.error_occurred) / len([m for m in older if not m.error_occurred])

        recent_avg_confidence = sum(m.confidence for m in recent if not m.error_occurred) / len([m for m in recent if not m.error_occurred])
        older_avg_confidence = sum(m.confidence for m in older if not m.error_occurred) / len([m for m in older if not m.error_occurred])

        return {
            "response_time_trend": "improving" if recent_avg_time < older_avg_time else "degrading",
            "confidence_trend": "improving" if recent_avg_confidence > older_avg_confidence else "degrading",
            "response_time_change": round(((recent_avg_time - older_avg_time) / older_avg_time) * 100, 1),
            "confidence_change": round(((recent_avg_confidence - older_avg_confidence) / older_avg_confidence) * 100, 1)
        }

    def _count_recent_analyses(self, seconds: int) -> int:
        """Count analyses in the last N seconds."""
        cutoff = datetime.now() - timedelta(seconds=seconds)
        cutoff_str = cutoff.isoformat()

        return sum(1 for m in self.metrics_history if m.timestamp >= cutoff_str)

    def _assess_system_health(self, recent_metrics: List[AnalysisMetrics]) -> Dict[str, str]:
        """Assess overall system health."""
        if not recent_metrics:
            return {"status": "unknown", "message": "No recent data"}

        error_rate = sum(1 for m in recent_metrics if m.error_occurred) / len(recent_metrics)
        avg_response_time = sum(m.total_time for m in recent_metrics if not m.error_occurred) / max(len([m for m in recent_metrics if not m.error_occurred]), 1)
        avg_confidence = sum(m.confidence for m in recent_metrics if not m.error_occurred) / max(len([m for m in recent_metrics if not m.error_occurred]), 1)

        # Health assessment
        health_issues = []

        if error_rate > 0.1:  # More than 10% error rate
            health_issues.append("high_error_rate")

        if avg_response_time > 30:  # More than 30 seconds average
            health_issues.append("slow_response_time")

        if avg_confidence < 0.6:  # Low average confidence
            health_issues.append("low_confidence")

        if not health_issues:
            return {"status": "healthy", "message": "All systems operating normally"}
        elif len(health_issues) == 1:
            return {"status": "warning", "message": f"Minor issue detected: {health_issues[0]}"}
        else:
            return {"status": "degraded", "message": f"Multiple issues detected: {', '.join(health_issues)}"}

    def export_metrics(self, format: str = "json") -> str:
        """Export metrics in specified format."""
        with self.lock:
            if format == "json":
                return json.dumps([asdict(m) for m in self.metrics_history], indent=2)
            else:
                raise ValueError(f"Unsupported export format: {format}")

    def clear_metrics(self):
        """Clear all collected metrics."""
        with self.lock:
            self.metrics_history.clear()
            self.error_counts.clear()
            self.model_performance.clear()
            self._reset_realtime_stats()
            logger.info("All metrics cleared")


# Global performance monitor instance
_performance_monitor = None


def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor instance."""
    global _performance_monitor
    if _performance_monitor is None:
        _performance_monitor = PerformanceMonitor()
    return _performance_monitor


def record_analysis_metrics(session_id: str, total_time: float, stt_time: float,
                           llm_time: float, trust_calc_time: float, voice_auth_time: float,
                           transcript_length: int, models_used: List[str], ensemble_enabled: bool,
                           risk_score: float, confidence: float, uncertainty: float,
                           consensus_score: float, pattern_count: int, high_severity_patterns: int,
                           error_occurred: bool = False, error_type: Optional[str] = None):
    """Convenience function to record analysis metrics."""
    metrics = AnalysisMetrics(
        timestamp=datetime.now().isoformat(),
        session_id=session_id,
        total_time=total_time,
        stt_time=stt_time,
        llm_time=llm_time,
        trust_calc_time=trust_calc_time,
        voice_auth_time=voice_auth_time,
        transcript_length=transcript_length,
        models_used=models_used,
        ensemble_enabled=ensemble_enabled,
        risk_score=risk_score,
        confidence=confidence,
        uncertainty=uncertainty,
        consensus_score=consensus_score,
        pattern_count=pattern_count,
        high_severity_patterns=high_severity_patterns,
        error_occurred=error_occurred,
        error_type=error_type
    )

    get_performance_monitor().record_analysis(metrics)