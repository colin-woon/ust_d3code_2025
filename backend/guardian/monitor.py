"""
Simple Performance Monitor for QuantumBaes Guardian System.
Tracks metrics and provides monitoring capabilities.
"""

import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class AnalysisMetrics:
    """Metrics for a single analysis operation."""
    timestamp: float
    processing_time: float
    stage_times: Dict[str, float] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None
    privacy_protected: bool = False
    pii_count: int = 0
    provider_used: Optional[str] = None
    risk_score: float = 0.0
    confidence: float = 0.0


@dataclass
class SystemMetrics:
    """Aggregated system metrics."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_processing_time: float = 0.0
    privacy_protected_requests: int = 0
    provider_usage: Dict[str, int] = field(default_factory=dict)
    error_counts: Dict[str, int] = field(default_factory=dict)
    uptime_seconds: float = 0.0


class PerformanceMonitor:
    """
    Simple performance monitor for tracking Guardian system metrics.
    Thread-safe and lightweight.
    """

    def __init__(self, retention_hours: int = 24):
        """Initialize performance monitor."""
        self.retention_hours = retention_hours
        self.start_time = time.time()

        # Thread-safe storage
        self._lock = threading.Lock()
        self._metrics = deque(maxlen=10000)  # Keep last 10k requests
        self._system_metrics = SystemMetrics()

        # Recent metrics for quick access (last hour)
        self._recent_metrics = deque(maxlen=1000)

        logger.info(f"Performance monitor initialized (retention: {retention_hours}h)")

    def record_analysis(self, metrics: AnalysisMetrics):
        """Record analysis metrics."""
        with self._lock:
            # Add to main storage
            self._metrics.append(metrics)

            # Add to recent storage
            self._recent_metrics.append(metrics)

            # Update system metrics
            self._system_metrics.total_requests += 1

            if metrics.success:
                self._system_metrics.successful_requests += 1

                # Update average processing time
                total_successful = self._system_metrics.successful_requests
                current_avg = self._system_metrics.avg_processing_time
                self._system_metrics.avg_processing_time = (
                    (current_avg * (total_successful - 1) + metrics.processing_time) / total_successful
                )
            else:
                self._system_metrics.failed_requests += 1
                if metrics.error:
                    error_type = type(metrics.error).__name__ if isinstance(metrics.error, Exception) else str(metrics.error)
                    self._system_metrics.error_counts[error_type] = self._system_metrics.error_counts.get(error_type, 0) + 1

            # Update privacy metrics
            if metrics.privacy_protected:
                self._system_metrics.privacy_protected_requests += 1

            # Update provider usage
            if metrics.provider_used:
                self._system_metrics.provider_usage[metrics.provider_used] = (
                    self._system_metrics.provider_usage.get(metrics.provider_used, 0) + 1
                )

            # Update uptime
            self._system_metrics.uptime_seconds = time.time() - self.start_time

            # Clean old metrics
            self._cleanup_old_metrics()

    def get_current_metrics(self) -> SystemMetrics:
        """Get current system metrics."""
        with self._lock:
            return SystemMetrics(
                total_requests=self._system_metrics.total_requests,
                successful_requests=self._system_metrics.successful_requests,
                failed_requests=self._system_metrics.failed_requests,
                avg_processing_time=self._system_metrics.avg_processing_time,
                privacy_protected_requests=self._system_metrics.privacy_protected_requests,
                provider_usage=self._system_metrics.provider_usage.copy(),
                error_counts=self._system_metrics.error_counts.copy(),
                uptime_seconds=time.time() - self.start_time
            )

    def get_recent_metrics(self, minutes: int = 60) -> List[AnalysisMetrics]:
        """Get metrics from the last N minutes."""
        cutoff_time = time.time() - (minutes * 60)

        with self._lock:
            return [m for m in self._recent_metrics if m.timestamp >= cutoff_time]

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        with self._lock:
            current_metrics = self.get_current_metrics()
            recent_metrics = self.get_recent_metrics(60)

            # Calculate recent performance
            recent_successful = sum(1 for m in recent_metrics if m.success)
            recent_total = len(recent_metrics)
            recent_avg_time = sum(m.processing_time for m in recent_metrics) / max(recent_total, 1)

            # Calculate success rates
            overall_success_rate = (
                current_metrics.successful_requests / max(current_metrics.total_requests, 1)
            )
            recent_success_rate = recent_successful / max(recent_total, 1)

            # Privacy statistics
            privacy_rate = (
                current_metrics.privacy_protected_requests / max(current_metrics.total_requests, 1)
            )

            return {
                "system": {
                    "uptime_hours": current_metrics.uptime_seconds / 3600,
                    "total_requests": current_metrics.total_requests,
                    "success_rate": overall_success_rate,
                    "avg_processing_time": current_metrics.avg_processing_time,
                    "privacy_protection_rate": privacy_rate
                },
                "recent_performance": {
                    "requests_last_hour": recent_total,
                    "success_rate_last_hour": recent_success_rate,
                    "avg_time_last_hour": recent_avg_time
                },
                "provider_usage": current_metrics.provider_usage,
                "error_summary": current_metrics.error_counts,
                "stage_performance": self._calculate_stage_performance(),
                "timestamps": {
                    "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
                    "current_time": datetime.now().isoformat()
                }
            }

    def _calculate_stage_performance(self) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics for each pipeline stage."""
        stage_stats = defaultdict(list)

        # Collect stage times from recent metrics
        for metrics in list(self._recent_metrics):
            for stage, stage_time in metrics.stage_times.items():
                stage_stats[stage].append(stage_time)

        # Calculate statistics for each stage
        stage_performance = {}
        for stage, times in stage_stats.items():
            if times:
                stage_performance[stage] = {
                    "avg_time": sum(times) / len(times),
                    "min_time": min(times),
                    "max_time": max(times),
                    "requests": len(times)
                }

        return stage_performance

    def _cleanup_old_metrics(self):
        """Remove metrics older than retention period."""
        if not self._metrics:
            return

        cutoff_time = time.time() - (self.retention_hours * 3600)

        # Clean main metrics
        while self._metrics and self._metrics[0].timestamp < cutoff_time:
            self._metrics.popleft()

        # Clean recent metrics (keep last hour)
        recent_cutoff = time.time() - 3600
        while self._recent_metrics and self._recent_metrics[0].timestamp < recent_cutoff:
            self._recent_metrics.popleft()

    def export_metrics(self, format: str = "json") -> str:
        """Export metrics in specified format."""
        if format.lower() != "json":
            raise ValueError("Only JSON format is currently supported")

        with self._lock:
            export_data = {
                "export_timestamp": datetime.now().isoformat(),
                "system_metrics": {
                    "total_requests": self._system_metrics.total_requests,
                    "successful_requests": self._system_metrics.successful_requests,
                    "failed_requests": self._system_metrics.failed_requests,
                    "avg_processing_time": self._system_metrics.avg_processing_time,
                    "privacy_protected_requests": self._system_metrics.privacy_protected_requests,
                    "provider_usage": self._system_metrics.provider_usage,
                    "error_counts": self._system_metrics.error_counts,
                    "uptime_seconds": self._system_metrics.uptime_seconds
                },
                "recent_analysis_data": [
                    {
                        "timestamp": m.timestamp,
                        "processing_time": m.processing_time,
                        "success": m.success,
                        "privacy_protected": m.privacy_protected,
                        "pii_count": m.pii_count,
                        "provider_used": m.provider_used,
                        "risk_score": m.risk_score,
                        "confidence": m.confidence,
                        "error": m.error
                    }
                    for m in list(self._recent_metrics)
                ]
            }

        return json.dumps(export_data, indent=2)

    def clear_metrics(self):
        """Clear all metrics (useful for testing)."""
        with self._lock:
            self._metrics.clear()
            self._recent_metrics.clear()
            self._system_metrics = SystemMetrics()
            self.start_time = time.time()

    def get_health_status(self) -> Dict[str, Any]:
        """Get health status based on recent performance."""
        recent_metrics = self.get_recent_metrics(30)  # Last 30 minutes

        if not recent_metrics:
            return {
                "status": "idle",
                "message": "No recent activity",
                "details": {}
            }

        # Calculate health indicators
        recent_failures = sum(1 for m in recent_metrics if not m.success)
        failure_rate = recent_failures / len(recent_metrics)
        avg_response_time = sum(m.processing_time for m in recent_metrics) / len(recent_metrics)

        # Determine health status
        if failure_rate > 0.5:
            status = "critical"
            message = f"High failure rate: {failure_rate:.1%}"
        elif failure_rate > 0.2:
            status = "degraded"
            message = f"Elevated failure rate: {failure_rate:.1%}"
        elif avg_response_time > 30:
            status = "slow"
            message = f"Slow response times: {avg_response_time:.1f}s avg"
        else:
            status = "healthy"
            message = "System performing normally"

        return {
            "status": status,
            "message": message,
            "details": {
                "recent_requests": len(recent_metrics),
                "failure_rate": failure_rate,
                "avg_response_time": avg_response_time,
                "uptime_hours": (time.time() - self.start_time) / 3600
            }
        }


# Global instance
_performance_monitor = None
_monitor_lock = threading.Lock()


def get_performance_monitor(retention_hours: int = 24) -> PerformanceMonitor:
    """Get global performance monitor instance (singleton)."""
    global _performance_monitor

    with _monitor_lock:
        if _performance_monitor is None:
            _performance_monitor = PerformanceMonitor(retention_hours)

    return _performance_monitor


def record_analysis_metrics(metrics: AnalysisMetrics):
    """Record analysis metrics to global monitor."""
    monitor = get_performance_monitor()
    monitor.record_analysis(metrics)


def create_analysis_metrics(processing_time: float, success: bool = True,
                          error: Optional[str] = None, **kwargs) -> AnalysisMetrics:
    """Helper function to create AnalysisMetrics."""
    return AnalysisMetrics(
        timestamp=time.time(),
        processing_time=processing_time,
        success=success,
        error=error,
        **kwargs
    )