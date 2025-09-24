# Performance Optimization Guide for Mixed Local/Cloud LLM Ensemble

## Overview

This guide outlines performance optimization strategies for the QuantumBaes LLM ensemble system with Google Gemini integration. The system must balance accuracy, latency, cost, and reliability across local Ollama models and cloud-based Gemini API.

## Performance Considerations by Model Type

### Local Models (Ollama)
- **Advantages**: Low latency (< 2s), no API costs, no rate limits, offline capability
- **Disadvantages**: Limited model quality, hardware dependent, higher memory usage
- **Optimization Strategy**: Use for initial rapid screening and high-volume analysis

### Cloud Models (Gemini)
- **Advantages**: Higher accuracy, advanced reasoning, no local compute requirements
- **Disadvantages**: Higher latency (2-10s), API costs, rate limits, internet dependency
- **Optimization Strategy**: Use for complex cases and validation of uncertain results

## Core Optimization Strategies

### 1. Intelligent Model Selection

```python
class IntelligentModelSelector:
    """Smart model selection based on context and performance metrics."""
    
    def select_models(self, transcript: str, urgency: str = "normal") -> List[str]:
        """
        Select optimal models based on:
        - Transcript complexity
        - Urgency requirements
        - Model availability
        - Cost constraints
        """
        models = []
        
        # Always start with fast local models
        if urgency in ["high", "realtime"]:
            models = ["gemma3:4b-it-qat"]  # Fastest local model only
        else:
            models = ["gemma3:4b-it-qat", "qwen3:4b"]  # All local models
        
        # Add cloud model based on complexity and confidence
        complexity_score = self._assess_complexity(transcript)
        if complexity_score > 0.7 or urgency == "high_accuracy":
            models.append("gemini-1.5-flash")
        
        return models
    
    def _assess_complexity(self, transcript: str) -> float:
        """Assess transcript complexity to determine if cloud model is needed."""
        complexity_indicators = [
            len(transcript) > 500,  # Long conversations
            "investment" in transcript.lower(),  # Financial complexity
            "legal" in transcript.lower(),  # Legal complexity
            transcript.count("?") > 5,  # Many questions
            len(transcript.split()) > 100  # Word count
        ]
        return sum(complexity_indicators) / len(complexity_indicators)
```

### 2. Adaptive Concurrency Management

```python
class AdaptiveConcurrencyManager:
    """Manages concurrency based on system load and model type."""
    
    def __init__(self):
        self.local_semaphore = threading.Semaphore(3)  # Up to 3 local models
        self.cloud_semaphore = threading.Semaphore(1)  # Only 1 cloud model
        self.current_load = 0
    
    def get_max_workers(self, model_type: str, system_load: float) -> int:
        """Calculate optimal worker count based on system conditions."""
        if model_type == "local":
            base_workers = 3
            # Reduce workers under high load
            return max(1, int(base_workers * (1 - system_load * 0.5)))
        else:  # cloud
            # Always limit cloud requests to prevent rate limiting
            return 1
```

### 3. Response Caching Strategy

```python
class ResponseCache:
    """Cache responses for repeated analysis requests."""
    
    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.access_times = {}
        self.max_size = max_size
    
    def get_cache_key(self, transcript: str, model: str) -> str:
        """Generate cache key from transcript and model."""
        import hashlib
        content = f"{transcript[:200]}_{model}"  # First 200 chars + model
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, transcript: str, model: str) -> Optional[Dict]:
        """Get cached response if available and fresh."""
        key = self.get_cache_key(transcript, model)
        if key in self.cache:
            # Check if cache entry is still fresh (< 1 hour for cloud, < 5 min for local)
            max_age = 3600 if "gemini" in model else 300
            if time.time() - self.access_times[key] < max_age:
                self.access_times[key] = time.time()  # Update access time
                return self.cache[key]
        return None
    
    def set(self, transcript: str, model: str, response: Dict):
        """Cache response with LRU eviction."""
        key = self.get_cache_key(transcript, model)
        
        # Evict oldest entries if at capacity
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.access_times.keys(), key=self.access_times.get)
            del self.cache[oldest_key]
            del self.access_times[oldest_key]
        
        self.cache[key] = response
        self.access_times[key] = time.time()
```

### 4. Progressive Analysis Pipeline

```python
class ProgressiveAnalysisPipeline:
    """Implement progressive analysis with early exit for confident results."""
    
    async def analyze_progressive(self, transcript: str) -> Dict:
        """
        Progressive analysis:
        1. Fast local model screening
        2. Multi-local model consensus (if uncertain)
        3. Cloud model validation (if still uncertain)
        """
        # Stage 1: Fast screening
        result1 = await self.analyze_with_model(transcript, "gemma3:4b-it-qat")
        
        if result1["confidence"] >= 0.8:
            logger.info("High confidence from fast screening, early exit")
            return result1
        
        # Stage 2: Multi-local consensus
        local_results = await self.parallel_local_analysis(transcript)
        consensus_result = self.calculate_consensus(local_results)
        
        if consensus_result["confidence"] >= 0.7 and consensus_result["consensus_score"] >= 0.8:
            logger.info("Strong local consensus achieved")
            return consensus_result
        
        # Stage 3: Cloud validation for uncertain cases
        if self.should_use_cloud_validation(consensus_result):
            cloud_result = await self.analyze_with_model(transcript, "gemini-1.5-flash")
            return self.merge_local_cloud_results(consensus_result, cloud_result)
        
        return consensus_result
```

### 5. Cost Optimization for Cloud APIs

```python
class CostOptimizer:
    """Optimize costs for cloud API usage."""
    
    def __init__(self, daily_budget: float = 10.0):
        self.daily_budget = daily_budget
        self.daily_usage = 0.0
        self.last_reset = time.time()
    
    def can_use_cloud_model(self, estimated_cost: float = 0.01) -> bool:
        """Check if we can afford to use cloud model."""
        self._reset_daily_usage_if_needed()
        return (self.daily_usage + estimated_cost) <= self.daily_budget
    
    def track_usage(self, actual_cost: float):
        """Track actual usage for budget management."""
        self.daily_usage += actual_cost
    
    def _reset_daily_usage_if_needed(self):
        """Reset daily usage at midnight."""
        current_time = time.time()
        if current_time - self.last_reset > 86400:  # 24 hours
            self.daily_usage = 0.0
            self.last_reset = current_time
```

## Implementation Example: Optimized Enhanced Analyzer

```python
class OptimizedEnhancedLLMAnalyzer(EnhancedLLMAnalyzerWithGemini):
    """Enhanced analyzer with performance optimizations."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.model_selector = IntelligentModelSelector()
        self.concurrency_manager = AdaptiveConcurrencyManager()
        self.response_cache = ResponseCache()
        self.cost_optimizer = CostOptimizer(config.get("daily_budget", 10.0))
        self.performance_metrics = PerformanceMetrics()
    
    async def analyze_transcript_optimized(self, transcript: str, 
                                         urgency: str = "normal") -> Tuple[Dict, float]:
        """Optimized analysis with intelligent model selection and caching."""
        start_time = time.time()
        
        # Check cache first
        for model in self.model_selector.select_models(transcript, urgency):
            cached_result = self.response_cache.get(transcript, model)
            if cached_result:
                logger.info(f"Cache hit for model {model}")
                return cached_result, time.time() - start_time
        
        # Progressive analysis based on urgency
        if urgency == "realtime":
            result = await self._realtime_analysis(transcript)
        elif urgency == "high_accuracy":
            result = await self._high_accuracy_analysis(transcript)
        else:
            result = await self._balanced_analysis(transcript)
        
        # Cache successful results
        if result.get("error") is None:
            model_used = result.get("model_used", "unknown")
            self.response_cache.set(transcript, model_used, result)
        
        processing_time = time.time() - start_time
        self.performance_metrics.record_analysis(processing_time, result)
        
        return result, processing_time
    
    async def _realtime_analysis(self, transcript: str) -> Dict:
        """Ultra-fast analysis using only the fastest local model."""
        return await self.analyze_with_single_model(transcript, "gemma3:4b-it-qat")
    
    async def _balanced_analysis(self, transcript: str) -> Dict:
        """Balanced analysis with intelligent cloud usage."""
        # Start with local models
        local_result = await self._parallel_local_analysis(transcript)
        
        # Use cloud model only if needed and budget allows
        if (local_result["confidence"] < 0.7 and 
            self.cost_optimizer.can_use_cloud_model()):
            
            try:
                cloud_result = await self.analyze_with_single_model(
                    transcript, "gemini-1.5-flash"
                )
                self.cost_optimizer.track_usage(0.01)  # Estimate cost
                return self._merge_results(local_result, cloud_result)
            except Exception as e:
                logger.warning(f"Cloud analysis failed: {e}")
                return local_result
        
        return local_result
    
    async def _high_accuracy_analysis(self, transcript: str) -> Dict:
        """High accuracy analysis using all available models."""
        return await self._ensemble_analysis(transcript)
```

## Performance Monitoring and Metrics

```python
class PerformanceMetrics:
    """Track and analyze performance metrics."""
    
    def __init__(self):
        self.metrics = {
            "total_requests": 0,
            "avg_response_time": 0.0,
            "cache_hit_rate": 0.0,
            "model_usage": {},
            "error_rate": 0.0,
            "cost_per_request": 0.0
        }
    
    def record_analysis(self, processing_time: float, result: Dict):
        """Record metrics from an analysis."""
        self.metrics["total_requests"] += 1
        
        # Update average response time
        current_avg = self.metrics["avg_response_time"]
        n = self.metrics["total_requests"]
        self.metrics["avg_response_time"] = ((current_avg * (n-1)) + processing_time) / n
        
        # Track model usage
        model_used = result.get("model_used", "unknown")
        self.metrics["model_usage"][model_used] = self.metrics["model_usage"].get(model_used, 0) + 1
    
    def get_performance_report(self) -> Dict:
        """Generate performance report."""
        return {
            "performance_metrics": self.metrics,
            "recommendations": self._generate_recommendations()
        }
    
    def _generate_recommendations(self) -> List[str]:
        """Generate performance optimization recommendations."""
        recommendations = []
        
        if self.metrics["avg_response_time"] > 5.0:
            recommendations.append("Consider using more local models for faster response")
        
        if self.metrics["cache_hit_rate"] < 0.1:
            recommendations.append("Enable response caching to improve performance")
        
        if self.metrics["error_rate"] > 0.1:
            recommendations.append("Review error handling and model availability")
        
        return recommendations
```

## Configuration Recommendations

### Production Configuration

```yaml
guardian:
  llm_ensemble:
    # Performance-optimized settings
    ensemble_settings:
      consensus_threshold: 0.6          # Balanced threshold
      min_models_required: 1            # Allow single model fallback
      parallel_processing: true         # Enable parallel processing
      early_exit_threshold: 0.8         # Exit early for confident results
      max_parallel_cloud_requests: 1    # Limit cloud concurrency
      local_model_timeout: 15           # Shorter timeout for local
      cloud_model_timeout: 30           # Longer timeout for cloud
    
    # Smart fallback strategy
    fallback_strategy:
      enable_cloud_fallback: true
      cloud_fallback_conditions:
        - "all_local_failed"
        - "low_consensus"
        - "high_uncertainty"
      max_local_attempts: 2
    
    # Performance optimization
    performance:
      enable_caching: true
      cache_size: 1000
      daily_budget: 10.0                # $10 daily budget for cloud APIs
      cost_tracking: true
```

### Development Configuration

```yaml
guardian:
  llm_ensemble:
    # Development-friendly settings
    ensemble_settings:
      consensus_threshold: 0.4          # Lower threshold for testing
      parallel_processing: false        # Sequential for debugging
      max_parallel_cloud_requests: 1    # Conservative cloud usage
    
    performance:
      enable_caching: false             # Disable caching for testing
      daily_budget: 1.0                 # Lower budget for development
```

## Monitoring and Alerting

### Key Metrics to Monitor

1. **Response Time Metrics**
   - Average response time per model type
   - 95th percentile response times
   - Response time trends over time

2. **Reliability Metrics**
   - Model availability rates
   - Error rates by model and error type
   - Circuit breaker activation frequency

3. **Cost Metrics**
   - Daily cloud API costs
   - Cost per analysis request
   - Budget utilization rates

4. **Quality Metrics**
   - Confidence score distributions
   - Consensus score trends
   - Manual validation accuracy

### Alerting Thresholds

```python
ALERT_THRESHOLDS = {
    "avg_response_time": 10.0,          # Alert if > 10 seconds
    "error_rate": 0.15,                 # Alert if > 15% error rate
    "daily_cost": 15.0,                 # Alert if > $15 daily
    "model_availability": 0.8,          # Alert if < 80% availability
    "consensus_score": 0.3              # Alert if < 30% consensus
}
```

This optimization strategy ensures the Gemini integration maintains high performance while controlling costs and providing reliable fallback mechanisms.
