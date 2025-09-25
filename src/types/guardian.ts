/**
 * TypeScript interfaces for Guardian feature - Updated for Privacy-Preserving Pipeline
 */

export interface TranscriptSegment {
  id?: number;
  start: number;
  end: number;
  text: string;
  confidence: number;
}

export interface ScamPattern {
  type: string;
  evidence: string;
  severity: 'low' | 'medium' | 'high';
  explanation: string;
  confidence: number;
}

export interface TrustMetrics {
  trust_score: number;
  confidence: number;
  uncertainty: number;
  risk_level: 'very_low' | 'low' | 'medium' | 'high' | 'very_high';
  voice_component: number;
  content_component: number;
  voice_auth_score: number;
  content_risk_score: number;
  explanation: string;
}

export interface AnalysisResult {
  risk_score: number;
  confidence: number;
  reasoning: string;
}

export interface PipelineStageResult {
  stage: string;
  success: boolean;
  processing_time: number;
  error?: string;
  warnings?: string[];
}

// New comprehensive Guardian result from privacy-preserving pipeline
export interface GuardianResult {
  // Session and status
  session_id: string;
  status: 'success' | 'partial_success' | 'failure';
  processing_time: number;

  // Trust metrics (main results)
  trust_score: number;
  confidence: number;
  risk_level: 'very_low' | 'low' | 'medium' | 'high' | 'very_high';
  voice_auth_score: number;
  content_risk_score: number;

  // Transcript data
  transcript: string;
  transcript_segments: TranscriptSegment[];

  // Analysis results
  analysis: AnalysisResult;
  patterns: ScamPattern[];
  red_flags: string[];
  legitimacy_indicators: string[];

  // Privacy information
  privacy_protected: boolean;
  pii_detected: number;

  // Pipeline metadata
  stages_completed: string[];
  warnings: string[];
  errors: string[];
}

// Health status for the new architecture
export interface ComponentHealth {
  status: 'healthy' | 'unhealthy' | 'disabled' | 'not_initialized';
  details?: Record<string, any>;
  error?: string;
}

export interface GuardianHealthStatus {
  status: 'healthy' | 'degraded' | 'critical';
  system: {
    pipeline_status: string;
    components: {
      stt?: ComponentHealth;
      privacy_filter?: ComponentHealth;
      analyzer?: ComponentHealth;
    };
    configuration: {
      status: string;
      ollama_models: string[];
      gemini_models: string[];
      privacy_enabled: boolean;
      pipeline_enabled: boolean;
      cloud_preferred: boolean;
      validation_issues: string[];
    };
    performance: {
      pipeline: {
        total_requests: number;
        successful_requests: number;
        failed_requests: number;
        privacy_protected_requests: number;
        avg_processing_time: number;
      };
    };
  };
  configuration: {
    status: string;
    validation_issues: string[];
  };
  timestamp: number;
}

// Performance metrics
export interface PerformanceMetrics {
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  avg_processing_time: number;
  privacy_protected_requests: number;
}

export interface SystemMetrics {
  pipeline: PerformanceMetrics;
  analyzer?: {
    ensemble: PerformanceMetrics & {
      local_analyses: number;
      cloud_analyses: number;
      fallback_uses: number;
      early_exits: number;
    };
    providers: Record<string, any>;
  };
  privacy_filter?: Record<string, any>;
}

// Extended interfaces for rich UI features
export interface GuardianMetadata {
  filename: string;
  language: string;
  timestamp: number;
  processing_stages: {
    [stage: string]: {
      duration: number;
      success: boolean;
      error?: string;
    };
  };
}

// Legacy interfaces for backward compatibility
export interface DetectedPattern extends ScamPattern {}

export interface GuardianProcessingTime {
  stt_time: number;
  voice_auth_time: number;
  llm_time: number;
  total_time: number;
}

// Export types for components
export type RiskLevel = 'very_low' | 'low' | 'medium' | 'high' | 'very_high';
export type PatternSeverity = 'low' | 'medium' | 'high';
export type PipelineStatus = 'success' | 'partial_success' | 'failure';
export type ComponentStatus = 'healthy' | 'unhealthy' | 'disabled' | 'not_initialized';