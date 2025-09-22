/**
 * TypeScript interfaces for Guardian feature
 */

export interface TranscriptSegment {
  id?: number;
  start: number;
  end: number;
  text: string;
  confidence: number;
}

export interface DetectedPattern {
  type: string;
  evidence: string;
  severity: 'low' | 'medium' | 'high';
  explanation: string;
}

export interface GuardianProcessingTime {
  stt_time: number;
  voice_auth_time: number;
  llm_time: number;
  total_time: number;
}

export interface GuardianMetadata {
  filename: string;
  stt_confidence: number;
  language: string;
  timestamp: number;
}

export interface GuardianResult {
  transcript: string;
  transcript_segments: TranscriptSegment[];
  trust_score: number;
  voice_auth_score: number;
  content_risk_score: number;
  risk_level: 'low' | 'medium' | 'high';
  explanation: string;
  detected_patterns: DetectedPattern[];
  processing_time: GuardianProcessingTime;
  metadata: GuardianMetadata;
}

export interface GuardianHealthStatus {
  whisper: boolean;
  ollama: boolean;
  trust_calculator: boolean;
  healthy: boolean;
  whisper_error?: string;
  ollama_error?: string;
  trust_calculator_error?: string;
}