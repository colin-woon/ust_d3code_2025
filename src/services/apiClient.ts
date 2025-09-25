/**
 * QuantumBaes API Client
 * Simple service to communicate with the Flask backend
 */

import { GuardianResult, GuardianHealthStatus, SystemMetrics } from '../types/guardian';

const API_BASE_URL = 'http://localhost:5000';

// Backend response interface
interface BackendPredictionResult {
  prediction: 'Real' | 'Fake';
  confidence: {
    fake_percentage: number;
    real_percentage: number;
  };
  segment_predictions?: string[];
  processing_time: number;
  model_type: string;
  model_name: string;
  mock?: boolean;
  error?: string;
}

// Frontend interface (what the UI expects)
export interface PredictionResult {
  confidence: number;
  prediction: 'REAL' | 'FAKE';
  processing_time: number;
  model_type: string;
  model_name: string;
  mock?: boolean;
  error?: string;
  segment_predictions?: string[];
}

export interface BatchPredictionResult {
  classical?: PredictionResult;
  quantum?: PredictionResult;
  timing: {
    total_time: number;
    preprocessing_time: number;
    inference_time: number;
    overhead_time: number;
  };
  metadata: {
    filename: string;
    models_run: number;
    timestamp: number;
  };
}

export interface ModelInfo {
  name: string;
  params: string;
  size: string;
  path: string;
  loaded: boolean;
  exists: boolean;
}

export interface ModelsResponse {
  [key: string]: ModelInfo;
}

export interface HealthResponse {
  status: string;
  message: string;
  models_loaded: {
    [key: string]: boolean;
  };
}

export interface TrainingHistory {
  train_loss: number[];
  train_acc: number[];
  val_loss: number[];
  val_acc: number[];
}

export interface TrainingHistoryResponse {
  classical?: TrainingHistory;
  quantum?: TrainingHistory;
}

class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  /**
   * Transform backend response to frontend format
   */
  private transformPredictionResult(backendResult: BackendPredictionResult): PredictionResult {
    // Convert confidence object to single number
    // For fake audio, use fake_percentage; for real audio, use real_percentage
    const confidence = backendResult.prediction === 'Fake'
      ? backendResult.confidence.fake_percentage
      : backendResult.confidence.real_percentage;

    return {
      confidence: Math.round(confidence),
      prediction: backendResult.prediction.toUpperCase() as 'REAL' | 'FAKE',
      processing_time: backendResult.processing_time,
      model_type: backendResult.model_type,
      model_name: backendResult.model_name,
      mock: backendResult.mock,
      error: backendResult.error,
      segment_predictions: backendResult.segment_predictions,
    };
  }

  /**
   * Health check - verify backend is running
   */
  async healthCheck(): Promise<HealthResponse> {
    const response = await fetch(`${this.baseUrl}/`);
    if (!response.ok) {
      throw new Error(`Health check failed: ${response.statusText}`);
    }
    return response.json();
  }

  /**
   * Get information about available models
   */
  async getModels(): Promise<ModelsResponse> {
    const response = await fetch(`${this.baseUrl}/models`);
    if (!response.ok) {
      throw new Error(`Failed to fetch models: ${response.statusText}`);
    }
    return response.json();
  }

  /**
   * Get training history for both models
   */
  async getTrainingHistory(): Promise<TrainingHistoryResponse> {
    const response = await fetch(`${this.baseUrl}/training-history`);
    if (!response.ok) {
      throw new Error(`Failed to fetch training history: ${response.statusText}`);
    }
    return response.json();
  }

  /**
   * Predict using a single model (classical or quantum)
   */
  async predict(audioFile: File, modelType: 'classical' | 'quantum'): Promise<PredictionResult> {
    const formData = new FormData();
    formData.append('audio', audioFile);

    const response = await fetch(`${this.baseUrl}/predict/${modelType}`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error(`Prediction failed: ${errorData.error || response.statusText}`);
    }

    const backendResult: BackendPredictionResult = await response.json();
    return this.transformPredictionResult(backendResult);
  }

  /**
   * Predict using both models for comparison
   */
  async predictBoth(audioFile: File): Promise<BatchPredictionResult> {
    const formData = new FormData();
    formData.append('audio', audioFile);

    const response = await fetch(`${this.baseUrl}/predict/both`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error(`Batch prediction failed: ${errorData.error || response.statusText}`);
    }

    const backendResponse = await response.json();

    // Handle the new response structure
    const result: BatchPredictionResult = {
      timing: backendResponse.timing,
      metadata: backendResponse.metadata,
    };

    // Transform model results if they exist
    if (backendResponse.models?.classical) {
      result.classical = this.transformPredictionResult(backendResponse.models.classical);
    }

    if (backendResponse.models?.quantum) {
      result.quantum = this.transformPredictionResult(backendResponse.models.quantum);
    }

    return result;
  }

  /**
   * Create a mock audio file for demo purposes
   */
  createMockAudioFile(): File {
    // Create a simple WAV file with silence
    const sampleRate = 16000;
    const duration = 2; // 2 seconds
    const numSamples = sampleRate * duration;

    // Create WAV header
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    // WAV header
    const writeString = (offset: number, string: string) => {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + numSamples * 2, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, 'data');
    view.setUint32(40, numSamples * 2, true);

    // Fill with silence (or add some noise for demo)
    for (let i = 0; i < numSamples; i++) {
      const noise = (Math.random() - 0.5) * 0.1; // Very quiet noise
      view.setInt16(44 + i * 2, noise * 32767, true);
    }

    const blob = new Blob([buffer], { type: 'audio/wav' });
    return new File([blob], 'demo_audio.wav', { type: 'audio/wav' });
  }

  /**
   * Analyze conversation for scam patterns using Guardian (Updated for Privacy-Preserving Pipeline)
   */
  async analyzeConversation(audioFile: File): Promise<GuardianResult> {
    const formData = new FormData();
    formData.append('audio', audioFile);

    const response = await fetch(`${this.baseUrl}/api/guardian/analyze`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error(`Guardian analysis failed: ${errorData.error || errorData.details || response.statusText}`);
    }

    const result = await response.json();

    // Transform response to ensure compatibility
    return {
      session_id: result.session_id || 'unknown',
      status: result.status || 'success',
      processing_time: result.processing_time || 0,

      // Trust metrics
      trust_score: result.trust_score || 0,
      confidence: result.confidence || 0,
      risk_level: result.risk_level || 'medium',
      voice_auth_score: result.voice_auth_score || 0,
      content_risk_score: result.content_risk_score || 0,

      // Transcript data
      transcript: result.transcript || '',
      transcript_segments: result.transcript_segments || [],

      // Analysis results
      analysis: result.analysis || {
        risk_score: result.content_risk_score || 0,
        confidence: result.confidence || 0,
        reasoning: 'Analysis completed'
      },
      patterns: result.patterns || [],
      red_flags: result.red_flags || [],
      legitimacy_indicators: result.legitimacy_indicators || [],

      // Privacy information
      privacy_protected: result.privacy_protected || false,
      pii_detected: result.pii_detected || 0,

      // Pipeline metadata
      stages_completed: result.stages_completed || [],
      warnings: result.warnings || [],
      errors: result.errors || []
    };
  }

  /**
   * Check health status of Guardian services (Updated for new architecture)
   */
  async checkGuardianHealth(): Promise<GuardianHealthStatus> {
    const response = await fetch(`${this.baseUrl}/api/guardian/health`);

    // Parse response even if not healthy (503)
    const data = await response.json();

    // Transform to expected format
    return {
      status: data.status || 'critical',
      system: data.system || {
        pipeline_status: data.status || 'unknown',
        components: data.system?.components || {},
        configuration: data.configuration || {
          status: 'unknown',
          ollama_models: [],
          gemini_models: [],
          privacy_enabled: false,
          pipeline_enabled: false,
          cloud_preferred: false,
          validation_issues: []
        },
        performance: data.performance || {
          pipeline: {
            total_requests: 0,
            successful_requests: 0,
            failed_requests: 0,
            privacy_protected_requests: 0,
            avg_processing_time: 0
          }
        }
      },
      configuration: data.configuration || {
        status: 'unknown',
        validation_issues: []
      },
      timestamp: data.timestamp || Date.now() / 1000
    };
  }

  /**
   * Get Guardian performance metrics
   */
  async getGuardianMetrics(): Promise<SystemMetrics> {
    const response = await fetch(`${this.baseUrl}/api/guardian/performance`);

    if (!response.ok) {
      throw new Error(`Failed to fetch Guardian metrics: ${response.statusText}`);
    }

    return response.json();
  }

  /**
   * Export Guardian performance metrics
   */
  async exportGuardianMetrics(): Promise<Blob> {
    const response = await fetch(`${this.baseUrl}/api/guardian/performance/export`);

    if (!response.ok) {
      throw new Error(`Failed to export Guardian metrics: ${response.statusText}`);
    }

    return response.blob();
  }

  /**
   * Clear Guardian performance metrics (admin function)
   */
  async clearGuardianMetrics(): Promise<{ status: string; message: string }> {
    const response = await fetch(`${this.baseUrl}/api/guardian/performance/clear`, {
      method: 'POST'
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error(`Failed to clear Guardian metrics: ${errorData.error || response.statusText}`);
    }

    return response.json();
  }

  /**
   * Analyze text directly (for testing LLM without STT)
   */
  async analyzeText(text: string): Promise<GuardianResult> {
    const response = await fetch(`${this.baseUrl}/api/guardian/analyze-text`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error(`Guardian text analysis failed: ${errorData.error || response.statusText}`);
    }

    return response.json();
  }
}

// Export singleton instance
export const apiClient = new ApiClient();

// Export class for custom instances
export default ApiClient;
