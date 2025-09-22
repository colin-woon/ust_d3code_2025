/**
 * QuantumBaes API Client
 * Simple service to communicate with the Flask backend
 */

import { GuardianResult, GuardianHealthStatus } from '../types/guardian';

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
   * Analyze conversation for scam patterns using Guardian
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
      throw new Error(`Guardian analysis failed: ${errorData.error || response.statusText}`);
    }

    return response.json();
  }

  /**
   * Check health status of Guardian services
   */
  async checkGuardianHealth(): Promise<GuardianHealthStatus> {
    const response = await fetch(`${this.baseUrl}/api/guardian/health`);

    // Even if not healthy (503), we still want to get the status details
    const data = await response.json();
    return data;
  }
}

// Export singleton instance
export const apiClient = new ApiClient();

// Export class for custom instances
export default ApiClient;
