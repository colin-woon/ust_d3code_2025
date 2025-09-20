/**
 * React hook for managing model predictions
 */
import { useState, useCallback, useMemo } from 'react';
import { apiClient, PredictionResult, BatchPredictionResult, ModelInfo } from '@/services/apiClient';

export interface ModelState {
  confidence: number;
  prediction: 'REAL' | 'FAKE' | 'PROCESSING' | 'READY';
  isRunning: boolean;
  error?: string;
  processingTime?: number;
  isMock?: boolean;
  // Add model details
  name?: string;
  params?: string;
  size?: string;
}

export interface TimingInfo {
  total_time: number;
  preprocessing_time: number;
  inference_time: number;
  overhead_time: number;
}

export interface UseModelReturn {
  classicalData: ModelState;
  quantumData: ModelState;
  isBackendHealthy: boolean;
  timingInfo?: TimingInfo;
  runSinglePrediction: (modelType: 'classical' | 'quantum') => Promise<void>;
  runBothPredictions: (audioFile: File) => Promise<void>;
  runDemoPredict: () => Promise<void>;
  checkBackendHealth: () => Promise<void>;
  resetStates: () => void;
}

const initialState: ModelState = {
  confidence: 0,
  prediction: 'READY',
  isRunning: false,
};

export const useModel = (): UseModelReturn => {
  const [classicalData, setClassicalData] = useState<ModelState>(initialState);
  const [quantumData, setQuantumData] = useState<ModelState>(initialState);
  const [isBackendHealthy, setIsBackendHealthy] = useState(false);
  const [currentAudioFile, setCurrentAudioFile] = useState<File | null>(null);
  const [timingInfo, setTimingInfo] = useState<TimingInfo | undefined>();

  const updateModelState = useCallback((
    modelType: 'classical' | 'quantum',
    updates: Partial<ModelState>
  ) => {
    const setter = modelType === 'classical' ? setClassicalData : setQuantumData;
    setter(prev => ({ ...prev, ...updates }));
  }, []);

  const checkBackendHealth = useCallback(async () => {
    try {
      await apiClient.healthCheck();
      setIsBackendHealthy(true);
      // Fetch model info if backend is healthy
      const models = await apiClient.getModels();
      if (models.classical) {
        updateModelState('classical', {
          name: models.classical.name,
          params: models.classical.params,
          size: models.classical.size
        });
      }
      if (models.quantum) {
        updateModelState('quantum', {
          name: models.quantum.name,
          params: models.quantum.params,
          size: models.quantum.size
        });
      }
    } catch (error) {
      console.warn('Backend not available:', error);
      setIsBackendHealthy(false);
    }
  }, [updateModelState]);

  const runBothPredictions = useCallback(async (audioFile: File) => {
    setCurrentAudioFile(audioFile);
    // Set both models to running state
	updateModelState('classical', { isRunning: true, prediction: 'PROCESSING', error: undefined });
    updateModelState('quantum', { isRunning: true, prediction: 'PROCESSING', error: undefined });

    try {
      const results: BatchPredictionResult = await apiClient.predictBoth(audioFile);
      
      // Store timing information
      setTimingInfo(results.timing);
      
      // Update classical model using the helper
      if (results.classical) {
        updateModelState('classical', {
          confidence: results.classical.confidence,
          prediction: results.classical.prediction,
          isRunning: false,
          processingTime: results.classical.processing_time,
          isMock: results.classical.mock,
          error: undefined,
        });
      }

      // Update quantum model using the helper
      if (results.quantum) {
        updateModelState('quantum', {
          confidence: results.quantum.confidence,
          prediction: results.quantum.prediction,
          isRunning: false,
          processingTime: results.quantum.processing_time,
          isMock: results.quantum.mock,
          error: undefined,
        });
      }

    } catch (error) {
		console.error('Batch prediction error:', error);
		const errorMessage = error instanceof Error ? error.message : 'Prediction failed';
		// Clear timing info on error
		setTimingInfo(undefined);
		// Use the helper to set error state
		updateModelState('classical', { isRunning: false, prediction: 'READY', error: errorMessage });
		updateModelState('quantum', { isRunning: false, prediction: 'READY', error: errorMessage });
	  }
	}, [updateModelState]);

  const runSinglePrediction = useCallback(async (modelType: 'classical' | 'quantum') => {
    if (!currentAudioFile) {
      console.warn("No audio file to run prediction on.");
      // Optionally, show a toast notification to the user
      return;
    }

    updateModelState(modelType, {
      isRunning: true,
      prediction: 'PROCESSING',
      error: undefined,
    });

    try {
      const result: PredictionResult = await apiClient.predict(currentAudioFile, modelType);
      updateModelState(modelType, {
        confidence: result.confidence,
        prediction: result.prediction,
        isRunning: false,
        processingTime: result.processing_time,
        isMock: result.mock,
        error: undefined,
      });
    } catch (error) {
      console.error(`${modelType} prediction error:`, error);
      updateModelState(modelType, {
        isRunning: false,
        prediction: 'READY',
        error: error instanceof Error ? error.message : 'Prediction failed',
      });
    }
  }, [currentAudioFile, updateModelState]);

  const runDemoPredict = useCallback(async () => {
    const mockAudioFile = apiClient.createMockAudioFile();
    await runBothPredictions(mockAudioFile);
  }, [runBothPredictions]);

  const resetStates = useCallback(() => {
    setClassicalData(initialState);
    setQuantumData(initialState);
    setTimingInfo(undefined);
  }, []);

  return useMemo(() => ({
    classicalData,
    quantumData,
    isBackendHealthy,
    timingInfo,
    runSinglePrediction,
    runBothPredictions,
    runDemoPredict,
    checkBackendHealth,
    resetStates,
  }), [
    classicalData,
    quantumData,
    isBackendHealthy,
    timingInfo,
    runSinglePrediction,
    runBothPredictions,
    runDemoPredict,
    checkBackendHealth,
    resetStates,
  ]);
};
