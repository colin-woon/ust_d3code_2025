# Frontend Integration Plan: From Mock Data to Live Models

This document outlines the complete plan to replace all hardcoded mock data in the frontend with live data fetched from the backend API.

## Part 1: Implementing Live Model Information (Completed)

This section, which covers fetching and displaying model details (name, parameters, size) from the backend's `/models` endpoint, has been successfully implemented.

---

## Part 2: Activating UI Controls

**Goal**: To make the "Upload Audio" and "Run Demo" buttons fully functional for running predictions on both models, and to connect the individual "Run" buttons on each `ModelPanel` to trigger single-model predictions on the *same* uploaded audio file.

### Step 2.1: Add State for the Uploaded Audio File (`src/hooks/useModel.ts`)

To allow individual models to be re-run, we first need to store the most recently uploaded audio file in our main state hook.

1.  **Add New State**: In `src/hooks/useModel.ts`, add a state variable to hold the current audio file.

```typescript
// src/hooks/useModel.ts

// 1. Add ModelInfo to import
import { apiClient, PredictionResult, BatchPredictionResult, ModelInfo } from '@/services/apiClient';

export interface ModelState {
  // ... existing properties
  // 2. Add model details
  name?: string;
  params?: string;
  size?: string;
}

// ...

export const useModel = (): UseModelReturn => {
  const [classicalData, setClassicalData] = useState<ModelState>(initialState);
  const [quantumData, setQuantumData] = useState<ModelState>(initialState);
  const [isBackendHealthy, setIsBackendHealthy] = useState(false);
  const [currentAudioFile, setCurrentAudioFile] = useState<File | null>(null); // <-- ADD THIS

  // ...
```

### Step 2.2: Update Prediction Logic to Use State (`src/hooks/useModel.ts`)

Next, we'll modify the prediction functions to use this new state.

1.  **Update `runBothPredictions`**: This function, called by the "Upload" button, will now also save the uploaded file to our new state variable.
2.  **Create `runSinglePrediction`**: This new function will be called by the individual "Run" buttons in each `ModelPanel`. It will check if an audio file exists in the state and run a prediction on it for a single specified model.

```typescript
// src/hooks/useModel.ts

// 1. Add ModelInfo to import
import { apiClient, PredictionResult, BatchPredictionResult, ModelInfo } from '@/services/apiClient';

export interface ModelState {
  // ... existing properties
  // 2. Add model details
  name?: string;
  params?: string;
  size?: string;
}

// ...

export const useModel = (): UseModelReturn => {
  // ... existing states

  const checkBackendHealth = useCallback(async () => {
    try {
      await apiClient.healthCheck();
      setIsBackendHealthy(true);

      // 3. Fetch model info if backend is healthy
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

  // ADD THIS NEW FUNCTION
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

  // ... rest of the hook
};
```

### Step 2.3: Connect the `ModelPanel` "Run" Buttons

Now we'll connect the UI in the `ModelPanel` to our new `runSinglePrediction` function.

1.  **Update `Index.tsx`**: Pass the new `runSinglePrediction` function down to each `ModelPanel` component.
2.  **Update `ModelPanel.tsx`**: Add an `onRun` prop and call it when the "Run" button is clicked.

```tsx
// src/pages/Index.tsx

            {/* Model Comparison Panels */}
            <div className="grid lg:grid-cols-2 gap-6">
              <ModelPanel
                type="classical"
                modelName={classicalData.name || "Classical CNN"}
                params={classicalData.params || "N/A"}
                size={classicalData.size || "N/A"}
                onRun={() => runSinglePrediction('classical')} // <-- Pass handler
                // ... other props
              />

              <ModelPanel
                type="quantum"
                modelName={quantumData.name || "Quantum-Hybrid CNN"}
                params={quantumData.params || "N/A"}
                size={quantumData.size || "N/A"}
                onRun={() => runSinglePrediction('quantum')} // <-- Pass handler
                // ... other props
              />
            </div>

            {/* Central Visualization */}
            <VisualizationPanel
              classicalParams={classicalData.params}
              quantumParams={quantumData.params}
            />
// ...
```

```tsx
// src/components/ModelPanel.tsx
interface ModelPanelProps {
  // ... other props
  onRun: () => void; // <-- Add onRun prop
}

export const ModelPanel = memo(({
  // ... other props
  onRun,
}: ModelPanelProps) => {
  // ...

        <div className="flex space-x-2">
          <Button
            size="sm"
            variant={isQuantum ? "secondary" : "default"}
            onClick={onRun} // <-- Use the new prop
            disabled={isRunning} // Use the global isRunning state
            className="flex-1"
          >
            {isRunning ? (
              <Activity className="w-4 h-4 mr-2 animate-spin" />
            ) : (
              <Play className="w-4 h-4 mr-2" />
            )}
            Run
          </Button>
// ...
```

---

## Part 3: Plan for Live Training Visualizations (Next Step)

The "Accuracy vs. Epochs" and "Loss vs. Epochs" charts currently use mock data. To make them live, the training history must be saved and served by the backend.

-   **Step 3.1 (ML Pipeline)**: Modify the Python training scripts (`phase2_quantum_hybrid.py` and `phase1_classical_baseline.py`) to save the `history` dictionary (containing epoch-by-epoch accuracy and loss) into the final `.json` results file.

-   **Step 3.2 (Backend)**: Create a new endpoint in `backend/app.py` (e.g., `/training-history`) that reads these updated `.json` files and serves the history data for both models.

-   **Step 3.3 (Frontend)**: In `VisualizationPanel.tsx`, use a `useEffect` hook to fetch data from the new `/training-history` endpoint and store it in state. Use this state to populate the accuracy and loss line charts, replacing `mockTrainingData` and `mockLossData`.

---

## Part 4: Guidance on Finding `.wav` Files for Testing

To properly test the model's performance, you need both "Real" (human) and "Fake" (AI-generated) audio samples.

**Crucial Requirement**: For best results, use `.wav` files with a **16000 Hz sample rate** and **single-channel (mono)** audio, as this matches the training data.

### 1. Sources for "Real" Audio

-   **Public Speech Datasets**: Download individual clips from research datasets like **LibriSpeech** or **Common Voice**.
-   **Royalty-Free Sound Websites**: Search for "speech" or "voice" on sites like **freesound.org** and filter by `.wav` format.
-   **Record Yourself**: Use a tool like Audacity to record your own voice. Ensure you export the file as a mono, 16000 Hz WAV.

### 2. Sources for "Fake" (Deepfake) Audio

-   **AI Voice Generators**: This is the best method. Use services like **ElevenLabs**, **Play.ht**, or **Murf.ai**, which often have free trials.
    1.  Go to one of these websites.
    2.  Type a sentence for the AI to generate.
    3.  Download the resulting audio (usually MP3).
    4.  **Convert the file** to a **16000 Hz, mono WAV** using an online converter or an audio editor like Audacity. This step is essential for a fair test.

This process will provide you with high-quality, real-world fake samples to validate your model's detection capabilities.
