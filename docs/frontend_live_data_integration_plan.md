# Frontend Integration Plan: From Mock Data to Live Models

This document outlines the complete plan to replace all hardcoded mock data in the frontend with live data fetched from the backend API.

## Part 1: Implementing Live Model Information

This section covers fetching and displaying the model details (name, parameters, size) from the backend's `/models` endpoint.

### Step 1.1: Update State Management (`src/hooks/useModel.ts`)

Modify the `useModel` hook to fetch and store the model information.

1.  **Import `ModelInfo`**: Add `ModelInfo` to the import from `apiClient`.
2.  **Update `ModelState` Interface**: Add optional `name`, `params`, and `size` properties to track model details.
3.  **Fetch Data in `checkBackendHealth`**: After a successful health check, call `apiClient.getModels()` and use the response to update the `classicalData` and `quantumData` states with the live information.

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

  // ... rest of the hook
};
```

### Step 1.2: Update the Main Page (`src/pages/Index.tsx`)

Use the new live data from the hook to populate the `ModelPanel` and `VisualizationPanel` components.

```tsx
// src/pages/Index.tsx

// ...

            {/* Model Comparison Panels */}
            <div className="grid lg:grid-cols-2 gap-6">
              <ModelPanel
                type="classical"
                modelName={classicalData.name || "Classical CNN"}
                params={classicalData.params || "N/A"}
                size={classicalData.size || "N/A"}
                // ... other props
              />

              <ModelPanel
                type="quantum"
                modelName={quantumData.name || "Quantum-Hybrid CNN"}
                params={quantumData.params || "N/A"}
                size={quantumData.size || "N/A"}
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

### Step 1.3: Update the Visualization Panel (`src/components/VisualizationPanel.tsx`)

Replace the mock parameter data in the bar chart with live data passed down as props.

```tsx
// src/components/VisualizationPanel.tsx

// ...

// 1. Define component props
interface VisualizationPanelProps {
  classicalParams?: string;
  quantumParams?: string;
}

export const VisualizationPanel = memo(({ classicalParams, quantumParams }: VisualizationPanelProps) => {
  // ...

  // 2. Create memoized live data from props
  const liveParamsData = useMemo(() => {
    const parseParams = (paramString?: string) => {
      if (!paramString) return 0;
      const num = parseFloat(paramString);
      if (paramString.toUpperCase().includes('K')) return num * 1000;
      return num;
    };

    return [
      { name: 'Classical', params: parseParams(classicalParams) },
      { name: 'Quantum', params: parseParams(quantumParams) },
    ];
  }, [classicalParams, quantumParams]);

  // ...

            // 3. Use live data in the BarChart
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={liveParamsData} /* ... */ >
                {/* ... */}
                <Bar dataKey="params" name="Parameters">
                  {liveParamsData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={index === 0 ? "hsl(var(--primary))" : "hsl(var(--secondary))"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
  // ...
});
```

---

## Part 2: Plan for Live Training Visualizations

The "Accuracy vs. Epochs" and "Loss vs. Epochs" charts currently use mock data. To make them live, the training history must be saved and served by the backend.

-   **Step 2.1 (ML Pipeline)**: Modify the Python training scripts (`phase2_quantum_hybrid.py` and `phase1_classical_baseline.py`) to save the `history` dictionary (containing epoch-by-epoch accuracy and loss) into the final `.json` results file.

-   **Step 2.2 (Backend)**: Create a new endpoint in `backend/app.py` (e.g., `/training-history`) that reads these updated `.json` files and serves the history data for both models.

-   **Step 2.3 (Frontend)**: In `VisualizationPanel.tsx`, use a `useEffect` hook to fetch data from the new `/training-history` endpoint and store it in state. Use this state to populate the accuracy and loss line charts, replacing `mockTrainingData` and `mockLossData`.

---

## Part 3: Guidance on Finding `.wav` Files for Testing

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
