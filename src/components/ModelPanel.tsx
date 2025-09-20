import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Play, RotateCcw, Activity } from "lucide-react";
import { useState, memo } from "react";

interface ModelPanelProps {
  type: "classical" | "quantum";
  modelName: string;
  params: string;
  size: string;
  confidence: number;
  prediction: "REAL" | "FAKE" | "PROCESSING" | "READY";
  isRunning?: boolean;
  error?: string;
  processingTime?: number;
  isMock?: boolean;
  onRun: () => void;
}

export const ModelPanel = memo(({
  type,
  modelName,
  params,
  size,
  confidence,
  prediction,
  isRunning = false,
  error,
  processingTime,
  isMock = false,
  onRun,
}: ModelPanelProps) => {
  const [localRunning, setLocalRunning] = useState(isRunning);

  const handleRun = () => {
    setLocalRunning(true);
    setTimeout(() => setLocalRunning(false), 3000);
  };

  const getPredictionColor = () => {
    if (prediction === "REAL") return "text-success";
    if (prediction === "FAKE") return "text-destructive";
    return "text-muted-foreground";
  };

  const isQuantum = type === "quantum";

  return (
    <Card className={`quantum-panel ${isQuantum ? 'border-secondary/30' : 'border-primary/30'}`}>
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-lg font-semibold">
            {isQuantum ? "🔬 Quantum-Trained Model" : "🧠 Classical Model"}
          </h3>
          <div className={`w-3 h-3 rounded-full ${isRunning ? 'animate-quantum-pulse bg-success' : 'bg-muted'}`} />
        </div>

        <div className="space-y-2 text-sm">
          <div className="flex justify-between">
            <span className="text-muted-foreground">Model:</span>
            <span className="font-mono">{modelName}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">Params:</span>
            <span className="font-mono">{params}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">Size:</span>
            <span className="font-mono">{size}</span>
          </div>
          {!!processingTime && (
            <div className="flex justify-between">
              <span className="text-muted-foreground">Time:</span>
              <span className="font-mono">{processingTime.toFixed(2)}ms</span>
            </div>
          )}
        </div>

        <div className="space-y-3">
          <div className="space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-sm text-muted-foreground">Confidence</span>
              <span className="text-sm font-mono">{confidence}%</span>
            </div>
            <div className="confidence-bar">
              <div
                className="confidence-fill"
                style={{ width: `${confidence}%` }}
              />
            </div>
          </div>

          <div className="text-center">
            <div className={`text-xl font-bold ${getPredictionColor()}`}>
              {prediction}
              {isMock && (
                <span className="ml-2 text-xs text-muted-foreground">(demo)</span>
              )}
            </div>
            {error && (
              <div className="text-xs text-destructive mt-1">
                {error}
              </div>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
});

ModelPanel.displayName = 'ModelPanel';
