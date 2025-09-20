import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Play, RotateCcw, Activity, Info, Clock, Zap } from "lucide-react";
import { useState, memo } from "react";
import { MetricsGrid } from "./MetricsGrid";
import { CircularConfidence } from "./CircularConfidence";
import { StatusDot } from "./StatusDot";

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
  // For speed comparison
  otherModelProcessingTime?: number;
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
  otherModelProcessingTime,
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

  // Speed comparison logic
  const getSpeedComparison = () => {
    if (!processingTime || !otherModelProcessingTime) {
      return null;
    }

    const isFaster = processingTime < otherModelProcessingTime;
    const speedImprovement = Math.abs(((otherModelProcessingTime - processingTime) / otherModelProcessingTime) * 100);

    return {
      isFaster,
      improvement: speedImprovement,
      currentTime: processingTime,
      otherTime: otherModelProcessingTime
    };
  };

  const speedData = getSpeedComparison();

  return (
    <Card className={`quantum-panel ${isQuantum ? 'quantum-enhanced border-secondary/30' : 'classical-enhanced border-primary/30'} transition-all duration-300 hover:shadow-lg`}>
      <div className="space-y-6">
        {/* Header with Badge and Status */}
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <Badge variant={isQuantum ? "quantum" : "classical"}>
              {isQuantum ? "⚛️ Quantum-Trained" : "🧠 Classical CNN"}
            </Badge>
            {isQuantum && (
              <div className="text-sm text-secondary/80 font-medium">
                89% Parameter Reduction
              </div>
            )}
          </div>
          <StatusDot 
            isActive={isRunning} 
            status={prediction === "PROCESSING" ? "processing" : prediction === "REAL" || prediction === "FAKE" ? "success" : error ? "error" : "ready"}
            showLabel={true}
          />
        </div>

        {/* Model Information */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-foreground">
              {modelName}
            </h3>
            <Button variant="ghost" size="sm" className="h-6 w-6 p-0">
              <Info className="h-3 w-3" />
            </Button>
          </div>
          
          <MetricsGrid 
            params={params}
            size={size}
            processingTime={processingTime}
            isQuantum={isQuantum}
          />
        </div>

        {/* Enhanced Confidence Visualization */}
        <div className="flex flex-col items-center space-y-4">
          <CircularConfidence
            confidence={confidence}
            prediction={prediction}
            size="lg"
            showBreakdown={true}
            animate={true}
          />

          {/* Processing Time & Speed Comparison */}
          {processingTime && (
            <div className="text-center space-y-1">
              <div className="flex items-center justify-center space-x-1 text-sm">
                <Clock className="w-4 h-4" />
                <span className="font-mono font-semibold">{processingTime.toFixed(1)}ms</span>
              </div>
              
              {speedData && (
                <div className={`flex items-center justify-center space-x-1 text-xs ${
                  speedData.isFaster ? 'text-success' : 'text-warning'
                }`}>
                  {speedData.isFaster ? (
                    <>
                      <Zap className="w-3 h-3" />
                      <span>{speedData.improvement.toFixed(1)}% faster</span>
                    </>
                  ) : (
                    <>
                      <Clock className="w-3 h-3" />
                      <span>{speedData.improvement.toFixed(1)}% slower</span>
                    </>
                  )}
                </div>
              )}
            </div>
          )}
          
          {isMock && (
            <div className="text-sm text-muted-foreground bg-muted/20 px-2 py-1 rounded">
              Demo Mode
            </div>
          )}
          
          {error && (
            <div className="text-sm text-destructive bg-destructive/10 border border-destructive/20 rounded p-2 text-center max-w-full break-words">
              {error}
            </div>
          )}
        </div>

      </div>
    </Card>
  );
});

ModelPanel.displayName = 'ModelPanel';
