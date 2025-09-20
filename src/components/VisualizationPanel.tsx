import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { Volume2, FileText, BarChart3 } from "lucide-react";
import { BarChart, Bar, Cell, XAxis as RechartsXAxis, YAxis as RechartsYAxis, CartesianGrid as RechartsCartesianGrid, Tooltip as RechartsTooltip, Legend as RechartsLegend } from "recharts";
import { memo, useMemo, useState, useEffect } from "react";
import WaveformVisualizer from "./WaveformVisualizer";
import { apiClient, TrainingHistoryResponse } from "@/services/apiClient";

const CustomBarShape = ({ x, y, width, height, index }: { x: number; y: number; width: number; height: number; index: number }) => {
  return (
    <rect
      x={x}
      y={y}
      width={width}
      height={height}
      fill={index === 0 ? "hsl(var(--primary))" : "hsl(var(--secondary))"}
      rx="4"
    />
  );
};

interface VisualizationPanelProps {
  classicalParams?: string;
  quantumParams?: string;
  classicalProcessingTime?: number;
  quantumProcessingTime?: number;
}

export const VisualizationPanel = memo(({ classicalParams, quantumParams, classicalProcessingTime, quantumProcessingTime }: VisualizationPanelProps) => {
  const [trainingData, setTrainingData] = useState<any[]>([]);
  const [lossData, setLossData] = useState<any[]>([]);

  useEffect(() => {
    const fetchHistory = async () => {
      try {
        const history = await apiClient.getTrainingHistory();
        const formattedAccuracy = formatHistoryData(history, 'val_acc');
        const formattedLoss = formatHistoryData(history, 'val_loss');
        setTrainingData(formattedAccuracy);
        setLossData(formattedLoss);
      } catch (error) {
        console.error("Could not fetch training history:", error);
      }
    };
    fetchHistory();
  }, []);

  const formatHistoryData = (history: TrainingHistoryResponse, key: 'val_acc' | 'val_loss') => {
    const classicalHistory = history.classical?.[key] || [];
    const quantumHistory = history.quantum?.[key] || [];
    const maxLength = Math.max(classicalHistory.length, quantumHistory.length);

    const formatted = [];
    for (let i = 0; i < maxLength; i++) {
      formatted.push({
        epoch: i + 1,
        classical: classicalHistory[i] ?? null,
        quantum: quantumHistory[i] ?? null,
      });
    }
    return formatted;
  };

  // Audio state for waveform visualizer
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);

  const liveParamsData = useMemo(() => {
    const parseParams = (paramString?: string) => {
      if (!paramString) return 0;
      // Handles formats like "1.2K" or "420"
      const num = parseFloat(paramString);
      if (paramString.toUpperCase().includes('K')) return num * 1000;
      return num;
    };

    return [
      { name: 'Classical', params: parseParams(classicalParams) },
      { name: 'Quantum', params: parseParams(quantumParams) },
    ];
  }, [classicalParams, quantumParams]);

  const getStatus = () => {
    if (isProcessing) return "Processing...";
    if (isRecording) return "Listening...";
    return "Ready";
  };

  return (
    <div className="space-y-4">
      {/* Waveform Visualization */}
      {/* <Card className="quantum-panel">
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold flex items-center">
              <Volume2 className="w-5 h-5 mr-2" />
              Audio Waveform Visualizer
            </h3>
            <div className="flex gap-2">
              <Button
                variant={isRecording ? "destructive" : "default"}
                size="sm"
                onClick={() => {
                  setIsRecording(!isRecording);
                  setIsProcessing(false);
                }}
              >
                {isRecording ? "Stop" : "Start"} Recording
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  setIsProcessing(!isProcessing);
                  setIsRecording(false);
                }}
                disabled={isRecording}
              >
                {isProcessing ? "Stop" : "Start"} Processing
              </Button>
            </div>
          </div>

          <WaveformVisualizer
            isActive={isRecording || isProcessing}
            status={getStatus()}
          />
        </div>
      </Card> */}

      {/* Training Charts */}
      <div className="grid lg:grid-cols-3 gap-4">
        <Card className="quantum-panel">
          <div className="space-y-4">
            <h4 className="font-semibold">Accuracy vs Epochs</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%" debounce={200}>
                <LineChart data={trainingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis dataKey="epoch" stroke="hsl(var(--muted-foreground))" />
                  <YAxis stroke="hsl(var(--muted-foreground))" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "hsl(var(--card))",
                      border: "1px solid hsl(var(--border))",
                      borderRadius: "8px"
                    }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="classical"
                    stroke="hsl(var(--primary))"
                    strokeWidth={2}
                    name="Classical"
                    dot={false}
                    activeDot={{ r: 4 }}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="quantum"
                    stroke="hsl(var(--secondary))"
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    name="Quantum"
                    dot={false}
                    activeDot={{ r: 4 }}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </Card>

        <Card className="quantum-panel">
          <div className="space-y-4">
            <h4 className="font-semibold">Loss vs Epochs</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%" debounce={200}>
                <LineChart data={lossData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis dataKey="epoch" stroke="hsl(var(--muted-foreground))" />
                  <YAxis stroke="hsl(var(--muted-foreground))" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "hsl(var(--card))",
                      border: "1px solid hsl(var(--border))",
                      borderRadius: "8px"
                    }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="classical"
                    stroke="hsl(var(--primary))"
                    strokeWidth={2}
                    name="Classical"
                    dot={false}
                    activeDot={{ r: 4 }}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="quantum"
                    stroke="hsl(var(--secondary))"
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    name="Quantum"
                    dot={false}
                    activeDot={{ r: 4 }}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </Card>

		{/* Parameter Drop Visualization */}
		<Card className="quantum-panel">
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="font-semibold flex items-center">
              Parameter Reduction
            </h4>
            <div className="text-sm text-muted-foreground">
              89% reduction achieved
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%" debounce={200}>
              <BarChart data={liveParamsData} margin={{ top: 20, right: 30, left: 20, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                <XAxis
                  dataKey="name"
                  stroke="hsl(var(--muted-foreground))"
                  angle={0}
                  textAnchor="middle"
                  height={40}
                  interval={0}
                />
                <YAxis
                  stroke="hsl(var(--muted-foreground))"
                  label={{ value: 'Parameters', angle: -90, position: 'insideLeft' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "hsl(0, 0.00%, 88.60%)",
                    border: "1px solid hsl(var(--border))",
                    borderRadius: "8px",
                    color: "black",
                    opacity: 1
                  }}
                  formatter={(value) => [`${value} parameters`, 'Count']}
                />
                <Bar dataKey="params" name="Parameters" isAnimationActive={false}>
                  {liveParamsData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={index === 0 ? "hsl(var(--primary))" : "hsl(var(--secondary))"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>

      </div>

      {/* Original Demo Metrics Panel */}
      <Card className="quantum-panel">
        <div className="space-y-4">
          <h4 className="font-semibold">📊 Demo Metrics</h4>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-center">
            <div className="space-y-1">
              <div className="text-2xl font-bold text-primary">20</div>
              <div className="text-xs text-muted-foreground">Demo Samples</div>
            </div>
            <div className="space-y-1">
              <div className="text-2xl font-bold text-primary">98.0%</div>
              <div className="text-xs text-muted-foreground">Classical Acc</div>
            </div>
            <div className="space-y-1">
              <div className="text-2xl font-bold text-secondary">98.3%</div>
              <div className="text-xs text-muted-foreground">Quantum Acc</div>
            </div>
            <div className="space-y-1">
              <div className="text-2xl font-bold text-success">89%</div>
              <div className="text-xs text-muted-foreground">Params Drop</div>
            </div>
          </div>

          {/* Dynamic Speed Comparison */}
          {classicalProcessingTime && quantumProcessingTime && (
            <div className="border-t border-border pt-4">
              <h5 className="font-semibold mb-2">⚡ Real-time Performance</h5>
              <div className="bg-muted/30 rounded p-3 text-sm">
                <div className="flex justify-between items-center">
                  <span>Processing Speed:</span>
                  <span className="font-mono">
                    Classical: {classicalProcessingTime.toFixed(1)}ms | 
                    Quantum: {quantumProcessingTime.toFixed(1)}ms
                  </span>
                </div>
                <div className="mt-2 text-center">
                  {quantumProcessingTime < classicalProcessingTime ? (
                    <span className="text-success font-medium">
                      🚀 Quantum is {(((classicalProcessingTime - quantumProcessingTime) / classicalProcessingTime) * 100).toFixed(1)}% faster!
                    </span>
                  ) : (
                    <span className="text-muted-foreground font-medium">
                      ⏱️ Classical is {(((quantumProcessingTime - classicalProcessingTime) / quantumProcessingTime) * 100).toFixed(1)}% faster
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}

          <div className="border-t border-border pt-4">
            <div className="bg-muted/30 rounded p-3 font-mono text-sm">
              <div className="text-accent font-semibold">[12:01:03]</div>
              <div className="text-muted-foreground">
                Upload: A.wav → Classical: Real(92%) | Quantum: Real(89%)
              </div>
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
});

VisualizationPanel.displayName = 'VisualizationPanel';
