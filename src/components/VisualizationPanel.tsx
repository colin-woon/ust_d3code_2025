import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { Volume2, FileText, BarChart3 } from "lucide-react";
import { BarChart, Bar, Cell, XAxis as RechartsXAxis, YAxis as RechartsYAxis, CartesianGrid as RechartsCartesianGrid, Tooltip as RechartsTooltip, Legend as RechartsLegend } from "recharts";
import { memo, useMemo } from "react";

const mockTrainingData = [
  { epoch: 1, classical: 0.45, quantum: 0.52 },
  { epoch: 2, classical: 0.62, quantum: 0.68 },
  { epoch: 3, classical: 0.74, quantum: 0.78 },
  { epoch: 4, classical: 0.83, quantum: 0.85 },
  { epoch: 5, classical: 0.88, quantum: 0.87 },
  { epoch: 6, classical: 0.91, quantum: 0.89 },
  { epoch: 7, classical: 0.92, quantum: 0.90 },
  { epoch: 8, classical: 0.93, quantum: 0.91 },
];

const mockLossData = [
  { epoch: 1, classical: 0.82, quantum: 0.78 },
  { epoch: 2, classical: 0.65, quantum: 0.58 },
  { epoch: 3, classical: 0.48, quantum: 0.42 },
  { epoch: 4, classical: 0.35, quantum: 0.31 },
  { epoch: 5, classical: 0.26, quantum: 0.24 },
  { epoch: 6, classical: 0.19, quantum: 0.18 },
  { epoch: 7, classical: 0.15, quantum: 0.14 },
  { epoch: 8, classical: 0.12, quantum: 0.11 },
];

const mockParamsData = [
  { name: 'Classical Model', params: 1200 },
  { name: 'Quantum Model', params: 420 },
];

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

export const VisualizationPanel = memo(() => {
  // Static waveform heights for better performance (no Math.random() on every render)
  const waveformHeights = useMemo(() =>
    [45, 72, 38, 65, 89, 34, 78, 56, 91, 42, 67, 83, 29, 74, 58, 86,
     41, 69, 92, 37, 75, 53, 88, 46, 71, 35, 79, 61, 84, 48, 76, 39],
  []);

  return (
    <div className="space-y-4">
      {/* Waveform Visualization */}
      <Card className="quantum-panel">
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold flex items-center">
              <Volume2 className="w-5 h-5 mr-2" />
              Audio Waveform
            </h3>
            <div className="text-sm text-muted-foreground">
              Duration: 3.24s | Sample Rate: 44.1kHz
            </div>
          </div>

          <div className="h-32 bg-gradient-to-r from-primary/10 to-secondary/10 rounded-lg border border-primary/20 flex items-center justify-center">
            <div className="flex items-center space-x-1">
              {waveformHeights.map((height, i) => (
                <div
                  key={i}
                  className="bg-primary/60 animate-quantum-pulse animate-optimized"
                  style={{
                    width: '2px',
                    height: `${height}px`,
                    animationDelay: `${i * 100}ms`,
                  }}
                />
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between text-sm">
            <span className="text-muted-foreground">Live audio visualization</span>
            <Button variant="ghost" size="sm">
              <FileText className="w-4 h-4 mr-2" />
              Transcript
            </Button>
          </div>
        </div>
      </Card>

      {/* Training Charts */}
      <div className="grid lg:grid-cols-3 gap-4">
        <Card className="quantum-panel">
          <div className="space-y-4">
            <h4 className="font-semibold">Accuracy vs Epochs</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%" debounce={200}>
                <LineChart data={mockTrainingData}>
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
                <LineChart data={mockLossData}>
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
              65% reduction achieved
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%" debounce={200}>
              <BarChart data={mockParamsData} margin={{ top: 20, right: 30, left: 20, bottom: 10 }}>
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
                  {mockParamsData.map((entry, index) => (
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
              <div className="text-2xl font-bold text-primary">90%</div>
              <div className="text-xs text-muted-foreground">Classical Acc</div>
            </div>
            <div className="space-y-1">
              <div className="text-2xl font-bold text-secondary">88%</div>
              <div className="text-xs text-muted-foreground">Quantum Acc</div>
            </div>
            <div className="space-y-1">
              <div className="text-2xl font-bold text-success">70%</div>
              <div className="text-xs text-muted-foreground">Params Drop</div>
            </div>
          </div>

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
