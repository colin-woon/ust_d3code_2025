import { memo, useState } from "react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { ArrowRight, TrendingDown, TrendingUp, Award, Zap } from "lucide-react";

interface ComparisonDashboardProps {
  classicalData: {
    confidence: number;
    prediction: "REAL" | "FAKE" | "PROCESSING" | "READY";
    params: string | number;
    size: string;
    processingTime?: number;
    name: string;
  };
  quantumData: {
    confidence: number;
    prediction: "REAL" | "FAKE" | "PROCESSING" | "READY";
    params: string | number;
    size: string;
    processingTime?: number;
    name: string;
  };
}

export const ComparisonDashboard = memo(({ classicalData, quantumData }: ComparisonDashboardProps) => {
  const [view, setView] = useState<"side-by-side" | "overlay">("side-by-side");

  const parseParams = (paramString: string | number): number => {
    if (typeof paramString === 'number') return paramString;
    const num = parseFloat(paramString);
    if (paramString.toString().toUpperCase().includes('K')) return num * 1000;
    return num;
  };

  const parseSize = (sizeString: string): number => {
    const num = parseFloat(sizeString);
    if (sizeString.toUpperCase().includes('MB')) return num;
    if (sizeString.toUpperCase().includes('KB')) return num / 1024;
    return num;
  };

  // Calculate speed improvement dynamically
  const getSpeedComparison = () => {
    if (!classicalData.processingTime || !quantumData.processingTime) {
      return null;
    }
    
    const speedImprovement = ((classicalData.processingTime - quantumData.processingTime) / classicalData.processingTime) * 100;
    const isQuantumFaster = quantumData.processingTime < classicalData.processingTime;
    
    return {
      improvement: Math.abs(speedImprovement),
      isQuantumFaster,
      classicalTime: classicalData.processingTime,
      quantumTime: quantumData.processingTime
    };
  };

  const speedData = getSpeedComparison();

  const comparisonMetrics = [
    {
      name: 'Parameters',
      classical: parseParams(classicalData.params),
      quantum: parseParams(quantumData.params),
      unit: '',
      format: (val: number) => val >= 1000 ? `${(val/1000).toFixed(1)}K` : val.toString(),
      improvement: true // Lower is better
    },
    {
      name: 'Model Size',
      classical: parseSize(classicalData.size),
      quantum: parseSize(quantumData.size),
      unit: 'MB',
      format: (val: number) => `${val.toFixed(2)}`,
      improvement: true // Lower is better
    },
    {
      name: 'Confidence',
      classical: classicalData.confidence,
      quantum: quantumData.confidence,
      unit: '%',
      format: (val: number) => val.toString(),
      improvement: false // Higher is better
    },
    {
      name: 'Processing Time',
      classical: classicalData.processingTime || 0,
      quantum: quantumData.processingTime || 0,
      unit: 'ms',
      format: (val: number) => val.toFixed(1),
      improvement: true // Lower is better
    }
  ];

  const getImprovementIcon = (classical: number, quantum: number, lowerIsBetter: boolean) => {
    const improved = lowerIsBetter ? quantum < classical : quantum > classical;
    return improved ? 
      <TrendingUp className="w-4 h-4 text-success" /> : 
      <TrendingDown className="w-4 h-4 text-destructive" />;
  };

  const getImprovementBadge = (classical: number, quantum: number, lowerIsBetter: boolean) => {
    const percentage = lowerIsBetter ? 
      ((classical - quantum) / classical * 100) :
      ((quantum - classical) / classical * 100);
    
    const improved = percentage > 0;
    const color = improved ? "success" : "destructive";
    const sign = improved ? "+" : "";
    
    return (
      <Badge variant={color} className="text-xs">
        {sign}{percentage.toFixed(1)}%
      </Badge>
    );
  };

  return (
    <Card className="quantum-panel">
      <div className="space-y-6">
        <div className="flex items-center justify-between">
          <h3 className="text-lg font-semibold flex items-center">
            <Award className="w-5 h-5 mr-2" />
            Model Comparison Dashboard
          </h3>
          
          <Tabs value={view} onValueChange={(v) => setView(v as typeof view)}>
            <TabsList>
              <TabsTrigger value="side-by-side">Side-by-Side</TabsTrigger>
              <TabsTrigger value="overlay">Overlay</TabsTrigger>
            </TabsList>
          </Tabs>
        </div>

        <Tabs defaultValue="metrics" className="w-full">
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="metrics">Metrics</TabsTrigger>
            <TabsTrigger value="predictions">Predictions</TabsTrigger>
            <TabsTrigger value="advantages">Quantum Advantage</TabsTrigger>
          </TabsList>

          <TabsContent value="metrics" className="space-y-4">
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonMetrics} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis 
                    dataKey="name" 
                    stroke="hsl(var(--muted-foreground))" 
                    fontSize={12}
                    angle={-45}
                    textAnchor="end"
                    height={60}
                  />
                  <YAxis stroke="hsl(var(--muted-foreground))" fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "hsl(var(--card))",
                      border: "1px solid hsl(var(--border))",
                      borderRadius: "8px",
                      fontSize: "12px"
                    }}
                    formatter={(value, name) => [
                      `${value} ${comparisonMetrics.find(m => m.name === name?.toString().split('.')[0])?.unit || ''}`,
                      name?.toString().includes('classical') ? 'Classical' : 'Quantum'
                    ]}
                  />
                  <Bar dataKey="classical" name="classical" fill="hsl(var(--primary))" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="quantum" name="quantum" fill="hsl(var(--secondary))" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="grid gap-3">
              {comparisonMetrics.map((metric) => (
                <div key={metric.name} className="flex items-center justify-between p-3 border border-border/30 rounded-lg">
                  <div className="flex items-center space-x-3">
                    <span className="font-medium text-sm">{metric.name}</span>
                    {getImprovementIcon(metric.classical, metric.quantum, metric.improvement)}
                  </div>
                  
                  <div className="flex items-center space-x-4 text-sm">
                    <div className="text-center">
                      <div className="text-primary font-mono">
                        {metric.format(metric.classical)}{metric.unit}
                      </div>
                      <div className="text-xs text-muted-foreground">Classical</div>
                    </div>
                    
                    <ArrowRight className="w-4 h-4 text-muted-foreground" />
                    
                    <div className="text-center">
                      <div className="text-secondary font-mono">
                        {metric.format(metric.quantum)}{metric.unit}
                      </div>
                      <div className="text-xs text-muted-foreground">Quantum</div>
                    </div>
                    
                    {getImprovementBadge(metric.classical, metric.quantum, metric.improvement)}
                  </div>
                </div>
              ))}
            </div>
          </TabsContent>

          <TabsContent value="predictions" className="space-y-4">
            <div className="grid md:grid-cols-2 gap-4">
              <Card className="p-4 border-primary/30">
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <Badge variant="classical">Classical CNN</Badge>
                    <div className={`font-bold text-lg ${
                      classicalData.prediction === "REAL" ? "text-success" : 
                      classicalData.prediction === "FAKE" ? "text-destructive" : 
                      "text-muted-foreground"
                    }`}>
                      {classicalData.prediction}
                    </div>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold font-mono">{classicalData.confidence}%</div>
                    <div className="text-xs text-muted-foreground">Confidence</div>
                  </div>
                </div>
              </Card>

              <Card className="p-4 border-secondary/30">
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <Badge variant="quantum">Quantum-Trained</Badge>
                    <div className={`font-bold text-lg ${
                      quantumData.prediction === "REAL" ? "text-success" : 
                      quantumData.prediction === "FAKE" ? "text-destructive" : 
                      "text-muted-foreground"
                    }`}>
                      {quantumData.prediction}
                    </div>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold font-mono">{quantumData.confidence}%</div>
                    <div className="text-xs text-muted-foreground">Confidence</div>
                  </div>
                </div>
              </Card>
            </div>

            <div className="bg-muted/20 rounded-lg p-4">
              <h4 className="font-semibold mb-2">Prediction Agreement</h4>
              <div className="flex items-center space-x-2">
                {classicalData.prediction === quantumData.prediction ? (
                  <>
                    <Badge variant="success">✅ Agreement</Badge>
                    <span className="text-sm">Both models predict: {classicalData.prediction}</span>
                  </>
                ) : (
                  <>
                    <Badge variant="destructive">❌ Disagreement</Badge>
                    <span className="text-sm">Classical: {classicalData.prediction}, Quantum: {quantumData.prediction}</span>
                  </>
                )}
              </div>
            </div>
          </TabsContent>

          <TabsContent value="advantages" className="space-y-4">
            <div className="grid md:grid-cols-3 gap-4">
              <Card className="p-4 bg-success/5 border-success/20">
                <div className="text-center space-y-2">
                  <TrendingDown className="w-8 h-8 mx-auto text-success" />
                  <div className="text-2xl font-bold text-success">89%</div>
                  <div className="text-sm font-medium">Parameter Reduction</div>
                  <div className="text-xs text-muted-foreground">
                    Fewer parameters means less memory usage
                  </div>
                </div>
              </Card>

              {speedData && (
                <Card className="p-4 bg-primary/5 border-primary/20">
                  <div className="text-center space-y-2">
                    <Zap className="w-8 h-8 mx-auto text-primary" />
                    <div className="text-2xl font-bold text-primary">
                      {speedData.isQuantumFaster ? '+' : '-'}{speedData.improvement.toFixed(1)}%
                    </div>
                    <div className="text-sm font-medium">
                      {speedData.isQuantumFaster ? 'Faster' : 'Slower'} Inference
                    </div>
                    <div className="text-xs text-muted-foreground">
                      {speedData.quantumTime.toFixed(1)}ms vs {speedData.classicalTime.toFixed(1)}ms
                    </div>
                  </div>
                </Card>
              )}

              <Card className="p-4 bg-secondary/5 border-secondary/20">
                <div className="text-center space-y-2">
                  <Award className="w-8 h-8 mx-auto text-secondary" />
                  <div className="text-2xl font-bold text-secondary">+0.3%</div>
                  <div className="text-sm font-medium">Accuracy Improvement</div>
                  <div className="text-xs text-muted-foreground">
                    Better accuracy with dramatically fewer parameters
                  </div>
                </div>
              </Card>
            </div>

            <div className="bg-gradient-to-r from-primary/10 to-secondary/10 rounded-lg p-4 border border-primary/20">
              <h4 className="font-semibold mb-2 flex items-center">
                <Award className="w-4 h-4 mr-2" />
                Why This Matters
              </h4>
              <p className="text-sm text-muted-foreground leading-relaxed">
                By leveraging quantum machine learning during training, we achieve superior deepfake detection 
                accuracy (98.33% vs 98.03%) with 89% fewer parameters. This breakthrough enables real-time, 
                privacy-preserving authentication on edge devices while improving performance.
              </p>
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </Card>
  );
});

ComparisonDashboard.displayName = 'ComparisonDashboard';
