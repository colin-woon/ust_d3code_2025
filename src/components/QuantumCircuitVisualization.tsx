import { memo, useState, useEffect } from "react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Slider } from "@/components/ui/slider";
import { Play, Pause, RotateCcw, Info, Zap } from "lucide-react";

interface QuantumGate {
  id: string;
  type: 'RY' | 'RZ' | 'CNOT' | 'H' | 'X';
  qubit: number;
  controlQubit?: number;
  parameter?: number;
  active: boolean;
}

interface QuantumCircuitVisualizationProps {
  numQubits?: number;
  isInteractive?: boolean;
  showParameters?: boolean;
  onParameterChange?: (gateId: string, value: number) => void;
}

export const QuantumCircuitVisualization = memo(({
  numQubits = 8,
  isInteractive = true,
  showParameters = true,
  onParameterChange
}: QuantumCircuitVisualizationProps) => {
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [parameters, setParameters] = useState<Record<string, number>>({});

  // Initialize quantum gates for the hybrid model
  const [gates, setGates] = useState<QuantumGate[]>([
    { id: 'ry1', type: 'RY', qubit: 0, parameter: Math.PI / 4, active: false },
    { id: 'ry2', type: 'RY', qubit: 1, parameter: Math.PI / 3, active: false },
    { id: 'ry3', type: 'RY', qubit: 2, parameter: Math.PI / 6, active: false },
    { id: 'ry4', type: 'RY', qubit: 3, parameter: Math.PI / 2, active: false },
    { id: 'cnot1', type: 'CNOT', qubit: 1, controlQubit: 0, active: false },
    { id: 'cnot2', type: 'CNOT', qubit: 2, controlQubit: 1, active: false },
    { id: 'cnot3', type: 'CNOT', qubit: 3, controlQubit: 2, active: false },
    { id: 'rz1', type: 'RZ', qubit: 0, parameter: Math.PI / 5, active: false },
    { id: 'rz2', type: 'RZ', qubit: 1, parameter: Math.PI / 7, active: false },
    { id: 'rz3', type: 'RZ', qubit: 2, parameter: Math.PI / 8, active: false },
    { id: 'rz4', type: 'RZ', qubit: 3, parameter: Math.PI / 9, active: false },
  ]);

  useEffect(() => {
    let interval: NodeJS.Timeout;
    if (isPlaying) {
      interval = setInterval(() => {
        setCurrentStep(prev => {
          const next = (prev + 1) % (gates.length + 1);
          // Update gate activation
          setGates(prevGates => 
            prevGates.map((gate, index) => ({
              ...gate,
              active: index === next - 1 && next > 0
            }))
          );
          return next;
        });
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isPlaying, gates.length]);

  const handleParameterChange = (gateId: string, value: number) => {
    setParameters(prev => ({ ...prev, [gateId]: value }));
    setGates(prev => prev.map(gate => 
      gate.id === gateId ? { ...gate, parameter: value } : gate
    ));
    onParameterChange?.(gateId, value);
  };

  const resetCircuit = () => {
    setIsPlaying(false);
    setCurrentStep(0);
    setGates(prev => prev.map(gate => ({ ...gate, active: false })));
  };

  const getGateColor = (type: string) => {
    switch (type) {
      case 'RY': return 'bg-primary/20 border-primary text-primary';
      case 'RZ': return 'bg-secondary/20 border-secondary text-secondary';
      case 'CNOT': return 'bg-accent/20 border-accent text-accent';
      case 'H': return 'bg-success/20 border-success text-success';
      default: return 'bg-muted border-border text-foreground';
    }
  };

  const QubitLine = ({ index }: { index: number }) => (
    <div className="flex items-center space-x-2">
      <div className="w-12 text-sm font-mono">|q{index}⟩</div>
      <div className="flex-1 h-0.5 bg-border relative">
        {/* Quantum state visualization */}
        <div className="absolute inset-0 bg-gradient-to-r from-primary/20 to-secondary/20 opacity-50 animate-pulse" />
      </div>
    </div>
  );

  const GateVisualization = ({ gate, position }: { gate: QuantumGate; position: number }) => {
    const isActive = gate.active;
    
    if (gate.type === 'CNOT') {
      return (
        <div className={`absolute transition-all duration-300 ${isActive ? 'scale-110 shadow-lg' : ''}`} style={{
          left: `${position * 80 + 60}px`,
          top: `${gate.controlQubit! * 40 + 15}px`,
        }}>
          {/* Control qubit */}
          <div className={`w-3 h-3 rounded-full border-2 ${isActive ? 'bg-accent border-accent' : 'bg-background border-accent'}`} />
          {/* Connection line */}
          <div className={`w-0.5 ${isActive ? 'bg-accent' : 'bg-border'} absolute left-1 transition-all duration-300`} style={{
            height: `${Math.abs(gate.qubit - gate.controlQubit!) * 40}px`,
            top: gate.qubit > gate.controlQubit! ? '12px' : `-${Math.abs(gate.qubit - gate.controlQubit!) * 40 - 12}px`
          }} />
          {/* Target qubit */}
          <div className={`absolute w-6 h-6 rounded-full border-2 flex items-center justify-center ${isActive ? 'bg-accent border-accent text-accent-foreground' : 'bg-background border-accent text-accent'} transition-all duration-300`} style={{
            left: '-9px',
            top: `${(gate.qubit - gate.controlQubit!) * 40}px`
          }}>
            ⊕
          </div>
        </div>
      );
    }

    return (
      <div className={`absolute px-2 py-1 text-xs font-mono border rounded transition-all duration-300 ${getGateColor(gate.type)} ${isActive ? 'scale-110 shadow-lg animate-quantum-pulse' : ''}`} style={{
        left: `${position * 80 + 50}px`,
        top: `${gate.qubit * 40 + 8}px`,
      }}>
        {gate.type}
        {gate.parameter && showParameters && (
          <div className="text-xs opacity-75">
            {(gate.parameter / Math.PI).toFixed(2)}π
          </div>
        )}
      </div>
    );
  };

  return (
    <Card className="quantum-panel">
      <div className="space-y-6">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <h3 className="text-lg font-semibold flex items-center">
              <Zap className="w-5 h-5 mr-2" />
              Quantum Circuit Visualization
            </h3>
            <Badge variant="quantum">8-Qubit VQC</Badge>
          </div>
          
          <div className="flex items-center space-x-2">
            <Button
              variant={isPlaying ? "destructive" : "default"}
              size="sm"
              onClick={() => setIsPlaying(!isPlaying)}
              className="touch-target"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            </Button>
            <Button variant="outline" size="sm" onClick={resetCircuit} className="touch-target">
              <RotateCcw className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Circuit Diagram */}
        <div className="bg-card/20 rounded-lg p-6 border border-border/30">
          <div className="relative space-y-4" style={{ minHeight: `${numQubits * 40}px` }}>
            {/* Qubit lines */}
            {Array.from({ length: Math.min(numQubits, 4) }, (_, i) => (
              <QubitLine key={i} index={i} />
            ))}
            
            {/* Gates */}
            {gates.map((gate, index) => (
              <GateVisualization key={gate.id} gate={gate} position={index % 8} />
            ))}
          </div>
        </div>

        {/* Interactive Parameter Controls */}
        {isInteractive && showParameters && (
          <div className="space-y-4">
            <h4 className="font-semibold text-sm flex items-center">
              <Info className="w-4 h-4 mr-2" />
              Interactive Parameters
            </h4>
            
            <div className="grid gap-3">
              {gates.filter(g => g.parameter !== undefined).slice(0, 4).map(gate => (
                <div key={gate.id} className="flex items-center justify-between p-3 bg-muted/20 rounded-lg">
                  <div className="space-y-1">
                    <div className="font-mono text-sm">{gate.type} Gate (q{gate.qubit})</div>
                    <div className="text-xs text-muted-foreground">
                      θ = {((parameters[gate.id] || gate.parameter!) / Math.PI).toFixed(3)}π
                    </div>
                  </div>
                  
                  <div className="w-32">
                    <Slider
                      value={[parameters[gate.id] || gate.parameter!]}
                      onValueChange={([value]) => handleParameterChange(gate.id, value)}
                      max={2 * Math.PI}
                      min={0}
                      step={Math.PI / 16}
                      className="w-full"
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Circuit Information */}
        <div className="bg-gradient-to-r from-primary/10 to-secondary/10 rounded-lg p-4 border border-primary/20">
          <h4 className="font-semibold mb-2">Variational Quantum Circuit</h4>
          <div className="text-sm text-muted-foreground space-y-1">
            <p>• 8-qubit circuit with parameterized RY and RZ gates</p>
            <p>• CNOT gates create entanglement between adjacent qubits</p>
            <p>• Parameters optimized during quantum training phase</p>
            <p>• Measurement in computational basis provides classical output</p>
          </div>
        </div>

        {/* Current State */}
        {isPlaying && (
          <div className="text-center">
            <Badge variant="outline">
              Step {currentStep} / {gates.length}
              {currentStep > 0 && currentStep <= gates.length && (
                <span className="ml-2">
                  Executing: {gates[currentStep - 1]?.type}
                </span>
              )}
            </Badge>
          </div>
        )}
      </div>
    </Card>
  );
});

QuantumCircuitVisualization.displayName = 'QuantumCircuitVisualization';
