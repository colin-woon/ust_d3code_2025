import { Header } from "@/components/Header";
import { ControlPanel } from "@/components/ControlPanel";
import { ModelPanel } from "@/components/ModelPanel";
import { VisualizationPanel } from "@/components/VisualizationPanel";
import { ExpandableSection } from "@/components/ExpandableSection";
import { Footer } from "@/components/Footer";
import { useState, useEffect } from "react";

const Index = () => {
  const [classicalData, setClassicalData] = useState({
    confidence: 91,
    prediction: "REAL" as const,
    isRunning: false,
  });

  const [quantumData, setQuantumData] = useState({
    confidence: 88,
    prediction: "REAL" as const,
    isRunning: false,
  });

  // Simulate live updates
  useEffect(() => {
    const interval = setInterval(() => {
      setClassicalData(prev => ({
        ...prev,
        confidence: Math.max(85, Math.min(95, prev.confidence + (Math.random() - 0.5) * 4)),
      }));
      
      setQuantumData(prev => ({
        ...prev,
        confidence: Math.max(82, Math.min(92, prev.confidence + (Math.random() - 0.5) * 4)),
      }));
    }, 2000);

    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-background circuit-grid">
      <Header />
      
      <main className="container mx-auto px-6 py-6 space-y-6">
        {/* Control Panel */}
        <ControlPanel />

        {/* Model Comparison Panels */}
        <div className="grid lg:grid-cols-2 gap-6">
          <ModelPanel
            type="classical"
            modelName="Shallow CNN / Logistic"
            params="1.2K"
            size="0.8 MB"
            confidence={Math.round(classicalData.confidence)}
            prediction={classicalData.prediction}
            isRunning={classicalData.isRunning}
          />
          
          <ModelPanel
            type="quantum"
            modelName="Variational Quantum Classifier"
            params="420 (effective)"
            size="0.25 MB (pruned)"
            confidence={Math.round(quantumData.confidence)}
            prediction={quantumData.prediction}
            isRunning={quantumData.isRunning}
          />
        </div>

        {/* Central Visualization */}
        <VisualizationPanel />

        {/* Expandable Technical Section */}
        <ExpandableSection />
      </main>

      <Footer />
    </div>
  );
};

export default Index;
