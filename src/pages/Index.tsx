import { Header } from "@/components/Header";
import { ControlPanel } from "@/components/ControlPanel";
import { ModelPanel } from "@/components/ModelPanel";
import { VisualizationPanel } from "@/components/VisualizationPanel";
import { ExpandableSection } from "@/components/ExpandableSection";
import { Footer } from "@/components/Footer";
import { ComparisonDashboard } from "@/components/ComparisonDashboard";
import { QuantumCircuitVisualization } from "@/components/QuantumCircuitVisualization";
import VenomBeam from "@/components/ui/venom-beam";
import { useModel } from "@/hooks/useModel";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

const Index = () => {
  const {
    classicalData,
    quantumData,
    isBackendHealthy,
    runBothPredictions,
    runSinglePrediction,
    runDemoPredict,
    checkBackendHealth,
  } = useModel();

  const [activeView, setActiveView] = useState<"analysis" | "comparison" | "quantum">("analysis");

  // Check backend health on component mount
  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  return (
    <>
      {/* Skip Link for Accessibility */}
      <a href="#main-content" className="skip-link focus-quantum">
        Skip to main content
      </a>
      
      <VenomBeam className="overflow-y-auto">
        <div className="relative min-h-screen">
          <Header />

          <main id="main-content" className="container mx-auto px-4 sm:px-6 py-6 space-y-6">
            {/* Backend Status Indicator */}
            {!isBackendHealthy && (
              <div className="glass-card border-destructive/30 p-4 text-center" role="alert">
                <p className="text-destructive font-medium">
                  ⚠️ Backend API not available - using demo mode
                </p>
                <p className="text-sm text-muted-foreground mt-1">
                  Start the backend server: <code>cd backend && python app.py</code>
                </p>
              </div>
            )}

            {/* Enhanced Control Panel */}
            <ControlPanel
              onRunDemo={runDemoPredict}
              onAudioUpload={runBothPredictions}
              isBackendHealthy={isBackendHealthy}
            />

            {/* Main Content Tabs */}
            <Tabs value={activeView} onValueChange={(v) => setActiveView(v as typeof activeView)} className="w-full">
              <TabsList className="grid w-full grid-cols-3 mb-6">
                <TabsTrigger value="analysis" className="touch-target">
                  🔬 Model Analysis
                </TabsTrigger>
                <TabsTrigger value="comparison" className="touch-target">
                  📊 Comparison Dashboard
                </TabsTrigger>
                <TabsTrigger value="quantum" className="touch-target">
                  ⚛️ Quantum Circuit
                </TabsTrigger>
              </TabsList>

              <TabsContent value="analysis" className="space-y-6">
                {/* Enhanced Model Comparison Panels */}
                <div className="grid lg:grid-cols-2 gap-6 model-comparison">
                  <ModelPanel
                    type="classical"
                    modelName={classicalData.name || "Classical Baseline CNN"}
                    params={classicalData.params || "80,321"}
                    size={classicalData.size || "0.31 MB"}
                    confidence={classicalData.confidence}
                    prediction={classicalData.prediction}
                    isRunning={classicalData.isRunning}
                    error={classicalData.error}
                    processingTime={classicalData.processingTime}
                    otherModelProcessingTime={quantumData.processingTime}
                    isMock={classicalData.isMock}
                    onRun={() => runSinglePrediction('classical')}
                  />

                  <ModelPanel
                    type="quantum"
                    modelName={quantumData.name || "Quantum-Hybrid CNN"}
                    params={quantumData.params || "8,656"}
                    size={quantumData.size || "0.033 MB (pruned)"}
                    confidence={quantumData.confidence}
                    prediction={quantumData.prediction}
                    isRunning={quantumData.isRunning}
                    error={quantumData.error}
                    processingTime={quantumData.processingTime}
                    otherModelProcessingTime={classicalData.processingTime}
                    isMock={quantumData.isMock}
                    onRun={() => runSinglePrediction('quantum')}
                  />
                </div>

                {/* Enhanced Visualization Panel */}
                <VisualizationPanel
                  classicalParams={classicalData.params || "80,321"}
                  quantumParams={quantumData.params || "8,656"}
                  classicalProcessingTime={classicalData.processingTime}
                  quantumProcessingTime={quantumData.processingTime}
                />
              </TabsContent>

              <TabsContent value="comparison" className="space-y-6">
                {/* Comparison Dashboard */}
                <ComparisonDashboard
                  classicalData={{
                    confidence: classicalData.confidence,
                    prediction: classicalData.prediction,
                    params: classicalData.params || "80,321",
                    size: classicalData.size || "0.31 MB",
                    processingTime: classicalData.processingTime,
                    name: classicalData.name || "Classical Baseline CNN"
                  }}
                  quantumData={{
                    confidence: quantumData.confidence,
                    prediction: quantumData.prediction,
                    params: quantumData.params || "8,656",
                    size: quantumData.size || "0.033 MB",
                    processingTime: quantumData.processingTime,
                    name: quantumData.name || "Quantum-Hybrid CNN"
                  }}
                />
              </TabsContent>

              <TabsContent value="quantum" className="space-y-6">
                {/* Quantum Circuit Visualization */}
                <QuantumCircuitVisualization
                  numQubits={8}
                  isInteractive={true}
                  showParameters={true}
                  onParameterChange={(gateId, value) => {
                    console.log(`Gate ${gateId} parameter changed to ${value}`);
                  }}
                />
                
                {/* Technical Deep Dive */}
                <ExpandableSection />
              </TabsContent>
            </Tabs>
          </main>

          <Footer />
        </div>
      </VenomBeam>
    </>
  );
};

export default Index;
