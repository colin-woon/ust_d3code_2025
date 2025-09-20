import { Header } from "@/components/Header";
import { ControlPanel } from "@/components/ControlPanel";
import { ModelPanel } from "@/components/ModelPanel";
import { VisualizationPanel } from "@/components/VisualizationPanel";
import { ExpandableSection } from "@/components/ExpandableSection";
import { Footer } from "@/components/Footer";
import VenomBeam from "@/components/ui/venom-beam";
import { useModel } from "@/hooks/useModel";
import { useEffect } from "react";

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

  // Check backend health on component mount
  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  return (
    <>
      <VenomBeam className="overflow-y-auto">
        <div className="relative min-h-screen">
          <Header />

          <main className="container mx-auto px-6 py-6 space-y-6">
            {/* Backend Status Indicator */}
            {!isBackendHealthy && (
              <div className="glass-card border-destructive/30 p-4 text-center">
                <p className="text-destructive font-medium">
                  ⚠️ Backend API not available - using demo mode
                </p>
                <p className="text-sm text-muted-foreground mt-1">
                  Start the backend server: <code>cd backend && python app.py</code>
                </p>
              </div>
            )}

            {/* Control Panel */}
            <ControlPanel
              onRunDemo={runDemoPredict}
              onAudioUpload={runBothPredictions}
              isBackendHealthy={isBackendHealthy}
            />

            {/* Model Comparison Panels */}
            <div className="grid lg:grid-cols-2 gap-6">
              <ModelPanel
                type="classical"
                modelName={classicalData.name || "Shallow CNN / Logistic"}
                params={classicalData.params || "1.2K"}
                size={classicalData.size || "N/A"}
                confidence={classicalData.confidence}
                prediction={classicalData.prediction}
                isRunning={classicalData.isRunning}
                error={classicalData.error}
                processingTime={classicalData.processingTime}
                isMock={classicalData.isMock}
                onRun={() => runSinglePrediction('classical')}
              />

              <ModelPanel
                type="quantum"
                modelName={quantumData.name || "Quantum-Hybrid CNN"}
                params={quantumData.params || "N/A"}
                size={quantumData.size || "N/A"}
                confidence={quantumData.confidence}
                prediction={quantumData.prediction}
                isRunning={quantumData.isRunning}
                error={quantumData.error}
                processingTime={quantumData.processingTime}
                isMock={quantumData.isMock}
                onRun={() => runSinglePrediction('quantum')}
              />
            </div>

            {/* Central Visualization */}
            <VisualizationPanel
              classicalParams={classicalData.params}
              quantumParams={quantumData.params}
            />

            {/* Expandable Technical Section */}
            <ExpandableSection />
          </main>

          <Footer />
        </div>
      </VenomBeam>
    </>
  );
};

export default Index;
