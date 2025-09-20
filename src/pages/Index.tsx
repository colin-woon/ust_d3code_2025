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
              <div className="bg-destructive/20 border border-destructive/30 rounded-lg p-4 text-center">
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
                modelName="Shallow CNN / Logistic"
                params="1.2K"
                size="0.8 MB"
                confidence={classicalData.confidence}
                prediction={classicalData.prediction}
                isRunning={classicalData.isRunning}
                error={classicalData.error}
                processingTime={classicalData.processingTime}
                isMock={classicalData.isMock}
              />

              <ModelPanel
                type="quantum"
                modelName="Variational Quantum Classifier"
                params="420 (effective)"
                size="0.25 MB (pruned)"
                confidence={quantumData.confidence}
                prediction={quantumData.prediction}
                isRunning={quantumData.isRunning}
                error={quantumData.error}
                processingTime={quantumData.processingTime}
                isMock={quantumData.isMock}
              />
            </div>

            {/* Central Visualization */}
            <VisualizationPanel />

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
