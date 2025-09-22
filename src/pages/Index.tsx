import { Header } from "@/components/Header";
import { ControlPanel } from "@/components/ControlPanel";
import { ModelPanel } from "@/components/ModelPanel";
import { VisualizationPanel } from "@/components/VisualizationPanel";
import { ExpandableSection } from "@/components/ExpandableSection";
import { GuardianPanel } from "@/components/GuardianPanel";
import { Footer } from "@/components/Footer";
import VenomBeam from "@/components/ui/venom-beam";
import { useModel } from "@/hooks/useModel";
import { useEffect, useState } from "react";

const Index = () => {
  const {
    classicalData,
    quantumData,
    isBackendHealthy,
    timingInfo,
    runBothPredictions,
    runSinglePrediction,
    runDemoPredict,
    checkBackendHealth,
  } = useModel();

  // State for the uploaded audio file
  const [currentAudioFile, setCurrentAudioFile] = useState<File | null>(null);

  // Check backend health on component mount
  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  // Handle audio upload
  const handleAudioUpload = async (file: File) => {
    setCurrentAudioFile(file);
    await runBothPredictions(file);
  };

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
              onAudioUpload={handleAudioUpload}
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

            {/* Timing Information Panel */}
            {timingInfo && (
              <div className="glass-card p-6">
                <h3 className="text-lg font-semibold mb-4 flex items-center">
                  ⏱️ Performance Metrics
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="text-center space-y-1">
                    <div className="text-2xl font-bold text-primary">{timingInfo.total_time}ms</div>
                    <div className="text-xs text-muted-foreground">Total Time</div>
                  </div>
                  <div className="text-center space-y-1">
                    <div className="text-2xl font-bold text-secondary">{timingInfo.preprocessing_time}ms</div>
                    <div className="text-xs text-muted-foreground">Preprocessing</div>
                  </div>
                  <div className="text-center space-y-1">
                    <div className="text-2xl font-bold text-success">{timingInfo.inference_time}ms</div>
                    <div className="text-xs text-muted-foreground">Inference</div>
                  </div>
                  <div className="text-center space-y-1">
                    <div className="text-2xl font-bold text-muted-foreground">{timingInfo.overhead_time}ms</div>
                    <div className="text-xs text-muted-foreground">Overhead</div>
                  </div>
                </div>
              </div>
            )}

            {/* Guardian Analysis Panel */}
            <GuardianPanel
              audioFile={currentAudioFile}
              onAnalysisComplete={(result) => {
                console.log('Guardian analysis complete:', result);
              }}
            />

            {/* Central Visualization */}
            <VisualizationPanel
              classicalParams={classicalData.params}
              quantumParams={quantumData.params}
            />

            {/* Expandable Technical Section */}
            {/* <ExpandableSection /> */}
          </main>

          <Footer />
        </div>
      </VenomBeam>
    </>
  );
};

export default Index;
