import ModelResultCard from "@/components/ModelResultCard";
import { ResultData } from "@/pages/Index";
import { Card, CardContent } from "./ui/card";
import { BrainCircuit, Cpu } from "lucide-react";

interface AnalysisCanvasProps {
  status: "idle" | "processing" | "complete" | "error";
  classicalResults: ResultData | null;
  quantumResults: ResultData | null;
  openModal: (content: React.ReactNode) => void;
}

export const AnalysisCanvas = ({
  status,
  classicalResults,
  quantumResults,
  openModal,
}: AnalysisCanvasProps) => {
  if (status === "idle") {
    return (
      <Card className="quantum-panel border-accent/30 flex items-center justify-center h-64">
        <CardContent className="text-center text-gray-400">
          <p>Upload an audio file and run the analysis</p>
          <p>to see the results here.</p>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-8">
      {status === "processing" && (
        <>
          <ModelResultCard isLoading={true} icon={<Cpu />} title="Classical Model" />
          <ModelResultCard isLoading={true} icon={<BrainCircuit />} title="Quantum-Trained Model" />
        </>
      )}

      {status === "complete" && (
        <>
          {classicalResults && (
            <ModelResultCard
              isLoading={false}
              data={classicalResults}
              openModal={openModal}
              icon={<Cpu />}
              title="Classical Model"
            />
          )}
          {quantumResults && (
            <ModelResultCard
              isLoading={false}
              data={quantumResults}
              openModal={openModal}
              icon={<BrainCircuit />}
              title="Quantum-Trained Model"
            />
          )}
        </>
      )}
       {status === "error" && (
        <Card className="quantum-panel border-destructive/50 flex items-center justify-center h-64">
        <CardContent className="text-center text-destructive">
          <p>An error occurred during analysis.</p>
          <p>Please try again.</p>
        </CardContent>
      </Card>
      )}
    </div>
  );
};
