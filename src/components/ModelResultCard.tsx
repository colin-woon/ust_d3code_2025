import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { ResultData } from "@/pages/Index";
import React from "react";

interface ModelResultCardProps {
  isLoading: boolean;
  data?: ResultData;
  openModal?: (content: React.ReactNode) => void;
  icon: React.ReactNode;
  title: string;
}

const StatItem = ({ label, value, isLoading }: { label: string; value: string; isLoading?: boolean }) => (
  <div className="flex justify-between text-sm">
    <p className="text-gray-400">{label}</p>
    {isLoading ? <Skeleton className="h-5 w-20" /> : <p className="font-medium text-white">{value}</p>}
  </div>
);

const ModelResultCard = ({ isLoading, data, openModal, icon, title }: ModelResultCardProps) => {
  const confidenceValue = data ? Math.round(data.confidence) : 0;

  const handleOpenModal = () => {
    if (openModal && data) {
      openModal(
        <div>
          <h3 className="text-lg font-bold mb-4">{data.isQuantum ? "Quantum Circuit" : "Spectrogram"}</h3>
          <img src={data.spectrogram} alt={data.isQuantum ? "Quantum Circuit" : "Spectrogram"} className="rounded-lg" />
        </div>
      );
    }
  };

  return (
    <Card className="quantum-panel border-accent/30 overflow-hidden">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {icon}
          {title}
        </CardTitle>
        <CardDescription>
          {data?.modelName || (isLoading ? <Skeleton className="h-4 w-48 mt-1" /> : "N/A")}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <StatItem label="Parameters" value={data?.params || "N/A"} isLoading={isLoading} />
        <StatItem label="Model Size" value={data?.size || "N/A"} isLoading={isLoading} />
        <div>
          <div className="flex justify-between mb-1 text-sm">
            <p className="text-gray-400">Confidence</p>
            {isLoading ? <Skeleton className="h-5 w-12" /> : <p className="font-bold text-white">{confidenceValue}%</p>}
          </div>
          {isLoading ? (
            <Skeleton className="h-2 w-full" />
          ) : (
            <Progress value={confidenceValue} className="w-full" />
          )}
        </div>
        <div className="pt-2">
          {isLoading ? (
            <Skeleton className="h-24 w-full" />
          ) : (
            <div
              className="bg-gray-800/50 rounded-lg p-4 flex items-center justify-center cursor-pointer hover:bg-gray-800/80 transition-colors"
              onClick={handleOpenModal}
            >
              <img src={data?.spectrogram} alt="visualization thumbnail" className="h-20" />
            </div>
          )}
        </div>
      </CardContent>
      <CardFooter>
        <Button onClick={handleOpenModal} className="w-full" disabled={isLoading}>
          Expand Visualization
        </Button>
      </CardFooter>
    </Card>
  );
};

export default ModelResultCard;
