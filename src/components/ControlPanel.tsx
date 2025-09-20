import { EnhancedUploadArea } from "./EnhancedUploadArea";
import { useState, memo } from "react";

interface ControlPanelProps {
  onRunDemo: () => Promise<void>;
  onAudioUpload: (file: File) => Promise<void>;
  isBackendHealthy: boolean;
}

export const ControlPanel = memo(({ onRunDemo, onAudioUpload, isBackendHealthy }: ControlPanelProps) => {
  const [isProcessing, setIsProcessing] = useState(false);

  const handleFileUpload = async (file: File) => {
    setIsProcessing(true);
    try {
      await onAudioUpload(file);
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <EnhancedUploadArea
      onFileUpload={handleFileUpload}
      isProcessing={isProcessing}
      isBackendHealthy={isBackendHealthy}
      acceptedFormats={['wav', 'mp3', 'mpeg', 'm4a', 'flac']}
      maxFileSize={10}
    />
  );
});
