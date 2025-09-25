import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Mic, Upload, FolderOpen, Play, Pause } from "lucide-react";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { useState, useRef } from "react";

interface ControlPanelProps {
  onRunDemo: () => Promise<void>;
  onAudioUpload: (file: File) => Promise<void>;
  isBackendHealthy: boolean;
}

export const ControlPanel = ({ onRunDemo, onAudioUpload, isBackendHealthy }: ControlPanelProps) => {
  const [isRecording, setIsRecording] = useState(false);
  const [compareMode, setCompareMode] = useState(true);
  const [isRunning, setIsRunning] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleMicToggle = () => {
    setIsRecording(!isRecording);
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    // Validate file type
    const validTypes = ['audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/m4a', 'audio/flac', 'audio/mp4', 'audio/x-m4a'];
    if (!validTypes.includes(file.type)) {
      alert('Please upload a valid audio file (WAV, MP3, M4A, FLAC)');
      return;
    }

    // Validate file size (max 10MB)
    if (file.size > 10 * 1024 * 1024) {
      alert('File too large. Please upload a file smaller than 10MB.');
      return;
    }

    setIsRunning(true);
    try {
      await onAudioUpload(file);
    } catch (error) {
      console.error('Upload error:', error);
      alert('Error processing audio file. Please try again.');
    } finally {
      setIsRunning(false);
      // Reset file input
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const handleDemoRun = async () => {
    setIsRunning(true);
    try {
      await onRunDemo();
    } catch (error) {
      console.error('Demo error:', error);
      alert('Error running demo. Please try again.');
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <Card className="quantum-panel border-accent/30">
      <div className="space-y-4">
        <h3 className="text-lg font-semibold flex items-center">
          🎛️ Input Controls
          {isBackendHealthy && (
            <span className="ml-2 w-2 h-2 bg-success rounded-full animate-quantum-pulse"></span>
          )}
        </h3>

        <div className="grid grid-cols-1 gap-3">
          {/* <Button
            variant={isRecording ? "destructive" : "default"}
            size="sm"
            onClick={handleMicToggle}
            className="flex-col h-16 neural-glow"
            disabled={!isBackendHealthy}
          >
            {isRecording ? (
              <Pause className="w-5 h-5 mb-1" />
            ) : (
              <Mic className="w-5 h-5 mb-1" />
            )}
            <span className="text-xs">
              {isRecording ? "Stop Rec" : "Start Mic"}
            </span>
          </Button> */}

          <Button
            variant="secondary"
            size="sm"
            className="flex-col h-16 neural-glow"
            onClick={handleUploadClick}
            disabled={isRunning}
          >
            <Upload className="w-5 h-5 mb-1" />
            <span className="text-xs">Upload Audio</span>
          </Button>

          {/* <Button
            variant="ghost"
            size="sm"
            className="flex-col h-16 neural-glow"
            onClick={handleDemoRun}
            disabled={isRunning}
          >
            <FolderOpen className="w-5 h-5 mb-1" />
            <span className="text-xs">Run Demo</span>
          </Button> */}

          {/* <Button
            variant="default"
            size="sm"
            className="flex-col h-16 neural-glow"
            onClick={handleDemoRun}
            disabled={isRunning}
          >
            {isRunning ? (
              <Pause className="w-5 h-5 mb-1 animate-spin" />
            ) : (
              <Play className="w-5 h-5 mb-1" />
            )}
            <span className="text-xs">
              {isRunning ? "Processing..." : "Run Both"}
            </span>
          </Button> */}
        </div>

        {/* Hidden file input */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.m4a,.flac"
          onChange={handleFileUpload}
          style={{ display: 'none' }}
        />

        {/* <div className="flex items-center space-x-2 pt-2 border-t border-border">
          <Label htmlFor="compare-mode" className="text-sm">Mode:</Label>
          <Switch
            id="compare-mode"
            checked={compareMode}
            onCheckedChange={setCompareMode}
          />
          <span className="text-sm text-muted-foreground">
            {compareMode ? "Compare Classical vs Quantum" : "Single Prediction"}
          </span>
        </div> */}
      </div>
    </Card>
  );
};
