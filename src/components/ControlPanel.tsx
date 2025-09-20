import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Mic, Upload, FolderOpen, Play, Pause } from "lucide-react";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { useState } from "react";

export const ControlPanel = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [compareMode, setCompareMode] = useState(true);

  const handleMicToggle = () => {
    setIsRecording(!isRecording);
  };

  return (
    <Card className="quantum-panel border-accent/30">
      <div className="space-y-4">
        <h3 className="text-lg font-semibold flex items-center">
          🎛️ Input Controls
        </h3>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <Button 
            variant={isRecording ? "destructive" : "default"}
            size="sm" 
            onClick={handleMicToggle}
            className="flex-col h-16 neural-glow"
          >
            {isRecording ? (
              <Pause className="w-5 h-5 mb-1" />
            ) : (
              <Mic className="w-5 h-5 mb-1" />
            )}
            <span className="text-xs">
              {isRecording ? "Stop Rec" : "Start Mic"}
            </span>
          </Button>

          <Button variant="secondary" size="sm" className="flex-col h-16 neural-glow">
            <Upload className="w-5 h-5 mb-1" />
            <span className="text-xs">Upload Clip</span>
          </Button>

          <Button variant="ghost" size="sm" className="flex-col h-16 neural-glow">
            <FolderOpen className="w-5 h-5 mb-1" />
            <span className="text-xs">Demo Clips</span>
          </Button>

          <Button variant="default" size="sm" className="flex-col h-16 neural-glow">
            <Play className="w-5 h-5 mb-1" />
            <span className="text-xs">Run Both</span>
          </Button>
        </div>

        <div className="flex items-center space-x-2 pt-2 border-t border-border">
          <Label htmlFor="compare-mode" className="text-sm">Mode:</Label>
          <Switch 
            id="compare-mode" 
            checked={compareMode}
            onCheckedChange={setCompareMode}
          />
          <span className="text-sm text-muted-foreground">
            {compareMode ? "Compare Classical vs Quantum" : "Single Prediction"}
          </span>
        </div>
      </div>
    </Card>
  );
};