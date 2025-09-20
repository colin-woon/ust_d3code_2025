import { memo } from "react";
import { Shield, AlertTriangle, CheckCircle, Clock } from "lucide-react";

interface CircularConfidenceProps {
  confidence: number;
  prediction: "REAL" | "FAKE" | "PROCESSING" | "READY";
  size?: "sm" | "md" | "lg";
  showBreakdown?: boolean;
  animate?: boolean;
}

export const CircularConfidence = memo(({ 
  confidence, 
  prediction, 
  size = "md",
  showBreakdown = false,
  animate = true 
}: CircularConfidenceProps) => {
  const sizeClasses = {
    sm: "w-16 h-16",
    md: "w-24 h-24", 
    lg: "w-32 h-32"
  };

  const textSizes = {
    sm: "text-sm",
    md: "text-base",
    lg: "text-lg"
  };

  const strokeWidth = size === "lg" ? 8 : size === "md" ? 6 : 4;
  const radius = size === "lg" ? 56 : size === "md" ? 42 : 28;
  const circumference = 2 * Math.PI * radius;
  const strokeDasharray = circumference;
  const strokeDashoffset = circumference - (confidence / 100) * circumference;

  const getPredictionIcon = () => {
    switch (prediction) {
      case "REAL":
        return <CheckCircle className="w-5 h-5 text-success" />;
      case "FAKE":
        return <AlertTriangle className="w-5 h-5 text-destructive" />;
      case "PROCESSING":
        return <Clock className="w-5 h-5 text-primary animate-spin" />;
      default:
        return <Shield className="w-5 h-5 text-muted-foreground" />;
    }
  };

  const getPredictionColor = () => {
    if (prediction === "REAL") return "stroke-success";
    if (prediction === "FAKE") return "stroke-destructive";
    if (prediction === "PROCESSING") return "stroke-primary";
    return "stroke-muted";
  };

  const getConfidenceLevel = () => {
    if (confidence >= 90) return { level: "Very High", color: "text-success" };
    if (confidence >= 75) return { level: "High", color: "text-primary" };
    if (confidence >= 60) return { level: "Medium", color: "text-secondary" };
    return { level: "Low", color: "text-destructive" };
  };

  const confidenceLevel = getConfidenceLevel();

  return (
    <div className="flex flex-col items-center space-y-3">
      <div className="relative">
        <svg className={`${sizeClasses[size]} -rotate-90 transition-all duration-500`}>
          {/* Background circle */}
          <circle
            cx="50%"
            cy="50%"
            r={radius}
            stroke="hsl(var(--muted) / 0.3)"
            strokeWidth={strokeWidth}
            fill="none"
          />
          {/* Progress circle */}
          <circle
            cx="50%"
            cy="50%"
            r={radius}
            className={getPredictionColor()}
            strokeWidth={strokeWidth}
            fill="none"
            strokeLinecap="round"
            strokeDasharray={strokeDasharray}
            strokeDashoffset={animate ? strokeDashoffset : 0}
            style={{
              transition: animate ? 'stroke-dashoffset 1s ease-in-out' : 'none',
              filter: 'drop-shadow(0 0 8px currentColor)'
            }}
          />
        </svg>
        
        {/* Center content */}
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <div className={`font-bold ${textSizes[size]} font-mono`}>
            {prediction === "PROCESSING" ? "..." : `${confidence}%`}
          </div>
          {size !== "sm" && (
            <div className="flex items-center mt-1">
              {getPredictionIcon()}
            </div>
          )}
        </div>
      </div>

      {/* Prediction label */}
      <div className="text-center">
        <div className={`font-bold ${textSizes[size]} ${
          prediction === "REAL" ? "text-success" : 
          prediction === "FAKE" ? "text-destructive" : 
          "text-muted-foreground"
        }`}>
          {prediction}
        </div>
        
        {showBreakdown && prediction !== "PROCESSING" && prediction !== "READY" && (
          <div className="mt-2 text-sm space-y-1">
            <div className={`font-medium ${confidenceLevel.color}`}>
              {confidenceLevel.level} Confidence
            </div>
            
            {prediction === "REAL" && (
              <div className="text-muted-foreground">
                Real: {confidence}% • Fake: {100 - confidence}%
              </div>
            )}
            
            {prediction === "FAKE" && (
              <div className="text-muted-foreground">
                Fake: {confidence}% • Real: {100 - confidence}%
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
});

CircularConfidence.displayName = 'CircularConfidence';
