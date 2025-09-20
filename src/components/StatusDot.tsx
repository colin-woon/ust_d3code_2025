import { memo } from "react";

interface StatusDotProps {
  isActive: boolean;
  status?: "processing" | "ready" | "error" | "success";
  size?: "sm" | "md" | "lg";
  showLabel?: boolean;
  label?: string;
}

export const StatusDot = memo(({ 
  isActive, 
  status = "ready", 
  size = "md", 
  showLabel = false,
  label 
}: StatusDotProps) => {
  const sizeClasses = {
    sm: "w-2 h-2",
    md: "w-3 h-3", 
    lg: "w-4 h-4"
  };

  const getStatusClasses = () => {
    if (!isActive) return "bg-muted";
    
    switch (status) {
      case "processing":
        return "bg-primary animate-quantum-pulse shadow-lg shadow-primary/30";
      case "success":
        return "bg-success animate-pulse shadow-lg shadow-success/30";
      case "error":
        return "bg-destructive animate-pulse shadow-lg shadow-destructive/30";
      default:
        return "bg-secondary animate-quantum-pulse shadow-lg shadow-secondary/30";
    }
  };

  const getStatusText = () => {
    if (!isActive) return "Idle";
    
    switch (status) {
      case "processing":
        return "Processing";
      case "success":
        return "Complete";
      case "error":
        return "Error";
      default:
        return "Ready";
    }
  };

  return (
    <div className="flex items-center space-x-2">
      <div 
        className={`${sizeClasses[size]} rounded-full transition-all duration-300 ${getStatusClasses()}`}
        aria-label={`Status: ${getStatusText()}`}
      />
      {showLabel && (
        <span className="text-xs text-muted-foreground font-medium">
          {label || getStatusText()}
        </span>
      )}
    </div>
  );
});

StatusDot.displayName = 'StatusDot';
