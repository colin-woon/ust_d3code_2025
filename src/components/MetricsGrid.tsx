import { memo } from "react";
import { Activity, Zap, HardDrive, Clock } from "lucide-react";

interface MetricItemProps {
  icon: "params" | "size" | "speed" | "activity";
  label: string;
  value: string | number;
  trend?: "up" | "down" | "neutral";
  highlight?: boolean;
}

const iconMap = {
  params: Activity,
  size: HardDrive,
  speed: Clock,
  activity: Zap,
};

export const MetricItem = memo(({ icon, label, value, trend, highlight }: MetricItemProps) => {
  const IconComponent = iconMap[icon];
  
  const getTrendColor = () => {
    if (trend === "up") return "text-success";
    if (trend === "down") return "text-destructive";
    return "text-muted-foreground";
  };

  return (
    <div className={`p-3 rounded-lg border transition-all duration-300 ${
      highlight 
        ? 'border-primary/50 bg-primary/5 shadow-md' 
        : 'border-border/30 bg-card/20'
    }`}>
      <div className="flex items-center space-x-2 mb-1">
        <IconComponent className={`w-4 h-4 ${getTrendColor()}`} />
        <span className="text-sm text-muted-foreground font-medium">{label}</span>
      </div>
      <div className="font-mono font-semibold text-base">
        {typeof value === 'number' ? value.toLocaleString() : value}
      </div>
    </div>
  );
});

interface MetricsGridProps {
  params: string | number;
  size: string;
  processingTime?: number;
  isQuantum?: boolean;
}

export const MetricsGrid = memo(({ params, size, processingTime, isQuantum }: MetricsGridProps) => {
  return (
    <div className="grid grid-cols-2 lg:grid-cols-3 gap-2">
      <MetricItem
        icon="params"
        label="Parameters"
        value={params}
        highlight={isQuantum}
        trend={isQuantum ? "down" : "neutral"}
      />
      <MetricItem
        icon="size"
        label="Model Size"
        value={size}
        highlight={isQuantum}
        trend={isQuantum ? "down" : "neutral"}
      />
      {processingTime && (
        <MetricItem
          icon="speed"
          label="Time"
          value={`${processingTime.toFixed(1)}ms`}
          trend={processingTime < 10 ? "up" : "neutral"}
        />
      )}
    </div>
  );
});

MetricItem.displayName = 'MetricItem';
MetricsGrid.displayName = 'MetricsGrid';
