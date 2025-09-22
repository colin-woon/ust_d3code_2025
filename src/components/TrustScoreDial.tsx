import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { AlertTriangle, Shield, ShieldAlert, ShieldCheck } from "lucide-react";

interface TrustScoreDialProps {
  trustScore: number;
  voiceAuthScore: number;
  contentRiskScore: number;
  riskLevel: 'low' | 'medium' | 'high';
  explanation: string;
}

export const TrustScoreDial = ({
  trustScore,
  voiceAuthScore,
  contentRiskScore,
  riskLevel,
  explanation
}: TrustScoreDialProps) => {
  // Determine colors and icons based on risk level
  const getRiskStyles = () => {
    switch (riskLevel) {
      case 'high':
        return {
          color: 'text-red-500',
          bgColor: 'bg-red-500/10',
          borderColor: 'border-red-500/30',
          icon: <ShieldAlert className="w-8 h-8 text-red-500" />,
          progressColor: 'bg-red-500'
        };
      case 'medium':
        return {
          color: 'text-amber-500',
          bgColor: 'bg-amber-500/10',
          borderColor: 'border-amber-500/30',
          icon: <AlertTriangle className="w-8 h-8 text-amber-500" />,
          progressColor: 'bg-amber-500'
        };
      case 'low':
        return {
          color: 'text-emerald-500',
          bgColor: 'bg-emerald-500/10',
          borderColor: 'border-emerald-500/30',
          icon: <ShieldCheck className="w-8 h-8 text-emerald-500" />,
          progressColor: 'bg-emerald-500'
        };
    }
  };

  const styles = getRiskStyles();
  const trustPercentage = Math.round(trustScore * 100);
  const voicePercentage = Math.round(voiceAuthScore * 100);
  const contentSafetyPercentage = Math.round((1 - contentRiskScore) * 100);

  return (
    <Card className={`quantum-panel ${styles.borderColor} ${styles.bgColor}`}>
      <div className="space-y-6">
        {/* Header with icon and main score */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            {styles.icon}
            <div>
              <h3 className="text-lg font-semibold">Trust Score Analysis</h3>
              <p className={`text-sm ${styles.color} font-medium uppercase`}>
                {riskLevel} RISK
              </p>
            </div>
          </div>
          <div className="text-right">
            <div className={`text-3xl font-bold ${styles.color}`}>
              {trustPercentage}%
            </div>
            <p className="text-xs text-muted-foreground">Overall Trust</p>
          </div>
        </div>

        {/* Trust Score Progress Bar */}
        <div className="space-y-2">
          <div className="flex justify-between text-sm">
            <span className="text-muted-foreground">Composite Trust Score</span>
            <span className={`font-medium ${styles.color}`}>{trustPercentage}%</span>
          </div>
          <div className="relative h-3 bg-secondary rounded-full overflow-hidden">
            <div
              className={`absolute inset-y-0 left-0 ${styles.progressColor} transition-all duration-500`}
              style={{ width: `${trustPercentage}%` }}
            />
          </div>
        </div>

        {/* Component Scores */}
        <div className="space-y-3 pt-3 border-t border-border/50">
          {/* Voice Authentication */}
          <div className="space-y-1">
            <div className="flex justify-between text-sm">
              <span className="text-muted-foreground flex items-center gap-2">
                <Shield className="w-4 h-4" />
                Voice Authentication
              </span>
              <span className="font-medium">{voicePercentage}%</span>
            </div>
            <Progress value={voicePercentage} className="h-2" />
          </div>

          {/* Content Safety */}
          <div className="space-y-1">
            <div className="flex justify-between text-sm">
              <span className="text-muted-foreground flex items-center gap-2">
                <Shield className="w-4 h-4" />
                Content Safety
              </span>
              <span className="font-medium">{contentSafetyPercentage}%</span>
            </div>
            <Progress value={contentSafetyPercentage} className="h-2" />
          </div>
        </div>

        {/* Explanation */}
        <div className={`p-3 rounded-lg ${styles.bgColor} border ${styles.borderColor}`}>
          <p className="text-sm leading-relaxed">{explanation}</p>
        </div>

        {/* Score Breakdown */}
        <div className="grid grid-cols-3 gap-2 text-center text-xs">
          <div className="p-2 bg-secondary/50 rounded">
            <div className="font-medium">Voice</div>
            <div className="text-muted-foreground">{voicePercentage}%</div>
          </div>
          <div className="p-2 bg-secondary/50 rounded">
            <div className="font-medium">Content</div>
            <div className="text-muted-foreground">{contentSafetyPercentage}%</div>
          </div>
          <div className={`p-2 rounded ${styles.bgColor}`}>
            <div className="font-medium">Trust</div>
            <div className={styles.color}>{trustPercentage}%</div>
          </div>
        </div>
      </div>
    </Card>
  );
};