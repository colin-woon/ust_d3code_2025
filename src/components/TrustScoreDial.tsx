import React, { memo, useMemo } from 'react';
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  AlertTriangle,
  Shield,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  TrendingDown,
  Minus,
  BarChart3,
  Info,
  Download,
  Lock
} from "lucide-react";

// Updated to support new risk levels
type RiskLevel = 'very_low' | 'low' | 'medium' | 'high' | 'very_high';

interface TrustScoreDialProps {
  trustScore: number;
  voiceAuthScore: number;
  contentRiskScore: number;
  riskLevel: RiskLevel;
  explanation: string;
  sttConfidence?: number;
  className?: string;
  showDetailedBreakdown?: boolean;
  onExport?: () => void;
}

export const TrustScoreDial = memo(({
  trustScore,
  voiceAuthScore,
  contentRiskScore,
  riskLevel,
  explanation,
  sttConfidence = 0,
  className = '',
  showDetailedBreakdown = true,
  onExport
}: TrustScoreDialProps) => {

  // Enhanced risk analysis with more granular scoring
  const riskAnalysis = useMemo(() => {
    const trustPercentage = Math.round(trustScore * 100);
    const voicePercentage = Math.round(voiceAuthScore * 100);
    const contentSafetyPercentage = Math.round((1 - contentRiskScore) * 100);
    const sttPercentage = Math.round(sttConfidence * 100);

    // Calculate reliability score based on multiple factors
    const reliabilityScore = Math.round(
      (trustScore * 0.4 + voiceAuthScore * 0.3 + (1 - contentRiskScore) * 0.2 + sttConfidence * 0.1) * 100
    );

    // Score trends (mock - in real app these would be compared to historical data)
    const getTrend = (score: number) => {
      if (score >= 80) return { direction: 'up', icon: TrendingUp, color: 'text-emerald-500' };
      if (score >= 60) return { direction: 'stable', icon: Minus, color: 'text-amber-500' };
      return { direction: 'down', icon: TrendingDown, color: 'text-red-500' };
    };

    return {
      trustPercentage,
      voicePercentage,
      contentSafetyPercentage,
      sttPercentage,
      reliabilityScore,
      trends: {
        trust: getTrend(trustPercentage),
        voice: getTrend(voicePercentage),
        content: getTrend(contentSafetyPercentage)
      }
    };
  }, [trustScore, voiceAuthScore, contentRiskScore, sttConfidence]);

  // Enhanced risk styling with new granular levels
  const riskStyles = useMemo(() => {
    const baseStyles = {
      very_high: {
        color: 'text-red-600',
        bgColor: 'bg-red-600/10',
        borderColor: 'border-red-600/30',
        icon: <ShieldAlert className="w-8 h-8 text-red-600" />,
        progressColor: 'bg-red-600',
        badge: 'destructive' as const,
        label: 'CRITICAL RISK'
      },
      high: {
        color: 'text-red-500',
        bgColor: 'bg-red-500/10',
        borderColor: 'border-red-500/30',
        icon: <ShieldAlert className="w-8 h-8 text-red-500" />,
        progressColor: 'bg-red-500',
        badge: 'destructive' as const,
        label: 'HIGH RISK'
      },
      medium: {
        color: 'text-amber-500',
        bgColor: 'bg-amber-500/10',
        borderColor: 'border-amber-500/30',
        icon: <AlertTriangle className="w-8 h-8 text-amber-500" />,
        progressColor: 'bg-amber-500',
        badge: 'default' as const,
        label: 'MODERATE RISK'
      },
      low: {
        color: 'text-emerald-500',
        bgColor: 'bg-emerald-500/10',
        borderColor: 'border-emerald-500/30',
        icon: <ShieldCheck className="w-8 h-8 text-emerald-500" />,
        progressColor: 'bg-emerald-500',
        badge: 'secondary' as const,
        label: 'LOW RISK'
      },
      very_low: {
        color: 'text-emerald-600',
        bgColor: 'bg-emerald-600/10',
        borderColor: 'border-emerald-600/30',
        icon: <ShieldCheck className="w-8 h-8 text-emerald-600" />,
        progressColor: 'bg-emerald-600',
        badge: 'secondary' as const,
        label: 'MINIMAL RISK'
      }
    };

    return baseStyles[riskLevel] || baseStyles.medium;
  }, [riskLevel]);

  // Risk level summary message
  const getRiskSummary = (level: RiskLevel, trustScore: number) => {
    const scenarios = {
      very_high: "⚠️ CRITICAL: High probability of scam activity detected. Exercise extreme caution.",
      high: "🔴 HIGH RISK: Multiple suspicious indicators found. Verify independently before proceeding.",
      medium: "🟡 MODERATE: Some concerning elements detected. Additional verification recommended.",
      low: "🟢 LOW RISK: Generally appears legitimate with minor concerns.",
      very_low: "✅ MINIMAL RISK: Strong indicators of legitimacy. Appears trustworthy."
    };
    return scenarios[level] || scenarios.medium;
  };

  const exportAnalysis = () => {
    const analysisData = {
      timestamp: new Date().toISOString(),
      scores: {
        trust_score: trustScore,
        voice_auth_score: voiceAuthScore,
        content_risk_score: contentRiskScore,
        stt_confidence: sttConfidence,
        reliability_score: riskAnalysis.reliabilityScore / 100
      },
      risk_level: riskLevel,
      explanation
    };
    
    const blob = new Blob([JSON.stringify(analysisData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `trust-analysis-${new Date().toISOString().split('T')[0]}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    
    onExport?.();
  };

  const ScoreCard = ({ 
    title, 
    value, 
    trend, 
    icon: Icon, 
    description,
    color = "text-foreground" 
  }: {
    title: string;
    value: number;
    trend: any;
    icon: React.ElementType;
    description: string;
    color?: string;
  }) => (
    <Card className="p-3 bg-secondary/20 hover:bg-secondary/30 transition-colors">
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Icon className="w-4 h-4 text-muted-foreground" />
            <span className="text-sm font-medium">{title}</span>
          </div>
          <trend.icon className={`w-4 h-4 ${trend.color}`} />
        </div>
        
        <div className="space-y-1">
          <div className={`text-2xl font-bold ${color}`}>
            {value}%
          </div>
          <Progress value={value} className="h-2" />
          <p className="text-xs text-muted-foreground">{description}</p>
        </div>
      </div>
    </Card>
  );

  return (
    <div className={`space-y-4 ${className}`}>
      {/* Main Trust Score Card */}
      <Card className={`quantum-panel ${riskStyles.borderColor} ${riskStyles.bgColor}`}>
        <div className="p-6 space-y-6">
          {/* Header with enhanced controls */}
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              {riskStyles.icon}
              <div>
                <h3 className="text-lg font-semibold">Trust Score Analysis</h3>
                <div className="flex items-center gap-2">
                  <Badge variant={riskStyles.badge} className="text-xs">
                    {riskLevel.toUpperCase()} RISK
                  </Badge>
                  <span className="text-xs text-muted-foreground">
                    Reliability: {riskAnalysis.reliabilityScore}%
                  </span>
                </div>
              </div>
            </div>
            
            <div className="flex items-center gap-3">
              <div className="text-right">
                <div className={`text-3xl font-bold ${riskStyles.color}`}>
                  {riskAnalysis.trustPercentage}%
                </div>
                <p className="text-xs text-muted-foreground">Overall Trust</p>
              </div>
              
              {onExport && (
                <Button variant="outline" size="sm" onClick={exportAnalysis}>
                  <Download className="w-4 h-4" />
                </Button>
              )}
            </div>
          </div>

          {/* Main Trust Score with Enhanced Visualization */}
          <div className="space-y-3">
            <div className="flex justify-between items-center text-sm">
              <span className="text-muted-foreground">Composite Trust Score</span>
              <div className="flex items-center gap-2">
                <span className={`font-medium ${riskStyles.color}`}>
                  {riskAnalysis.trustPercentage}%
                </span>
                <riskAnalysis.trends.trust.icon className={`w-4 h-4 ${riskAnalysis.trends.trust.color}`} />
              </div>
            </div>
            
            <div className="relative h-4 bg-secondary rounded-full overflow-hidden">
              <div
                className={`absolute inset-y-0 left-0 ${riskStyles.progressColor} transition-all duration-1000 ease-out`}
                style={{ width: `${riskAnalysis.trustPercentage}%` }}
              />
              {/* Threshold markers */}
              <div className="absolute inset-y-0 left-1/2 w-0.5 bg-border"></div>
              <div className="absolute inset-y-0 left-3/4 w-0.5 bg-border"></div>
            </div>
            
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Untrustworthy</span>
              <span>Neutral</span>
              <span>Trusted</span>
              <span>Highly Trusted</span>
            </div>
          </div>

          {/* Explanation with enhanced formatting */}
          <div className={`p-4 rounded-lg ${riskStyles.bgColor} border ${riskStyles.borderColor}`}>
            <div className="flex items-start gap-2">
              <Info className={`w-4 h-4 mt-0.5 ${riskStyles.color}`} />
              <div>
                <p className="text-sm leading-relaxed">{explanation}</p>
              </div>
            </div>
          </div>
        </div>
      </Card>

      {/* Detailed Breakdown (Conditional) */}
      {showDetailedBreakdown && (
        <Tabs defaultValue="scores" className="w-full">
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="scores">Score Breakdown</TabsTrigger>
            <TabsTrigger value="components">Components</TabsTrigger>
          </TabsList>
          
          <TabsContent value="scores" className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
              <ScoreCard
                title="Voice Auth"
                value={riskAnalysis.voicePercentage}
                trend={riskAnalysis.trends.voice}
                icon={Shield}
                description="Speaker authenticity verification"
                color={riskAnalysis.voicePercentage >= 70 ? 'text-emerald-500' : riskAnalysis.voicePercentage >= 40 ? 'text-amber-500' : 'text-red-500'}
              />
              
              <ScoreCard
                title="Content Safety"
                value={riskAnalysis.contentSafetyPercentage}
                trend={riskAnalysis.trends.content}
                icon={ShieldCheck}
                description="Risk pattern analysis"
                color={riskAnalysis.contentSafetyPercentage >= 80 ? 'text-emerald-500' : riskAnalysis.contentSafetyPercentage >= 60 ? 'text-amber-500' : 'text-red-500'}
              />
              
              <ScoreCard
                title="STT Confidence"
                value={riskAnalysis.sttPercentage}
                trend={{ icon: Minus, color: 'text-muted-foreground' }}
                icon={BarChart3}
                description="Speech recognition accuracy"
                color={riskAnalysis.sttPercentage >= 90 ? 'text-emerald-500' : riskAnalysis.sttPercentage >= 70 ? 'text-amber-500' : 'text-red-500'}
              />
              
              <ScoreCard
                title="Reliability"
                value={riskAnalysis.reliabilityScore}
                trend={riskAnalysis.trends.trust}
                icon={TrendingUp}
                description="Overall system confidence"
                color={riskStyles.color}
              />
            </div>
          </TabsContent>
          
          <TabsContent value="components" className="space-y-4">
            <div className="grid grid-cols-3 gap-3">
              <Card className="p-4 text-center bg-secondary/20">
                <div className="space-y-2">
                  <Shield className="w-6 h-6 mx-auto text-muted-foreground" />
                  <div className="text-lg font-bold">{riskAnalysis.voicePercentage}%</div>
                  <div className="text-xs text-muted-foreground">Voice Authentication</div>
                  <Progress value={riskAnalysis.voicePercentage} className="h-1" />
                </div>
              </Card>
              
              <Card className="p-4 text-center bg-secondary/20">
                <div className="space-y-2">
                  <ShieldCheck className="w-6 h-6 mx-auto text-muted-foreground" />
                  <div className="text-lg font-bold">{riskAnalysis.contentSafetyPercentage}%</div>
                  <div className="text-xs text-muted-foreground">Content Safety</div>
                  <Progress value={riskAnalysis.contentSafetyPercentage} className="h-1" />
                </div>
              </Card>
              
              <Card className={`p-4 text-center ${riskStyles.bgColor} ${riskStyles.borderColor} border`}>
                <div className="space-y-2">
                  <AlertTriangle className={`w-6 h-6 mx-auto ${riskStyles.color}`} />
                  <div className={`text-lg font-bold ${riskStyles.color}`}>{riskAnalysis.trustPercentage}%</div>
                  <div className="text-xs text-muted-foreground">Final Trust Score</div>
                  <Progress value={riskAnalysis.trustPercentage} className="h-1" />
                </div>
              </Card>
            </div>
          </TabsContent>
        </Tabs>
      )}
    </div>
  );
});

TrustScoreDial.displayName = 'TrustScoreDial';