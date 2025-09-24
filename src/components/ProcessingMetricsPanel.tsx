import React, { memo, useMemo } from 'react';
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { 
  Clock, 
  Mic, 
  Brain, 
  Shield, 
  Zap,
  TrendingUp,
  Activity
} from "lucide-react";
import { GuardianProcessingTime } from '@/types/guardian';

interface ProcessingMetricsPanelProps {
  processingTime: GuardianProcessingTime;
  sttConfidence?: number;
  className?: string;
}

interface MetricCardProps {
  icon: React.ReactNode;
  label: string;
  value: number;
  unit: string;
  color: string;
  percentage: number;
  description: string;
}

const MetricCard = memo(({ 
  icon, 
  label, 
  value, 
  unit, 
  color, 
  percentage, 
  description 
}: MetricCardProps) => (
  <Card className="p-4 bg-secondary/20 hover:bg-secondary/30 transition-colors">
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className={`p-2 rounded-lg ${color}`}>
            {icon}
          </div>
          <span className="text-sm font-medium">{label}</span>
        </div>
        <Badge variant="outline" className="text-xs">
          {percentage.toFixed(1)}%
        </Badge>
      </div>
      
      <div className="space-y-2">
        <div className="flex items-baseline justify-between">
          <span className="text-2xl font-bold">{value}</span>
          <span className="text-sm text-muted-foreground">{unit}</span>
        </div>
        
        <Progress value={percentage} className="h-2" />
        
        <p className="text-xs text-muted-foreground">{description}</p>
      </div>
    </div>
  </Card>
));

MetricCard.displayName = 'MetricCard';

export const ProcessingMetricsPanel = memo(({ 
  processingTime, 
  sttConfidence = 0,
  className = '' 
}: ProcessingMetricsPanelProps) => {
  
  // Calculate percentages and performance insights
  const metrics = useMemo(() => {
    const total = processingTime.total_time;
    
    const sttPercentage = (processingTime.stt_time / total) * 100;
    const voiceAuthPercentage = (processingTime.voice_auth_time / total) * 100;
    const llmPercentage = (processingTime.llm_time / total) * 100;
    const overheadPercentage = 100 - (sttPercentage + voiceAuthPercentage + llmPercentage);
    
    // Performance benchmarks (these could be configurable)
    const benchmarks = {
      stt: 2000, // 2 seconds baseline
      voiceAuth: 500, // 0.5 seconds baseline
      llm: 3000, // 3 seconds baseline
      total: 6000 // 6 seconds baseline
    };
    
    const performanceScores = {
      stt: Math.max(0, Math.min(100, ((benchmarks.stt - processingTime.stt_time) / benchmarks.stt) * 100 + 50)),
      voiceAuth: Math.max(0, Math.min(100, ((benchmarks.voiceAuth - processingTime.voice_auth_time) / benchmarks.voiceAuth) * 100 + 50)),
      llm: Math.max(0, Math.min(100, ((benchmarks.llm - processingTime.llm_time) / benchmarks.llm) * 100 + 50)),
      total: Math.max(0, Math.min(100, ((benchmarks.total - total) / benchmarks.total) * 100 + 50))
    };
    
    return {
      stt: {
        icon: <Mic className="w-4 h-4 text-white" />,
        label: "Speech-to-Text",
        value: processingTime.stt_time,
        unit: "ms",
        color: "bg-blue-500",
        percentage: sttPercentage,
        description: `Converting audio to text with ${Math.round(sttConfidence * 100)}% confidence`,
        performance: performanceScores.stt
      },
      voiceAuth: {
        icon: <Shield className="w-4 h-4 text-white" />,
        label: "Voice Authentication",
        value: processingTime.voice_auth_time,
        unit: "ms",
        color: "bg-emerald-500",
        percentage: voiceAuthPercentage,
        description: "Analyzing voice patterns for authenticity",
        performance: performanceScores.voiceAuth
      },
      llm: {
        icon: <Brain className="w-4 h-4 text-white" />,
        label: "LLM Analysis",
        value: processingTime.llm_time,
        unit: "ms",
        color: "bg-purple-500",
        percentage: llmPercentage,
        description: "AI analysis for scam pattern detection",
        performance: performanceScores.llm
      },
      total: {
        icon: <Zap className="w-4 h-4 text-white" />,
        label: "Total Processing",
        value: total,
        unit: "ms",
        color: "bg-amber-500",
        percentage: 100,
        description: "End-to-end processing time",
        performance: performanceScores.total
      }
    };
  }, [processingTime, sttConfidence]);

  // Waterfall visualization data
  const waterfallData = useMemo(() => [
    { 
      name: 'STT', 
      value: processingTime.stt_time, 
      color: 'bg-blue-500',
      cumulative: processingTime.stt_time
    },
    { 
      name: 'Voice Auth', 
      value: processingTime.voice_auth_time, 
      color: 'bg-emerald-500',
      cumulative: processingTime.stt_time + processingTime.voice_auth_time
    },
    { 
      name: 'LLM Analysis', 
      value: processingTime.llm_time, 
      color: 'bg-purple-500',
      cumulative: processingTime.stt_time + processingTime.voice_auth_time + processingTime.llm_time
    }
  ], [processingTime]);

  const getPerformanceColor = (score: number) => {
    if (score >= 80) return 'text-emerald-500';
    if (score >= 60) return 'text-amber-500';
    return 'text-red-500';
  };

  const getPerformanceLabel = (score: number) => {
    if (score >= 80) return 'Excellent';
    if (score >= 60) return 'Good';
    if (score >= 40) return 'Fair';
    return 'Needs Improvement';
  };

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Performance Overview */}
      <Card className="quantum-panel p-6">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold flex items-center gap-2">
            <Activity className="w-5 h-5" />
            Processing Performance
          </h3>
          <div className="flex items-center gap-2">
            <TrendingUp className={`w-4 h-4 ${getPerformanceColor(metrics.total.performance)}`} />
            <span className={`text-sm font-medium ${getPerformanceColor(metrics.total.performance)}`}>
              {getPerformanceLabel(metrics.total.performance)}
            </span>
          </div>
        </div>

        {/* Waterfall Chart */}
        <div className="space-y-4">
          <h4 className="text-sm font-medium text-muted-foreground">Processing Timeline</h4>
          <div className="relative">
            <div className="flex items-center h-8 bg-secondary/30 rounded overflow-hidden">
              {waterfallData.map((item, index) => (
                <div
                  key={item.name}
                  className={`${item.color} h-full relative group transition-all duration-300 hover:opacity-80`}
                  style={{ 
                    width: `${(item.value / processingTime.total_time) * 100}%` 
                  }}
                >
                  <div className="absolute inset-0 flex items-center justify-center text-white text-xs font-medium">
                    {item.value > 200 ? `${item.value}ms` : ''}
                  </div>
                  
                  {/* Tooltip */}
                  <div className="absolute bottom-full left-1/2 transform -translate-x-1/2 mb-2 px-2 py-1 bg-black text-white text-xs rounded opacity-0 group-hover:opacity-100 transition-opacity whitespace-nowrap z-10">
                    {item.name}: {item.value}ms
                  </div>
                </div>
              ))}
            </div>
            
            {/* Timeline labels */}
            <div className="flex justify-between mt-2 text-xs text-muted-foreground">
              <span>0ms</span>
              <span>{processingTime.total_time}ms</span>
            </div>
          </div>
        </div>
      </Card>

      {/* Detailed Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard {...metrics.stt} />
        <MetricCard {...metrics.voiceAuth} />
        <MetricCard {...metrics.llm} />
        <MetricCard {...metrics.total} />
      </div>

      {/* Performance Insights */}
      <Card className="quantum-panel p-4">
        <h4 className="text-sm font-medium mb-3">Performance Insights</h4>
        <div className="space-y-2 text-sm">
          {processingTime.stt_time > 3000 && (
            <div className="flex items-center gap-2 text-amber-600">
              <Clock className="w-4 h-4" />
              <span>STT processing is slower than optimal. Consider audio preprocessing or chunking.</span>
            </div>
          )}
          
          {processingTime.llm_time > 5000 && (
            <div className="flex items-center gap-2 text-amber-600">
              <Brain className="w-4 h-4" />
              <span>LLM analysis is taking longer than expected. Model optimization may be needed.</span>
            </div>
          )}
          
          {processingTime.total_time < 2000 && (
            <div className="flex items-center gap-2 text-emerald-600">
              <Zap className="w-4 h-4" />
              <span>Excellent performance! Processing completed efficiently.</span>
            </div>
          )}
          
          {sttConfidence < 0.8 && (
            <div className="flex items-center gap-2 text-red-600">
              <Mic className="w-4 h-4" />
              <span>Low STT confidence detected. Audio quality may be impacting accuracy.</span>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
});

ProcessingMetricsPanel.displayName = 'ProcessingMetricsPanel';



