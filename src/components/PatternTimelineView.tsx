import React, { memo, useMemo, useState } from 'react';
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { 
  AlertTriangle, 
  MessageSquareWarning, 
  Clock, 
  TrendingUp,
  Target,
  Filter,
  Eye,
  EyeOff
} from "lucide-react";
import { DetectedPattern, TranscriptSegment } from '@/types/guardian';

interface PatternTimelineViewProps {
  patterns: DetectedPattern[];
  segments: TranscriptSegment[];
  className?: string;
  onPatternClick?: (pattern: DetectedPattern) => void;
}

interface TimelinePatternData {
  pattern: DetectedPattern;
  segments: TranscriptSegment[];
  timeRange: {
    start: number;
    end: number;
  };
  severity: 'low' | 'medium' | 'high';
}

const PatternCard = memo(({ 
  pattern, 
  segments, 
  timeRange, 
  isExpanded, 
  onToggle, 
  onPatternClick 
}: {
  pattern: DetectedPattern;
  segments: TranscriptSegment[];
  timeRange: { start: number; end: number };
  isExpanded: boolean;
  onToggle: () => void;
  onPatternClick?: (pattern: DetectedPattern) => void;
}) => {
  const severityColors = {
    high: { bg: 'bg-red-500/10', border: 'border-red-500/30', text: 'text-red-600', badge: 'destructive' as const },
    medium: { bg: 'bg-amber-500/10', border: 'border-amber-500/30', text: 'text-amber-600', badge: 'default' as const },
    low: { bg: 'bg-blue-500/10', border: 'border-blue-500/30', text: 'text-blue-600', badge: 'secondary' as const }
  };

  const colors = severityColors[pattern.severity];
  
  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(1);
    return `${mins}:${secs.padStart(4, '0')}`;
  };

  return (
    <Card 
      className={`${colors.bg} ${colors.border} border transition-all duration-200 cursor-pointer hover:shadow-md`}
      onClick={() => onPatternClick?.(pattern)}
    >
      <div className="p-4 space-y-3">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className={`p-2 rounded-lg ${colors.bg}`}>
              <MessageSquareWarning className={`w-4 h-4 ${colors.text}`} />
            </div>
            <div>
              <h4 className="font-medium text-sm">{pattern.type}</h4>
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <Clock className="w-3 h-3" />
                <span>{formatTime(timeRange.start)} - {formatTime(timeRange.end)}</span>
                <span>•</span>
                <span>{segments.length} segment{segments.length > 1 ? 's' : ''}</span>
              </div>
            </div>
          </div>
          
          <div className="flex items-center gap-2">
            <Badge variant={colors.badge} className="text-xs">
              {pattern.severity.toUpperCase()}
            </Badge>
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => {
                e.stopPropagation();
                onToggle();
              }}
            >
              {isExpanded ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </Button>
          </div>
        </div>

        {/* Evidence Quote */}
        <blockquote className={`border-l-2 ${colors.border} pl-3 py-2 bg-white/5`}>
          <p className="text-sm italic">{pattern.evidence}</p>
        </blockquote>

        {/* Pattern Explanation */}
        <p className="text-xs text-muted-foreground leading-relaxed">
          {pattern.explanation}
        </p>

        {/* Expanded Details */}
        {isExpanded && (
          <div className="space-y-3 pt-3 border-t border-border/50">
            <h5 className="text-xs font-medium">Related Transcript Segments:</h5>
            <div className="space-y-2 max-h-40 overflow-y-auto">
              {segments.map((segment, idx) => (
                <div key={idx} className="bg-secondary/30 rounded p-2 text-xs">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-muted-foreground">
                      {formatTime(segment.start)} - {formatTime(segment.end)}
                    </span>
                    <Badge variant="outline" className="text-xs">
                      {Math.round(segment.confidence * 100)}%
                    </Badge>
                  </div>
                  <p className="leading-relaxed">{segment.text}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Card>
  );
});

PatternCard.displayName = 'PatternCard';

export const PatternTimelineView = memo(({ 
  patterns, 
  segments, 
  className = '',
  onPatternClick 
}: PatternTimelineViewProps) => {
  const [expandedPatterns, setExpandedPatterns] = useState<Set<number>>(new Set());
  const [severityFilter, setSeverityFilter] = useState<'all' | 'high' | 'medium' | 'low'>('all');
  const [activeView, setActiveView] = useState<'timeline' | 'list' | 'heatmap'>('timeline');

  // Process patterns with timeline data
  const timelineData = useMemo((): TimelinePatternData[] => {
    return patterns.map((pattern, index) => {
      // Find segments that contain this pattern's evidence
      const matchingSegments = segments.filter(segment =>
        segment.text.toLowerCase().includes(pattern.evidence.toLowerCase())
      );

      const timeRange = matchingSegments.length > 0 ? {
        start: Math.min(...matchingSegments.map(s => s.start)),
        end: Math.max(...matchingSegments.map(s => s.end))
      } : { start: 0, end: 0 };

      return {
        pattern,
        segments: matchingSegments,
        timeRange,
        severity: pattern.severity
      };
    }).sort((a, b) => a.timeRange.start - b.timeRange.start);
  }, [patterns, segments]);

  // Apply severity filter
  const filteredData = useMemo(() => {
    if (severityFilter === 'all') return timelineData;
    return timelineData.filter(item => item.pattern.severity === severityFilter);
  }, [timelineData, severityFilter]);

  // Statistics
  const statistics = useMemo(() => {
    const severityCounts = patterns.reduce((acc, pattern) => {
      acc[pattern.severity] = (acc[pattern.severity] || 0) + 1;
      return acc;
    }, {} as Record<string, number>);

    const totalDuration = segments.length > 0 ? 
      segments[segments.length - 1].end - segments[0].start : 0;

    const riskDensity = patterns.length / (totalDuration / 60); // patterns per minute

    return {
      total: patterns.length,
      severityCounts,
      riskDensity: riskDensity.toFixed(2),
      timespan: totalDuration
    };
  }, [patterns, segments]);

  const togglePattern = (index: number) => {
    const newExpanded = new Set(expandedPatterns);
    if (newExpanded.has(index)) {
      newExpanded.delete(index);
    } else {
      newExpanded.add(index);
    }
    setExpandedPatterns(newExpanded);
  };

  const TimelineView = () => (
    <div className="space-y-4">
      {/* Timeline visualization */}
      <Card className="p-4 bg-secondary/10">
        <h4 className="text-sm font-medium mb-3">Risk Pattern Timeline</h4>
        <div className="relative">
          {/* Timeline axis */}
          <div className="h-2 bg-secondary rounded-full relative overflow-hidden">
            {filteredData.map((item, index) => {
              const totalDuration = statistics.timespan;
              const startPercent = (item.timeRange.start / totalDuration) * 100;
              const widthPercent = ((item.timeRange.end - item.timeRange.start) / totalDuration) * 100;
              
              const severityColors = {
                high: 'bg-red-500',
                medium: 'bg-amber-500',
                low: 'bg-blue-500'
              };

              return (
                <div
                  key={index}
                  className={`absolute h-full ${severityColors[item.severity]} opacity-80 hover:opacity-100 transition-opacity cursor-pointer`}
                  style={{
                    left: `${startPercent}%`,
                    width: `${Math.max(2, widthPercent)}%`
                  }}
                  title={`${item.pattern.type} - ${item.pattern.severity}`}
                  onClick={() => onPatternClick?.(item.pattern)}
                />
              );
            })}
          </div>
          
          {/* Time labels */}
          <div className="flex justify-between mt-2 text-xs text-muted-foreground">
            <span>0:00</span>
            <span>{Math.floor(statistics.timespan / 60)}:{(statistics.timespan % 60).toFixed(0).padStart(2, '0')}</span>
          </div>
        </div>
      </Card>

      {/* Pattern cards */}
      <div className="space-y-3">
        {filteredData.map((item, index) => (
          <PatternCard
            key={index}
            pattern={item.pattern}
            segments={item.segments}
            timeRange={item.timeRange}
            isExpanded={expandedPatterns.has(index)}
            onToggle={() => togglePattern(index)}
            onPatternClick={onPatternClick}
          />
        ))}
      </div>
    </div>
  );

  const ListView = () => (
    <div className="space-y-3">
      {filteredData.map((item, index) => (
        <PatternCard
          key={index}
          pattern={item.pattern}
          segments={item.segments}
          timeRange={item.timeRange}
          isExpanded={expandedPatterns.has(index)}
          onToggle={() => togglePattern(index)}
          onPatternClick={onPatternClick}
        />
      ))}
    </div>
  );

  const HeatmapView = () => (
    <Card className="p-4">
      <h4 className="text-sm font-medium mb-3">Risk Intensity Heatmap</h4>
      <div className="space-y-4">
        {/* Simplified heatmap representation */}
        <div className="grid grid-cols-10 gap-1 h-20">
          {Array.from({ length: 50 }, (_, i) => {
            const timeSlice = (statistics.timespan / 50) * i;
            const patternsInSlice = filteredData.filter(item => 
              item.timeRange.start <= timeSlice && item.timeRange.end >= timeSlice
            );
            
            const intensity = patternsInSlice.length;
            const maxIntensity = Math.max(1, Math.max(...Array.from({ length: 50 }, (_, j) => {
              const slice = (statistics.timespan / 50) * j;
              return filteredData.filter(item => 
                item.timeRange.start <= slice && item.timeRange.end >= slice
              ).length;
            })));
            
            const opacity = intensity / maxIntensity;
            
            return (
              <div
                key={i}
                className={`bg-red-500 rounded-sm transition-all duration-200 cursor-pointer hover:scale-110`}
                style={{ opacity: Math.max(0.1, opacity) }}
                title={`${intensity} pattern${intensity !== 1 ? 's' : ''} at ${Math.floor(timeSlice)}s`}
              />
            );
          })}
        </div>
        
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>Low Risk</span>
          <span>Time →</span>
          <span>High Risk</span>
        </div>
      </div>
    </Card>
  );

  return (
    <div className={`space-y-4 ${className}`}>
      {/* Header with statistics */}
      <div className="flex flex-col sm:flex-row gap-4 items-start sm:items-center justify-between">
        <div className="space-y-1">
          <h3 className="text-lg font-semibold flex items-center gap-2">
            <Target className="w-5 h-5" />
            Pattern Analysis
          </h3>
          <div className="flex flex-wrap gap-3 text-sm text-muted-foreground">
            <span>{statistics.total} patterns detected</span>
            <span>{statistics.riskDensity} patterns/min</span>
            {statistics.severityCounts.high > 0 && (
              <span className="text-red-500 font-medium">
                {statistics.severityCounts.high} high risk
              </span>
            )}
          </div>
        </div>

        {/* Severity filter */}
        <div className="flex gap-2">
          <Button
            variant={severityFilter === 'all' ? 'default' : 'outline'}
            size="sm"
            onClick={() => setSeverityFilter('all')}
          >
            All ({statistics.total})
          </Button>
          {(['high', 'medium', 'low'] as const).map(severity => (
            <Button
              key={severity}
              variant={severityFilter === severity ? 'default' : 'outline'}
              size="sm"
              onClick={() => setSeverityFilter(severity)}
              disabled={!statistics.severityCounts[severity]}
            >
              {severity} ({statistics.severityCounts[severity] || 0})
            </Button>
          ))}
        </div>
      </div>

      {/* View tabs */}
      <Tabs value={activeView} onValueChange={(value) => setActiveView(value as any)}>
        <TabsList className="grid w-full grid-cols-3">
          <TabsTrigger value="timeline">Timeline</TabsTrigger>
          <TabsTrigger value="list">List View</TabsTrigger>
          <TabsTrigger value="heatmap">Heatmap</TabsTrigger>
        </TabsList>

        <TabsContent value="timeline">
          <ScrollArea className="h-[500px] w-full rounded-md">
            <div className="p-2">
              {patterns.length === 0 ? (
                <Card className="p-8 text-center bg-emerald-500/10 border-emerald-500/30">
                  <TrendingUp className="w-12 h-12 text-emerald-500 mx-auto mb-3" />
                  <p className="text-sm font-medium">No Risk Patterns Detected</p>
                  <p className="text-xs text-muted-foreground mt-1">
                    This conversation appears to be safe
                  </p>
                </Card>
              ) : (
                <TimelineView />
              )}
            </div>
          </ScrollArea>
        </TabsContent>

        <TabsContent value="list">
          <ScrollArea className="h-[500px] w-full rounded-md">
            <div className="p-2">
              {patterns.length === 0 ? (
                <Card className="p-8 text-center bg-emerald-500/10 border-emerald-500/30">
                  <TrendingUp className="w-12 h-12 text-emerald-500 mx-auto mb-3" />
                  <p className="text-sm font-medium">No Risk Patterns Detected</p>
                  <p className="text-xs text-muted-foreground mt-1">
                    This conversation appears to be safe
                  </p>
                </Card>
              ) : (
                <ListView />
              )}
            </div>
          </ScrollArea>
        </TabsContent>

        <TabsContent value="heatmap">
          <div className="space-y-4">
            {patterns.length === 0 ? (
              <Card className="p-8 text-center bg-emerald-500/10 border-emerald-500/30">
                <TrendingUp className="w-12 h-12 text-emerald-500 mx-auto mb-3" />
                <p className="text-sm font-medium">No Risk Patterns Detected</p>
                <p className="text-xs text-muted-foreground mt-1">
                  This conversation appears to be safe
                </p>
              </Card>
            ) : (
              <HeatmapView />
            )}
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
});

PatternTimelineView.displayName = 'PatternTimelineView';



