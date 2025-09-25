import React, { useState, useMemo, useCallback, memo } from 'react';
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { 
  Search, 
  Clock, 
  Volume2, 
  AlertTriangle, 
  Download,
  Filter,
  ChevronDown,
  ChevronUp,
  Play,
  Pause
} from "lucide-react";
import { TranscriptSegment, DetectedPattern } from '@/types/guardian';

interface TranscriptSegmentViewerProps {
  segments: TranscriptSegment[];
  patterns: DetectedPattern[];
  className?: string;
  onSegmentClick?: (segment: TranscriptSegment) => void;
  showExport?: boolean;
}

// Individual segment component with memoization for performance
const SegmentCard = memo(({ 
  segment, 
  patterns, 
  isHighlighted, 
  onSegmentClick 
}: {
  segment: TranscriptSegment;
  patterns: DetectedPattern[];
  isHighlighted: boolean;
  onSegmentClick?: (segment: TranscriptSegment) => void;
}) => {
  const [isExpanded, setIsExpanded] = useState(false);
  
  // Find patterns that match this segment's text
  const matchingPatterns = useMemo(() => 
    patterns.filter(pattern => 
      segment.text.toLowerCase().includes(pattern.evidence.toLowerCase())
    ), [patterns, segment.text]
  );

  const hasPatterns = matchingPatterns.length > 0;
  const confidenceColor = segment.confidence >= 0.8 ? 'text-emerald-500' : 
                         segment.confidence >= 0.6 ? 'text-amber-500' : 'text-red-500';
  
  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(1);
    return `${mins}:${secs.padStart(4, '0')}`;
  };

  const highlightPatterns = (text: string) => {
    if (!hasPatterns) return text;
    
    let highlightedText = text;
    matchingPatterns.forEach((pattern) => {
      const regex = new RegExp(`(${pattern.evidence.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
      highlightedText = highlightedText.replace(
        regex,
        `<mark class="bg-red-500/20 text-red-600 px-1 rounded font-medium">$1</mark>`
      );
    });
    
    return <span dangerouslySetInnerHTML={{ __html: highlightedText }} />;
  };

  return (
    <Card 
      className={`
        p-4 transition-all duration-200 cursor-pointer hover:shadow-md
        ${isHighlighted ? 'ring-2 ring-primary/50 bg-primary/5' : ''}
        ${hasPatterns ? 'border-red-500/30 bg-red-500/5' : 'border-border/50'}
      `}
      onClick={() => onSegmentClick?.(segment)}
    >
      <div className="space-y-3">
        {/* Header with timing and confidence */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Badge variant="outline" className="text-xs">
              <Clock className="w-3 h-3 mr-1" />
              {formatTime(segment.start)} - {formatTime(segment.end)}
            </Badge>
            <Badge variant="outline" className={`text-xs ${confidenceColor}`}>
              <Volume2 className="w-3 h-3 mr-1" />
              {Math.round(segment.confidence * 100)}%
            </Badge>
          </div>
          
          <div className="flex items-center gap-2">
            {hasPatterns && (
              <Badge variant="destructive" className="text-xs">
                <AlertTriangle className="w-3 h-3 mr-1" />
                {matchingPatterns.length} Pattern{matchingPatterns.length > 1 ? 's' : ''}
              </Badge>
            )}
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => {
                e.stopPropagation();
                setIsExpanded(!isExpanded);
              }}
            >
              {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </Button>
          </div>
        </div>

        {/* Transcript text */}
        <div className={`text-sm leading-relaxed ${isExpanded ? '' : 'line-clamp-3'}`}>
          {highlightPatterns(segment.text)}
        </div>

        {/* Pattern details (expanded) */}
        {isExpanded && hasPatterns && (
          <div className="space-y-2 pt-3 border-t border-border/50">
            <h5 className="text-xs font-medium text-muted-foreground">Detected Patterns:</h5>
            {matchingPatterns.map((pattern, idx) => (
              <div key={idx} className="bg-red-500/10 border border-red-500/20 rounded p-2">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-medium">{pattern.type}</span>
                  <Badge variant="destructive" className="text-xs">
                    {pattern.severity.toUpperCase()}
                  </Badge>
                </div>
                <p className="text-xs text-muted-foreground">{pattern.explanation}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </Card>
  );
});

SegmentCard.displayName = 'SegmentCard';

export const TranscriptSegmentViewer = memo(({
  segments,
  patterns,
  className = '',
  onSegmentClick,
  showExport = true
}: TranscriptSegmentViewerProps) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [filterBy, setFilterBy] = useState<'all' | 'patterns' | 'high-confidence'>('all');
  const [highlightedSegmentId, setHighlightedSegmentId] = useState<number | null>(null);

  // Memoized filtering and searching
  const filteredSegments = useMemo(() => {
    let filtered = segments;

    // Apply filters
    if (filterBy === 'patterns') {
      filtered = segments.filter(segment => 
        patterns.some(pattern => 
          segment.text.toLowerCase().includes(pattern.evidence.toLowerCase())
        )
      );
    } else if (filterBy === 'high-confidence') {
      filtered = segments.filter(segment => segment.confidence >= 0.8);
    }

    // Apply search
    if (searchTerm.trim()) {
      filtered = filtered.filter(segment =>
        segment.text.toLowerCase().includes(searchTerm.toLowerCase())
      );
    }

    return filtered;
  }, [segments, patterns, filterBy, searchTerm]);

  const handleSearch = useCallback((value: string) => {
    setSearchTerm(value);
  }, []);

  const handleSegmentClick = useCallback((segment: TranscriptSegment) => {
    setHighlightedSegmentId(segment.id || null);
    onSegmentClick?.(segment);
  }, [onSegmentClick]);

  const exportTranscript = useCallback(() => {
    const transcriptText = segments
      .map(segment => `[${segment.start.toFixed(1)}s - ${segment.end.toFixed(1)}s] ${segment.text}`)
      .join('\n\n');
    
    const blob = new Blob([transcriptText], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `transcript-${new Date().toISOString().split('T')[0]}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [segments]);

  const statistics = useMemo(() => ({
    totalSegments: segments.length,
    avgConfidence: segments.reduce((acc, seg) => acc + seg.confidence, 0) / segments.length,
    patternsFound: patterns.length,
    duration: segments.length > 0 ? segments[segments.length - 1].end - segments[0].start : 0
  }), [segments, patterns]);

  return (
    <div className={`space-y-4 ${className}`}>
      {/* Header with statistics and controls */}
      <div className="flex flex-col sm:flex-row gap-4 items-start sm:items-center justify-between">
        <div className="space-y-1">
          <h4 className="text-lg font-semibold">Transcript Analysis</h4>
          <div className="flex flex-wrap gap-3 text-sm text-muted-foreground">
            <span>{statistics.totalSegments} segments</span>
            <span>Avg confidence: {Math.round(statistics.avgConfidence * 100)}%</span>
            <span>Duration: {Math.round(statistics.duration)}s</span>
            {statistics.patternsFound > 0 && (
              <span className="text-red-500 font-medium">
                {statistics.patternsFound} risk patterns detected
              </span>
            )}
          </div>
        </div>
        
        {showExport && (
          <Button variant="outline" size="sm" onClick={exportTranscript}>
            <Download className="w-4 h-4 mr-2" />
            Export Transcript
          </Button>
        )}
      </div>

      {/* Search and filter controls */}
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <Input
            placeholder="Search transcript..."
            value={searchTerm}
            onChange={(e) => handleSearch(e.target.value)}
            className="pl-10"
          />
        </div>
        
        <div className="flex gap-2">
          <Button
            variant={filterBy === 'all' ? 'default' : 'outline'}
            size="sm"
            onClick={() => setFilterBy('all')}
          >
            All
          </Button>
          <Button
            variant={filterBy === 'patterns' ? 'default' : 'outline'}
            size="sm"
            onClick={() => setFilterBy('patterns')}
          >
            <Filter className="w-4 h-4 mr-1" />
            With Patterns
          </Button>
          <Button
            variant={filterBy === 'high-confidence' ? 'default' : 'outline'}
            size="sm"
            onClick={() => setFilterBy('high-confidence')}
          >
            High Confidence
          </Button>
        </div>
      </div>

      {/* Results summary */}
      {filteredSegments.length !== segments.length && (
        <div className="text-sm text-muted-foreground">
          Showing {filteredSegments.length} of {segments.length} segments
        </div>
      )}

      {/* Segment list with virtual scrolling area */}
      <ScrollArea className="h-[600px] w-full rounded-md border">
        <div className="p-4 space-y-3">
          {filteredSegments.length === 0 ? (
            <div className="text-center py-12">
              <p className="text-muted-foreground">No segments match your criteria</p>
            </div>
          ) : (
            filteredSegments.map((segment) => (
              <SegmentCard
                key={segment.id || `${segment.start}-${segment.end}`}
                segment={segment}
                patterns={patterns}
                isHighlighted={highlightedSegmentId === segment.id}
                onSegmentClick={handleSegmentClick}
              />
            ))
          )}
        </div>
      </ScrollArea>
    </div>
  );
});

TranscriptSegmentViewer.displayName = 'TranscriptSegmentViewer';



