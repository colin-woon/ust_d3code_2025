import { useState, useEffect, memo, useCallback } from 'react';
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  Shield,
  FileText,
  AlertTriangle,
  Loader2,
  MessageSquareWarning,
  CheckCircle,
  XCircle,
  Mic,
  Brain,
  Activity,
  Target,
  Download,
  RefreshCw
} from "lucide-react";
import { apiClient } from '@/services/apiClient';
import { GuardianResult, DetectedPattern, GuardianHealthStatus } from '@/types/guardian';
import { TrustScoreDial } from './TrustScoreDial';
import { TranscriptSegmentViewer } from './TranscriptSegmentViewer';
import { ProcessingMetricsPanel } from './ProcessingMetricsPanel';
import { PatternTimelineView } from './PatternTimelineView';

interface GuardianPanelProps {
  audioFile: File | null;
  onAnalysisComplete?: (result: GuardianResult) => void;
}

export const GuardianPanel = memo(({ audioFile, onAnalysisComplete }: GuardianPanelProps) => {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<GuardianResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [healthStatus, setHealthStatus] = useState<GuardianHealthStatus | null>(null);
  const [activeTab, setActiveTab] = useState('overview');

  // Check guardian health on mount
  useEffect(() => {
    checkGuardianHealth();
  }, []);

  const checkGuardianHealth = useCallback(async () => {
    try {
      const status = await apiClient.checkGuardianHealth();
      setHealthStatus(status);
    } catch (err) {
      console.error('Failed to check guardian health:', err);
    }
  }, []);

  const analyzeConversation = useCallback(async () => {
    if (!audioFile) {
      setError('Please upload an audio file first');
      return;
    }

    setIsAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      const analysisResult = await apiClient.analyzeConversation(audioFile);
      setResult(analysisResult);
      onAnalysisComplete?.(analysisResult);
      setActiveTab('overview'); // Start with overview to show trust scores
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
      console.error('Guardian analysis error:', err);
    } finally {
      setIsAnalyzing(false);
    }
  }, [audioFile, onAnalysisComplete]);

  const exportFullAnalysis = useCallback(() => {
    if (!result) return;
    
    const fullAnalysis = {
      timestamp: new Date().toISOString(),
      metadata: result.metadata,
      trust_analysis: {
        trust_score: result.trust_score,
        voice_auth_score: result.voice_auth_score,
        content_risk_score: result.content_risk_score,
        risk_level: result.risk_level,
        explanation: result.explanation
      },
      transcript: {
        full_text: result.transcript,
        segments: result.transcript_segments
      },
      patterns: result.detected_patterns,
      processing_metrics: result.processing_time
    };
    
    const blob = new Blob([JSON.stringify(fullAnalysis, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `guardian-analysis-${new Date().toISOString().split('T')[0]}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [result]);

  const handleSegmentClick = useCallback((segment: any) => {
    console.log('Segment clicked:', segment);
    // Could implement audio playback or other segment-specific actions
  }, []);

  const handlePatternClick = useCallback((pattern: DetectedPattern) => {
    console.log('Pattern clicked:', pattern);
    // Could highlight pattern in transcript or show detailed analysis
    setActiveTab('transcript');
  }, []);

  return (
    <div className="space-y-6">
      {/* Health Status Alert */}
      {healthStatus && !healthStatus.healthy && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" />
          <AlertDescription>
            <div className="flex items-center justify-between">
              <div>
                Guardian services not fully operational:
                {!healthStatus.whisper && ' Whisper unavailable.'}
                {!healthStatus.ollama && ' Ollama not running.'}
                {healthStatus.ollama_error && ` Please ensure Ollama is running at localhost:11434.`}
              </div>
              <Button variant="outline" size="sm" onClick={checkGuardianHealth}>
                <RefreshCw className="w-4 h-4 mr-1" />
                Retry
              </Button>
            </div>
          </AlertDescription>
        </Alert>
      )}

      {/* Main Guardian Header Card */}
      <Card className="quantum-panel border-accent/30">
        <div className="p-6">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-3">
              <div className="p-3 rounded-lg bg-primary/10">
                <Shield className="w-6 h-6 text-primary" />
              </div>
              <div>
                <h2 className="text-xl font-bold">Conversational Guardian</h2>
                <p className="text-sm text-muted-foreground">
                  Advanced scam pattern detection and voice authentication
                </p>
              </div>
            </div>
            
            <div className="flex items-center gap-3">
              {/* Service Status Indicators */}
              <div className="flex flex-col gap-1">
                {healthStatus?.whisper && (
                  <Badge variant="outline" className="text-xs">
                    <Mic className="w-3 h-3 mr-1" />
                    STT Ready
                  </Badge>
                )}
                {healthStatus?.ollama && (
                  <Badge variant="outline" className="text-xs">
                    <Brain className="w-3 h-3 mr-1" />
                    LLM Ready
                  </Badge>
                )}
              </div>
              
              {/* Export button (only show if there are results) */}
              {result && (
                <Button variant="outline" onClick={exportFullAnalysis}>
                  <Download className="w-4 h-4 mr-2" />
                  Export Analysis
                </Button>
              )}
            </div>
          </div>

          {/* Analysis Action */}
          <div className="space-y-4">
            <Button
              onClick={analyzeConversation}
              disabled={!audioFile || isAnalyzing || !healthStatus?.healthy}
              className="w-full"
              size="lg"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Analyzing Conversation...
                </>
              ) : (
                <>
                  <Shield className="w-4 h-4 mr-2" />
                  Analyze for Scam Patterns
                </>
              )}
            </Button>

            {/* Error Display */}
            {error && (
              <Alert variant="destructive">
                <XCircle className="h-4 w-4" />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}
          </div>
        </div>
      </Card>

      {/* Results Display */}
      {result && (
        <div className="space-y-6">
          {/* Enhanced Trust Score Dashboard */}
          <TrustScoreDial
            trustScore={result.trust_score}
            voiceAuthScore={result.voice_auth_score}
            contentRiskScore={result.content_risk_score}
            riskLevel={result.risk_level}
            explanation={result.explanation}
            sttConfidence={result.metadata.stt_confidence}
            showDetailedBreakdown={true}
            onExport={exportFullAnalysis}
          />

          {/* Enhanced Tabbed Interface */}
          <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
            <TabsList className="grid w-full grid-cols-4">
              <TabsTrigger value="overview" className="flex items-center gap-2">
                <Activity className="w-4 h-4" />
                Overview
              </TabsTrigger>
              <TabsTrigger value="transcript" className="flex items-center gap-2">
                <FileText className="w-4 h-4" />
                Transcript
              </TabsTrigger>
              <TabsTrigger value="patterns" className="flex items-center gap-2">
                <Target className="w-4 h-4" />
                Patterns
              </TabsTrigger>
              <TabsTrigger value="metrics" className="flex items-center gap-2">
                <Activity className="w-4 h-4" />
                Metrics
              </TabsTrigger>
            </TabsList>

            {/* Overview Tab - Enhanced */}
            <TabsContent value="overview" className="space-y-4">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {/* Quick Stats */}
                <Card className="p-4 bg-secondary/10">
                  <h4 className="text-sm font-medium mb-3 flex items-center gap-2">
                    <Activity className="w-4 h-4" />
                    Analysis Summary
                  </h4>
                  <div className="grid grid-cols-2 gap-3 text-sm">
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Processing Time</div>
                      <div className="font-medium">{result.processing_time.total_time}ms</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">STT Confidence</div>
                      <div className="font-medium">{Math.round(result.metadata.stt_confidence * 100)}%</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Language</div>
                      <div className="font-medium uppercase">{result.metadata.language}</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Segments</div>
                      <div className="font-medium">{result.transcript_segments.length}</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Patterns Found</div>
                      <div className={`font-medium ${result.detected_patterns.length > 0 ? 'text-red-500' : 'text-emerald-500'}`}>
                        {result.detected_patterns.length}
                      </div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Risk Level</div>
                      <Badge variant={result.risk_level === 'high' ? 'destructive' : result.risk_level === 'medium' ? 'default' : 'secondary'}>
                        {result.risk_level.toUpperCase()}
                      </Badge>
                    </div>
                  </div>
                </Card>

                {/* Risk Assessment */}
                <Card className="p-4 bg-secondary/10">
                  <h4 className="text-sm font-medium mb-3">Risk Assessment</h4>
                  <div className="space-y-3">
                    {result.detected_patterns.length === 0 ? (
                      <div className="flex items-center gap-2 text-emerald-600">
                        <CheckCircle className="w-4 h-4" />
                        <span className="text-sm">No risk patterns detected</span>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {result.detected_patterns.slice(0, 3).map((pattern, idx) => (
                          <div key={idx} className="flex items-center justify-between text-sm">
                            <span className="text-muted-foreground">{pattern.type}</span>
                            <Badge variant={pattern.severity === 'high' ? 'destructive' : pattern.severity === 'medium' ? 'default' : 'secondary'}>
                              {pattern.severity}
                            </Badge>
                          </div>
                        ))}
                        {result.detected_patterns.length > 3 && (
                          <div className="text-xs text-muted-foreground">
                            +{result.detected_patterns.length - 3} more patterns
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </Card>
              </div>
            </TabsContent>

            {/* Enhanced Transcript Tab */}
            <TabsContent value="transcript">
              <TranscriptSegmentViewer
                segments={result.transcript_segments}
                patterns={result.detected_patterns}
                onSegmentClick={handleSegmentClick}
                showExport={true}
              />
            </TabsContent>

            {/* Enhanced Patterns Tab */}
            <TabsContent value="patterns">
              <PatternTimelineView
                patterns={result.detected_patterns}
                segments={result.transcript_segments}
                onPatternClick={handlePatternClick}
              />
            </TabsContent>

            {/* New Metrics Tab */}
            <TabsContent value="metrics">
              <ProcessingMetricsPanel
                processingTime={result.processing_time}
                sttConfidence={result.metadata.stt_confidence}
              />
            </TabsContent>
          </Tabs>
        </div>
      )}
    </div>
  );
});

GuardianPanel.displayName = 'GuardianPanel';