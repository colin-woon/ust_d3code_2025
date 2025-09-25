import { useState, useEffect, memo, useCallback } from 'react';
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Progress } from "@/components/ui/progress";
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
  RefreshCw,
  Lock,
  Unlock,
  Eye,
  EyeOff,
  Clock,
  Database,
  Cloud,
  Server,
  Zap
} from "lucide-react";
import { apiClient } from '@/services/apiClient';
import {
  GuardianResult,
  ScamPattern,
  GuardianHealthStatus,
  RiskLevel,
  PipelineStatus,
  ComponentStatus
} from '@/types/guardian';
import { TrustScoreDial } from './TrustScoreDial';
import { TranscriptSegmentViewer } from './TranscriptSegmentViewer';
import { ProcessingMetricsPanel } from './ProcessingMetricsPanel';
import { PatternTimelineView } from './PatternTimelineView';

interface GuardianPanelProps {
  audioFile: File | null;
  onAnalysisComplete?: (result: GuardianResult) => void;
}

// Helper function to get risk level color
const getRiskLevelColor = (riskLevel: RiskLevel) => {
  switch (riskLevel) {
    case 'very_low': return 'text-emerald-600';
    case 'low': return 'text-green-600';
    case 'medium': return 'text-yellow-600';
    case 'high': return 'text-orange-600';
    case 'very_high': return 'text-red-600';
    default: return 'text-gray-600';
  }
};

// Helper function to get risk level badge variant
const getRiskLevelBadge = (riskLevel: RiskLevel) => {
  switch (riskLevel) {
    case 'very_low':
    case 'low':
      return 'secondary';
    case 'medium':
      return 'default';
    case 'high':
    case 'very_high':
      return 'destructive';
    default:
      return 'outline';
  }
};

// Helper function to get component status icon
const getComponentStatusIcon = (status: ComponentStatus) => {
  switch (status) {
    case 'healthy':
      return <CheckCircle className="w-4 h-4 text-emerald-500" />;
    case 'unhealthy':
      return <XCircle className="w-4 h-4 text-red-500" />;
    case 'disabled':
      return <Eye className="w-4 h-4 text-gray-400" />;
    case 'not_initialized':
      return <Clock className="w-4 h-4 text-yellow-500" />;
    default:
      return <AlertTriangle className="w-4 h-4 text-gray-400" />;
  }
};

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
      setHealthStatus({
        status: 'critical',
        system: {
          pipeline_status: 'critical',
          components: {},
          configuration: {
            status: 'unknown',
            ollama_models: [],
            gemini_models: [],
            privacy_enabled: false,
            pipeline_enabled: false,
            cloud_preferred: false,
            validation_issues: ['Health check failed']
          },
          performance: {
            pipeline: {
              total_requests: 0,
              successful_requests: 0,
              failed_requests: 0,
              privacy_protected_requests: 0,
              avg_processing_time: 0
            }
          }
        },
        configuration: {
          status: 'critical',
          validation_issues: ['Health check failed']
        },
        timestamp: Date.now() / 1000
      });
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
      session_id: result.session_id,
      status: result.status,
      trust_analysis: {
        trust_score: result.trust_score,
        voice_auth_score: result.voice_auth_score,
        content_risk_score: result.content_risk_score,
        risk_level: result.risk_level,
        confidence: result.confidence
      },
      transcript: {
        full_text: result.transcript,
        segments: result.transcript_segments
      },
      analysis: result.analysis,
      patterns: result.patterns,
      red_flags: result.red_flags,
      legitimacy_indicators: result.legitimacy_indicators,
      privacy: {
        protected: result.privacy_protected,
        pii_detected: result.pii_detected
      },
      pipeline: {
        stages_completed: result.stages_completed,
        processing_time: result.processing_time,
        warnings: result.warnings,
        errors: result.errors
      }
    };

    const blob = new Blob([JSON.stringify(fullAnalysis, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `guardian-analysis-${result.session_id}-${new Date().toISOString().split('T')[0]}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [result]);

  const handleSegmentClick = useCallback((segment: any) => {
    console.log('Segment clicked:', segment);
    // Could implement audio playback or other segment-specific actions
  }, []);

  const handlePatternClick = useCallback((pattern: ScamPattern) => {
    console.log('Pattern clicked:', pattern);
    // Could highlight pattern in transcript or show detailed analysis
    setActiveTab('transcript');
  }, []);

  const isSystemHealthy = healthStatus?.status === 'healthy';
  const hasValidationIssues = healthStatus?.configuration?.validation_issues?.length > 0;

  return (
    <div className="space-y-6">
      {/* Health Status Alert */}
      {healthStatus && !isSystemHealthy && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" />
          <AlertDescription>
            <div className="flex items-center justify-between">
              <div>
                <div className="font-medium mb-1">
                  Guardian system {healthStatus.status}: {healthStatus.system.pipeline_status}
                </div>
                <div className="text-sm">
                  {healthStatus.configuration.validation_issues.slice(0, 2).map((issue, idx) => (
                    <div key={idx}>• {issue}</div>
                  ))}
                  {hasValidationIssues && healthStatus.configuration.validation_issues.length > 2 && (
                    <div>• +{healthStatus.configuration.validation_issues.length - 2} more issues</div>
                  )}
                </div>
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
                  Privacy-preserving scam detection with multi-stage analysis
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3">
              {/* Enhanced Service Status Indicators */}
              <div className="grid grid-cols-2 gap-2">
                {healthStatus?.system?.components?.stt && (
                  <div className="flex items-center gap-1 text-xs">
                    {getComponentStatusIcon(healthStatus.system.components.stt.status)}
                    <span>STT</span>
                  </div>
                )}
                {healthStatus?.system?.components?.privacy_filter && (
                  <div className="flex items-center gap-1 text-xs">
                    {getComponentStatusIcon(healthStatus.system.components.privacy_filter.status)}
                    <span>Privacy</span>
                  </div>
                )}
                {healthStatus?.system?.components?.analyzer && (
                  <div className="flex items-center gap-1 text-xs">
                    {getComponentStatusIcon(healthStatus.system.components.analyzer.status)}
                    <span>LLM</span>
                  </div>
                )}
                {healthStatus?.system?.configuration?.privacy_enabled && (
                  <div className="flex items-center gap-1 text-xs">
                    <Lock className="w-3 h-3 text-emerald-500" />
                    <span>Privacy</span>
                  </div>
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
              disabled={!audioFile || isAnalyzing || !isSystemHealthy}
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
          {/* Pipeline Status Banner */}
          {result.status !== 'success' && (
            <Alert variant={result.status === 'failure' ? 'destructive' : 'default'}>
              <AlertTriangle className="h-4 w-4" />
              <AlertDescription>
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-medium">
                      Analysis {result.status}: {result.stages_completed.length}/{4} stages completed
                    </div>
                    {result.warnings.length > 0 && (
                      <div className="text-sm mt-1">
                        <div className="font-medium">Warnings:</div>
                        {result.warnings.slice(0, 2).map((warning, idx) => (
                          <div key={idx}>• {warning}</div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </AlertDescription>
            </Alert>
          )}

          {/* Enhanced Trust Score Dashboard */}
          <TrustScoreDial
            trustScore={result.trust_score}
            voiceAuthScore={result.voice_auth_score}
            contentRiskScore={result.content_risk_score}
            riskLevel={result.risk_level}
            explanation={result.analysis?.reasoning || 'Analysis completed'}
            sttConfidence={0.9} // Legacy field - would need to be added to new response
            showDetailedBreakdown={true}
            onExport={exportFullAnalysis}
          />

          {/* Enhanced Tabbed Interface */}
          <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
            <TabsList className="grid w-full grid-cols-5">
              <TabsTrigger value="overview" className="flex items-center gap-2">
                <Activity className="w-4 h-4" />
                Overview
              </TabsTrigger>
              <TabsTrigger value="privacy" className="flex items-center gap-2">
                <Lock className="w-4 h-4" />
                Privacy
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
                      <div className="text-muted-foreground">Session ID</div>
                      <div className="font-mono text-xs">{result.session_id.slice(0, 8)}...</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Processing Time</div>
                      <div className="font-medium">{Math.round(result.processing_time * 1000)}ms</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Pipeline Status</div>
                      <Badge variant={result.status === 'success' ? 'secondary' : 'destructive'}>
                        {result.status.toUpperCase()}
                      </Badge>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Stages</div>
                      <div className="font-medium">{result.stages_completed.length}/4</div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Patterns Found</div>
                      <div className={`font-medium ${result.patterns.length > 0 ? 'text-red-500' : 'text-emerald-500'}`}>
                        {result.patterns.length}
                      </div>
                    </div>
                    <div className="space-y-1">
                      <div className="text-muted-foreground">Risk Level</div>
                      <Badge variant={getRiskLevelBadge(result.risk_level)}>
                        {result.risk_level.replace('_', ' ').toUpperCase()}
                      </Badge>
                    </div>
                  </div>
                </Card>

                {/* Risk Assessment */}
                <Card className="p-4 bg-secondary/10">
                  <h4 className="text-sm font-medium mb-3">Risk Assessment</h4>
                  <div className="space-y-3">
                    {result.patterns.length === 0 ? (
                      <div className="flex items-center gap-2 text-emerald-600">
                        <CheckCircle className="w-4 h-4" />
                        <span className="text-sm">No risk patterns detected</span>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {result.patterns.slice(0, 3).map((pattern, idx) => (
                          <div key={idx} className="flex items-center justify-between text-sm">
                            <span className="text-muted-foreground">{pattern.type}</span>
                            <Badge variant={pattern.severity === 'high' ? 'destructive' : pattern.severity === 'medium' ? 'default' : 'secondary'}>
                              {pattern.severity}
                            </Badge>
                          </div>
                        ))}
                        {result.patterns.length > 3 && (
                          <div className="text-xs text-muted-foreground">
                            +{result.patterns.length - 3} more patterns
                          </div>
                        )}
                      </div>
                    )}

                    {/* Red flags and legitimacy indicators */}
                    {result.red_flags.length > 0 && (
                      <div className="mt-3">
                        <div className="text-xs font-medium text-red-600 mb-1">Red Flags:</div>
                        <div className="text-xs text-muted-foreground">
                          {result.red_flags.slice(0, 2).join(', ')}
                          {result.red_flags.length > 2 && ` +${result.red_flags.length - 2} more`}
                        </div>
                      </div>
                    )}

                    {result.legitimacy_indicators.length > 0 && (
                      <div className="mt-3">
                        <div className="text-xs font-medium text-emerald-600 mb-1">Legitimacy Indicators:</div>
                        <div className="text-xs text-muted-foreground">
                          {result.legitimacy_indicators.slice(0, 2).join(', ')}
                          {result.legitimacy_indicators.length > 2 && ` +${result.legitimacy_indicators.length - 2} more`}
                        </div>
                      </div>
                    )}
                  </div>
                </Card>
              </div>
            </TabsContent>

            {/* New Privacy Tab */}
            <TabsContent value="privacy" className="space-y-4">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <Card className="p-4">
                  <h4 className="text-sm font-medium mb-3 flex items-center gap-2">
                    {result.privacy_protected ? (
                      <Lock className="w-4 h-4 text-emerald-500" />
                    ) : (
                      <Unlock className="w-4 h-4 text-yellow-500" />
                    )}
                    Privacy Protection Status
                  </h4>
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-sm">Privacy Filtering</span>
                      <Badge variant={result.privacy_protected ? 'secondary' : 'outline'}>
                        {result.privacy_protected ? 'ACTIVE' : 'INACTIVE'}
                      </Badge>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-sm">PII Items Detected</span>
                      <span className="font-medium">
                        {result.pii_detected}
                      </span>
                    </div>
                    {result.privacy_protected && result.pii_detected > 0 && (
                      <Alert>
                        <Shield className="h-4 w-4" />
                        <AlertDescription>
                          {result.pii_detected} sensitive data items were identified and protected before cloud analysis.
                        </AlertDescription>
                      </Alert>
                    )}
                  </div>
                </Card>

                <Card className="p-4">
                  <h4 className="text-sm font-medium mb-3 flex items-center gap-2">
                    <Database className="w-4 h-4" />
                    Pipeline Stages
                  </h4>
                  <div className="space-y-2">
                    {['stt', 'privacy_filter', 'analysis', 'trust_calculation'].map((stage, idx) => {
                      const completed = result.stages_completed.includes(stage);
                      return (
                        <div key={stage} className="flex items-center gap-2">
                          {completed ? (
                            <CheckCircle className="w-4 h-4 text-emerald-500" />
                          ) : (
                            <XCircle className="w-4 h-4 text-gray-400" />
                          )}
                          <span className={`text-sm ${completed ? 'text-foreground' : 'text-muted-foreground'}`}>
                            {stage.replace('_', ' ').toUpperCase()}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </Card>
              </div>
            </TabsContent>

            {/* Enhanced Transcript Tab */}
            <TabsContent value="transcript">
              <TranscriptSegmentViewer
                segments={result.transcript_segments}
                patterns={result.patterns}
                onSegmentClick={handleSegmentClick}
                showExport={true}
              />
            </TabsContent>

            {/* Enhanced Patterns Tab */}
            <TabsContent value="patterns">
              <PatternTimelineView
                patterns={result.patterns}
                segments={result.transcript_segments}
                onPatternClick={handlePatternClick}
              />
            </TabsContent>

            {/* Enhanced Metrics Tab */}
            <TabsContent value="metrics">
              <ProcessingMetricsPanel
                processingTime={{
                  total_time: Math.round(result.processing_time * 1000),
                  stt_time: 0, // Would need to be added to response
                  voice_auth_time: 0,
                  llm_time: 0
                }}
                sttConfidence={0.9} // Legacy field
              />
            </TabsContent>
          </Tabs>
        </div>
      )}
    </div>
  );
});

GuardianPanel.displayName = 'GuardianPanel';