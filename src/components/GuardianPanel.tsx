import { useState, useEffect } from 'react';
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
  Brain
} from "lucide-react";
import { apiClient } from '@/services/apiClient';
import { GuardianResult, DetectedPattern, GuardianHealthStatus } from '@/types/guardian';
import { TrustScoreDial } from './TrustScoreDial';

interface GuardianPanelProps {
  audioFile: File | null;
  onAnalysisComplete?: (result: GuardianResult) => void;
}

export const GuardianPanel = ({ audioFile, onAnalysisComplete }: GuardianPanelProps) => {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<GuardianResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [healthStatus, setHealthStatus] = useState<GuardianHealthStatus | null>(null);
  const [activeTab, setActiveTab] = useState('overview');

  // Check guardian health on mount
  useEffect(() => {
    checkGuardianHealth();
  }, []);

  const checkGuardianHealth = async () => {
    try {
      const status = await apiClient.checkGuardianHealth();
      setHealthStatus(status);
    } catch (err) {
      console.error('Failed to check guardian health:', err);
    }
  };

  const analyzeConversation = async () => {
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
      setActiveTab('transcript'); // Switch to transcript tab after analysis
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
      console.error('Guardian analysis error:', err);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const getSeverityBadge = (severity: string) => {
    const variants: Record<string, 'destructive' | 'default' | 'secondary'> = {
      high: 'destructive',
      medium: 'default',
      low: 'secondary'
    };
    return (
      <Badge variant={variants[severity] || 'secondary'}>
        {severity.toUpperCase()}
      </Badge>
    );
  };

  const highlightPatterns = (text: string, patterns: DetectedPattern[]) => {
    if (!patterns || patterns.length === 0) return text;

    let highlightedText = text;
    patterns.forEach((pattern) => {
      if (pattern.evidence) {
        const regex = new RegExp(`(${pattern.evidence})`, 'gi');
        highlightedText = highlightedText.replace(
          regex,
          `<mark class="bg-red-500/20 text-red-600 px-1 rounded">$1</mark>`
        );
      }
    });

    return <div dangerouslySetInnerHTML={{ __html: highlightedText }} />;
  };

  return (
    <div className="space-y-4">
      {/* Health Status Alert */}
      {healthStatus && !healthStatus.healthy && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" />
          <AlertDescription>
            Guardian services not fully operational:
            {!healthStatus.whisper && ' Whisper unavailable.'}
            {!healthStatus.ollama && ' Ollama not running.'}
            {healthStatus.ollama_error && ` Please ensure Ollama is running at localhost:11434.`}
          </AlertDescription>
        </Alert>
      )}

      {/* Main Guardian Card */}
      <Card className="quantum-panel border-accent/30">
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold flex items-center gap-2">
              <Shield className="w-5 h-5" />
              Conversational Guardian
            </h3>
            <div className="flex items-center gap-2">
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
          </div>

          {/* Analysis Button */}
          <div className="mb-4">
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
          </div>

          {/* Error Display */}
          {error && (
            <Alert variant="destructive" className="mb-4">
              <XCircle className="h-4 w-4" />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {/* Results Display */}
          {result && (
            <div className="space-y-4">
              {/* Trust Score Dial */}
              <TrustScoreDial
                trustScore={result.trust_score}
                voiceAuthScore={result.voice_auth_score}
                contentRiskScore={result.content_risk_score}
                riskLevel={result.risk_level}
                explanation={result.explanation}
              />

              {/* Tabs for detailed results */}
              <Tabs value={activeTab} onValueChange={setActiveTab}>
                <TabsList className="grid w-full grid-cols-3">
                  <TabsTrigger value="overview">Overview</TabsTrigger>
                  <TabsTrigger value="transcript">Transcript</TabsTrigger>
                  <TabsTrigger value="patterns">Patterns</TabsTrigger>
                </TabsList>

                {/* Overview Tab */}
                <TabsContent value="overview" className="space-y-4">
                  <Card className="p-4 bg-secondary/20">
                    <h4 className="text-sm font-medium mb-3">Analysis Summary</h4>
                    <div className="grid grid-cols-2 gap-3 text-sm">
                      <div>
                        <span className="text-muted-foreground">Processing Time:</span>
                        <span className="ml-2 font-medium">
                          {result.processing_time.total_time}ms
                        </span>
                      </div>
                      <div>
                        <span className="text-muted-foreground">STT Confidence:</span>
                        <span className="ml-2 font-medium">
                          {Math.round(result.metadata.stt_confidence * 100)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-muted-foreground">Language:</span>
                        <span className="ml-2 font-medium uppercase">
                          {result.metadata.language}
                        </span>
                      </div>
                      <div>
                        <span className="text-muted-foreground">Patterns Found:</span>
                        <span className="ml-2 font-medium">
                          {result.detected_patterns.length}
                        </span>
                      </div>
                    </div>
                  </Card>

                  {/* Processing Time Breakdown */}
                  <Card className="p-4 bg-secondary/20">
                    <h4 className="text-sm font-medium mb-3">Processing Breakdown</h4>
                    <div className="space-y-2">
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground">Speech-to-Text:</span>
                        <span>{result.processing_time.stt_time}ms</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground">Voice Auth:</span>
                        <span>{result.processing_time.voice_auth_time}ms</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground">LLM Analysis:</span>
                        <span>{result.processing_time.llm_time}ms</span>
                      </div>
                    </div>
                  </Card>
                </TabsContent>

                {/* Transcript Tab */}
                <TabsContent value="transcript">
                  <Card className="p-4 bg-secondary/20">
                    <div className="flex items-center justify-between mb-3">
                      <h4 className="text-sm font-medium flex items-center gap-2">
                        <FileText className="w-4 h-4" />
                        Conversation Transcript
                      </h4>
                      {result.detected_patterns.length > 0 && (
                        <Badge variant="destructive">
                          {result.detected_patterns.length} Risk Patterns
                        </Badge>
                      )}
                    </div>
                    <ScrollArea className="h-[300px] w-full rounded-md border p-4">
                      <div className="text-sm leading-relaxed">
                        {result.detected_patterns.length > 0 ? (
                          highlightPatterns(result.transcript, result.detected_patterns)
                        ) : (
                          result.transcript
                        )}
                      </div>
                    </ScrollArea>
                  </Card>
                </TabsContent>

                {/* Patterns Tab */}
                <TabsContent value="patterns">
                  <div className="space-y-3">
                    {result.detected_patterns.length === 0 ? (
                      <Card className="p-6 text-center bg-emerald-500/10 border-emerald-500/30">
                        <CheckCircle className="w-12 h-12 text-emerald-500 mx-auto mb-3" />
                        <p className="text-sm font-medium">No Scam Patterns Detected</p>
                        <p className="text-xs text-muted-foreground mt-1">
                          This conversation appears to be legitimate
                        </p>
                      </Card>
                    ) : (
                      result.detected_patterns.map((pattern, index) => (
                        <Card key={index} className="p-4 bg-secondary/20">
                          <div className="flex items-start justify-between mb-2">
                            <div className="flex items-center gap-2">
                              <MessageSquareWarning className="w-4 h-4 text-amber-500" />
                              <span className="font-medium text-sm">{pattern.type}</span>
                            </div>
                            {getSeverityBadge(pattern.severity)}
                          </div>
                          <blockquote className="border-l-2 border-amber-500 pl-3 my-2">
                            <p className="text-sm italic text-muted-foreground">
                              "{pattern.evidence}"
                            </p>
                          </blockquote>
                          <p className="text-xs text-muted-foreground mt-2">
                            {pattern.explanation}
                          </p>
                        </Card>
                      ))
                    )}
                  </div>
                </TabsContent>
              </Tabs>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};