import { useState, memo, useCallback } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  Shield,
  Loader2,
  CheckCircle,
  XCircle,
  AlertTriangle
} from "lucide-react";
import { apiClient } from '@/services/apiClient';
import {
  GuardianResult,
  RiskLevel
} from '@/types/guardian';

interface GuardianPanelProps {
  audioFile: File | null;
  onAnalysisComplete?: (result: GuardianResult) => void;
}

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

export const GuardianPanel = memo(({ audioFile, onAnalysisComplete }: GuardianPanelProps) => {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<GuardianResult | null>(null);
  const [error, setError] = useState<string | null>(null);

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
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
      console.error('Guardian analysis error:', err);
    } finally {
      setIsAnalyzing(false);
    }
  }, [audioFile, onAnalysisComplete]);

  return (
    <div className="space-y-6">
      {/* Simple Guardian Header Card */}
      <Card className="quantum-panel border-accent/30">
        <CardHeader>
          <div className="flex items-center gap-3">
            <div className="p-3 rounded-lg bg-primary/10">
              <Shield className="w-6 h-6 text-primary" />
            </div>
            <div>
              <CardTitle className="text-xl">LLM Scam Analyzer</CardTitle>
              <p className="text-sm text-muted-foreground">
                AI-powered conversation analysis for scam detection
              </p>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Analysis Button */}
          <Button
            onClick={analyzeConversation}
            disabled={!audioFile || isAnalyzing}
            className="w-full"
            size="lg"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Analyzing...
              </>
            ) : (
              <>
                <Shield className="w-4 h-4 mr-2" />
                Analyze Conversation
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
        </CardContent>
      </Card>

      {/* Simple Results Display */}
      {result && (
        <div className="space-y-4">
          {/* Trust Score and Risk Level */}
          <Card>
            <CardHeader>
              <CardTitle className="text-lg flex items-center gap-2">
                {result.risk_level === 'very_low' || result.risk_level === 'low' ? (
                  <CheckCircle className="w-5 h-5 text-green-500" />
                ) : (
                  <AlertTriangle className="w-5 h-5 text-red-500" />
                )}
                Analysis Results
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div className="text-center p-4 bg-secondary/10 rounded-lg">
                  <div className="text-3xl font-bold text-primary">
                    {Math.round(result.trust_score * 100)}%
                  </div>
                  <div className="text-sm text-muted-foreground">Trust Score</div>
                </div>
                <div className="text-center p-4 bg-secondary/10 rounded-lg">
                  <Badge 
                    variant={getRiskLevelBadge(result.risk_level)}
                    className="text-lg px-3 py-1"
                  >
                    {result.risk_level.replace('_', ' ').toUpperCase()}
                  </Badge>
                  <div className="text-sm text-muted-foreground mt-2">Risk Level</div>
                </div>
              </div>
              
              {/* Simple Analysis Summary */}
              {result.analysis?.reasoning && (
                <div className="p-4 bg-secondary/10 rounded-lg">
                  <div className="text-sm font-medium mb-2">Analysis Summary:</div>
                  <div className="text-sm text-muted-foreground">
                    {result.analysis.reasoning}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Simple Patterns Display */}
          {result.patterns.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-lg flex items-center gap-2">
                  <AlertTriangle className="w-5 h-5 text-red-500" />
                  Detected Patterns ({result.patterns.length})
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-2">
                  {result.patterns.map((pattern, idx) => (
                    <div key={idx} className="flex items-center justify-between p-3 bg-red-50 dark:bg-red-950/20 rounded-lg">
                      <div>
                        <div className="font-medium text-sm">{pattern.type}</div>
                        <div className="text-xs text-muted-foreground">{pattern.description}</div>
                      </div>
                      <Badge variant={pattern.severity === 'high' ? 'destructive' : pattern.severity === 'medium' ? 'default' : 'secondary'}>
                        {pattern.severity}
                      </Badge>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}

          {/* Simple Transcript Display */}
          {result.transcript && (
            <Card>
              <CardHeader>
                <CardTitle className="text-lg">Transcript</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="p-4 bg-secondary/10 rounded-lg">
                  <div className="text-sm whitespace-pre-wrap">
                    {result.transcript}
                  </div>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}
    </div>
  );
});

GuardianPanel.displayName = 'GuardianPanel';