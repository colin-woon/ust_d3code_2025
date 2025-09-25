import { useState, useEffect, memo } from 'react';
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  Activity,
  Database,
  Cloud,
  Shield,
  Clock,
  TrendingUp,
  Download,
  RefreshCw,
  AlertTriangle,
  CheckCircle
} from "lucide-react";
import { apiClient } from '@/services/apiClient';
import { SystemMetrics } from '@/types/guardian';

interface PerformanceDashboardProps {
  className?: string;
  showExport?: boolean;
}

export const PerformanceDashboard = memo(({ className = '', showExport = true }: PerformanceDashboardProps) => {
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchMetrics = async () => {
    setLoading(true);
    setError(null);

    try {
      const data = await apiClient.getGuardianMetrics();
      setMetrics(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch metrics');
    } finally {
      setLoading(false);
    }
  };

  const exportMetrics = async () => {
    try {
      const blob = await apiClient.exportGuardianMetrics();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `guardian-metrics-${new Date().toISOString().split('T')[0]}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to export metrics');
    }
  };

  const clearMetrics = async () => {
    try {
      await apiClient.clearGuardianMetrics();
      await fetchMetrics(); // Refresh after clearing
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear metrics');
    }
  };

  useEffect(() => {
    fetchMetrics();
  }, []);

  const formatDuration = (ms: number) => {
    if (ms < 1000) return `${Math.round(ms)}ms`;
    return `${(ms / 1000).toFixed(1)}s`;
  };

  const getSuccessRate = (successful: number, total: number) => {
    if (total === 0) return 0;
    return Math.round((successful / total) * 100);
  };

  return (
    <div className={`space-y-6 ${className}`}>
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold">Performance Dashboard</h3>
          <p className="text-sm text-muted-foreground">
            Real-time metrics for Guardian system components
          </p>
        </div>
        <div className="flex items-center gap-2">
          {showExport && (
            <Button variant="outline" size="sm" onClick={exportMetrics} disabled={!metrics}>
              <Download className="w-4 h-4 mr-2" />
              Export
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={fetchMetrics} disabled={loading}>
            <RefreshCw className={`w-4 h-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        </div>
      </div>

      {/* Error Display */}
      {error && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {/* Metrics Display */}
      {metrics && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {/* Pipeline Metrics */}
          <Card className="p-4">
            <div className="flex items-center gap-2 mb-3">
              <Database className="w-5 h-5 text-primary" />
              <h4 className="font-medium">Pipeline Performance</h4>
            </div>
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted-foreground">Total Requests</span>
                <span className="font-medium">{metrics.pipeline.total_requests}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted-foreground">Success Rate</span>
                <Badge variant={getSuccessRate(metrics.pipeline.successful_requests, metrics.pipeline.total_requests) >= 90 ? 'secondary' : 'destructive'}>
                  {getSuccessRate(metrics.pipeline.successful_requests, metrics.pipeline.total_requests)}%
                </Badge>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted-foreground">Avg. Processing</span>
                <span className="font-medium">{formatDuration(metrics.pipeline.avg_processing_time * 1000)}</span>
              </div>

              {metrics.pipeline.privacy_protected_requests > 0 && (
                <div className="flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Privacy Protected</span>
                  <div className="flex items-center gap-1">
                    <Shield className="w-3 h-3 text-emerald-500" />
                    <span className="font-medium">{metrics.pipeline.privacy_protected_requests}</span>
                  </div>
                </div>
              )}
            </div>
          </Card>

          {/* Analyzer Metrics */}
          {metrics.analyzer && (
            <Card className="p-4">
              <div className="flex items-center gap-2 mb-3">
                <Activity className="w-5 h-5 text-primary" />
                <h4 className="font-medium">Analyzer Performance</h4>
              </div>
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Local Analyses</span>
                  <span className="font-medium">{metrics.analyzer.ensemble.local_analyses}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Cloud Analyses</span>
                  <div className="flex items-center gap-1">
                    <Cloud className="w-3 h-3 text-blue-500" />
                    <span className="font-medium">{metrics.analyzer.ensemble.cloud_analyses}</span>
                  </div>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Fallback Uses</span>
                  <span className="font-medium">{metrics.analyzer.ensemble.fallback_uses}</span>
                </div>
                {metrics.analyzer.ensemble.early_exits > 0 && (
                  <div className="flex items-center justify-between">
                    <span className="text-sm text-muted-foreground">Early Exits</span>
                    <div className="flex items-center gap-1">
                      <TrendingUp className="w-3 h-3 text-emerald-500" />
                      <span className="font-medium">{metrics.analyzer.ensemble.early_exits}</span>
                    </div>
                  </div>
                )}
              </div>
            </Card>
          )}

          {/* Provider Status */}
          {metrics.analyzer?.providers && (
            <Card className="p-4">
              <div className="flex items-center gap-2 mb-3">
                <Cloud className="w-5 h-5 text-primary" />
                <h4 className="font-medium">Provider Status</h4>
              </div>
              <div className="space-y-2">
                {Object.entries(metrics.analyzer.providers).map(([provider, data]) => {
                  const isHealthy = data && typeof data === 'object' && 'total_requests' in data;
                  return (
                    <div key={provider} className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        {isHealthy ? (
                          <CheckCircle className="w-3 h-3 text-emerald-500" />
                        ) : (
                          <AlertTriangle className="w-3 h-3 text-yellow-500" />
                        )}
                        <span className="text-sm capitalize">{provider}</span>
                      </div>
                      <Badge variant={isHealthy ? 'secondary' : 'outline'}>
                        {isHealthy ? 'Active' : 'Inactive'}
                      </Badge>
                    </div>
                  );
                })}
              </div>
            </Card>
          )}

          {/* System Health Summary */}
          <Card className="p-4 md:col-span-2 lg:col-span-3">
            <div className="flex items-center gap-2 mb-3">
              <Activity className="w-5 h-5 text-primary" />
              <h4 className="font-medium">System Health Summary</h4>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="text-center">
                <div className="text-2xl font-bold text-emerald-600">
                  {getSuccessRate(metrics.pipeline.successful_requests, metrics.pipeline.total_requests)}%
                </div>
                <div className="text-xs text-muted-foreground">Overall Success Rate</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-blue-600">
                  {formatDuration(metrics.pipeline.avg_processing_time * 1000)}
                </div>
                <div className="text-xs text-muted-foreground">Avg Response Time</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-purple-600">
                  {metrics.pipeline.total_requests}
                </div>
                <div className="text-xs text-muted-foreground">Total Requests</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-emerald-600">
                  {metrics.pipeline.privacy_protected_requests}
                </div>
                <div className="text-xs text-muted-foreground">Privacy Protected</div>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* Loading State */}
      {loading && !metrics && (
        <div className="flex items-center justify-center py-8">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary"></div>
        </div>
      )}

      {/* Empty State */}
      {!loading && !metrics && !error && (
        <Card className="p-8 text-center">
          <Database className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
          <h4 className="text-lg font-medium mb-2">No Metrics Available</h4>
          <p className="text-sm text-muted-foreground mb-4">
            Performance data will appear here after running some analyses.
          </p>
          <Button onClick={fetchMetrics} variant="outline">
            <RefreshCw className="w-4 h-4 mr-2" />
            Check Again
          </Button>
        </Card>
      )}

      {/* Admin Actions */}
      {metrics && showExport && (
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="font-medium">Admin Actions</h4>
              <p className="text-sm text-muted-foreground">
                Manage performance metrics and system data
              </p>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={clearMetrics}
              className="text-destructive hover:text-destructive"
            >
              Clear Metrics
            </Button>
          </div>
        </Card>
      )}
    </div>
  );
});

PerformanceDashboard.displayName = 'PerformanceDashboard';