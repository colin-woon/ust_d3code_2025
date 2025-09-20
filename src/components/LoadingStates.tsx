import { memo } from "react";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";

interface LoadingSkeletonProps {
  type: "model-panel" | "chart" | "upload-area" | "comparison";
}

export const LoadingSkeleton = memo(({ type }: LoadingSkeletonProps) => {
  switch (type) {
    case "model-panel":
      return (
        <Card className="quantum-panel">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <Skeleton className="h-6 w-32" />
              <Skeleton className="h-3 w-3 rounded-full" />
            </div>
            <div className="space-y-2">
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-3/4" />
              <Skeleton className="h-4 w-1/2" />
            </div>
            <div className="flex justify-center">
              <Skeleton className="h-24 w-24 rounded-full" />
            </div>
          </div>
        </Card>
      );

    case "chart":
      return (
        <Card className="quantum-panel">
          <div className="space-y-4">
            <Skeleton className="h-6 w-40" />
            <Skeleton className="h-64 w-full" />
          </div>
        </Card>
      );

    case "upload-area":
      return (
        <Card className="quantum-panel border-accent/30">
          <div className="space-y-4">
            <Skeleton className="h-6 w-32" />
            <Skeleton className="h-32 w-full border-2 border-dashed border-muted" />
            <div className="flex justify-between">
              <Skeleton className="h-4 w-24" />
              <Skeleton className="h-4 w-20" />
            </div>
          </div>
        </Card>
      );

    case "comparison":
      return (
        <Card className="quantum-panel">
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <Skeleton className="h-6 w-48" />
              <div className="flex space-x-2">
                <Skeleton className="h-8 w-20" />
                <Skeleton className="h-8 w-20" />
              </div>
            </div>
            <div className="grid md:grid-cols-2 gap-4">
              <Skeleton className="h-32 w-full" />
              <Skeleton className="h-32 w-full" />
            </div>
            <Skeleton className="h-64 w-full" />
          </div>
        </Card>
      );

    default:
      return <Skeleton className="h-32 w-full" />;
  }
});

interface ProcessingIndicatorProps {
  message?: string;
  progress?: number;
  showProgress?: boolean;
}

export const ProcessingIndicator = memo(({ 
  message = "Processing with quantum-enhanced AI...", 
  progress,
  showProgress = false 
}: ProcessingIndicatorProps) => (
  <div className="flex items-center justify-center space-x-3 p-6">
    <div className="relative">
      <div className="w-8 h-8 border-4 border-primary/20 border-t-primary rounded-full animate-spin" />
      <div className="absolute inset-0 w-8 h-8 border-4 border-transparent border-r-secondary rounded-full animate-spin" style={{ animationDirection: 'reverse', animationDuration: '1.5s' }} />
    </div>
    <div className="space-y-1">
      <div className="text-sm font-medium">{message}</div>
      {showProgress && progress !== undefined && (
        <div className="w-32 h-1 bg-muted rounded-full overflow-hidden">
          <div 
            className="h-full bg-gradient-to-r from-primary to-secondary transition-all duration-300"
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
    </div>
  </div>
));

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
  showRetry?: boolean;
}

export const ErrorState = memo(({
  title = "Something went wrong",
  message,
  onRetry,
  showRetry = true
}: ErrorStateProps) => (
  <Card className="quantum-panel border-destructive/30">
    <div className="text-center space-y-4 p-6">
      <div className="w-12 h-12 mx-auto bg-destructive/10 rounded-full flex items-center justify-center">
        <svg className="w-6 h-6 text-destructive" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L3.082 16.5c-.77.833.192 2.5 1.732 2.5z" />
        </svg>
      </div>
      <div>
        <h3 className="font-semibold text-destructive">{title}</h3>
        <p className="text-sm text-muted-foreground mt-1">{message}</p>
      </div>
      {showRetry && onRetry && (
        <button
          onClick={onRetry}
          className="px-4 py-2 bg-destructive/10 hover:bg-destructive/20 text-destructive rounded-md transition-colors duration-200"
        >
          Try Again
        </button>
      )}
    </div>
  </Card>
));

interface SuccessStateProps {
  title?: string;
  message: string;
  details?: string[];
}

export const SuccessState = memo(({
  title = "Success!",
  message,
  details
}: SuccessStateProps) => (
  <Card className="quantum-panel border-success/30">
    <div className="text-center space-y-4 p-6">
      <div className="w-12 h-12 mx-auto bg-success/10 rounded-full flex items-center justify-center">
        <svg className="w-6 h-6 text-success" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
        </svg>
      </div>
      <div>
        <h3 className="font-semibold text-success">{title}</h3>
        <p className="text-sm text-muted-foreground mt-1">{message}</p>
        {details && (
          <div className="mt-3 space-y-1">
            {details.map((detail, index) => (
              <p key={index} className="text-xs text-muted-foreground">
                {detail}
              </p>
            ))}
          </div>
        )}
      </div>
    </div>
  </Card>
));

LoadingSkeleton.displayName = 'LoadingSkeleton';
ProcessingIndicator.displayName = 'ProcessingIndicator';
ErrorState.displayName = 'ErrorState';
SuccessState.displayName = 'SuccessState';
