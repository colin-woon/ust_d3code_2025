import { useState, useCallback, useRef, memo } from "react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Upload, File, X, Play, Pause, AlertCircle, CheckCircle } from "lucide-react";

interface EnhancedUploadAreaProps {
  onFileUpload: (file: File) => Promise<void>;
  isProcessing: boolean;
  isBackendHealthy: boolean;
  acceptedFormats?: string[];
  maxFileSize?: number; // in MB
}

export const EnhancedUploadArea = memo(({
  onFileUpload,
  isProcessing,
  isBackendHealthy,
  acceptedFormats = ['wav', 'mp3', 'mpeg', 'm4a', 'flac'],
  maxFileSize = 10
}: EnhancedUploadAreaProps) => {
  const [isDragOver, setIsDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const validateFile = (file: File): string | null => {
    // Check file type
    const fileExtension = file.name.split('.').pop()?.toLowerCase();
    if (!fileExtension || !acceptedFormats.some(format => 
      format.toLowerCase() === fileExtension || file.type.includes(format)
    )) {
      return `Please upload a valid audio file (${acceptedFormats.join(', ')})`;
    }

    // Check file size
    if (file.size > maxFileSize * 1024 * 1024) {
      return `File too large. Please upload a file smaller than ${maxFileSize}MB`;
    }

    return null;
  };

  const handleFile = useCallback(async (file: File) => {
    setError(null);
    setSuccess(false);
    
    const validationError = validateFile(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    setSelectedFile(file);
    
    try {
      // Simulate upload progress
      setUploadProgress(0);
      const progressInterval = setInterval(() => {
        setUploadProgress(prev => {
          if (prev >= 90) {
            clearInterval(progressInterval);
            return 90;
          }
          return prev + 10;
        });
      }, 100);

      await onFileUpload(file);
      
      clearInterval(progressInterval);
      setUploadProgress(100);
      setSuccess(true);
      
      // Clear after success
      setTimeout(() => {
        setSelectedFile(null);
        setUploadProgress(0);
        setSuccess(false);
      }, 2000);
      
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
      setUploadProgress(0);
    }
  }, [onFileUpload, maxFileSize, acceptedFormats]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    
    const file = e.dataTransfer.files[0];
    if (file) {
      handleFile(file);
    }
  }, [handleFile]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback(() => {
    setIsDragOver(false);
  }, []);

  const handleFileInput = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleFile(file);
    }
  }, [handleFile]);

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const clearFile = () => {
    setSelectedFile(null);
    setError(null);
    setSuccess(false);
    setUploadProgress(0);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const formatFileSize = (bytes: number) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  return (
    <Card className="quantum-panel border-accent/30">
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-lg font-semibold flex items-center">
            🎛️ Audio Upload
            {isBackendHealthy && (
              <span className="ml-2 w-2 h-2 bg-success rounded-full animate-quantum-pulse"></span>
            )}
          </h3>
          
          {!isBackendHealthy && (
            <div className="flex items-center space-x-1 text-xs text-destructive">
              <AlertCircle className="w-3 h-3" />
              <span>Demo Mode</span>
            </div>
          )}
        </div>

        {/* Drag & Drop Area */}
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={handleUploadClick}
          className={`
            relative border-2 border-dashed rounded-lg p-8 text-center cursor-pointer
            transition-all duration-300 min-h-[120px] flex flex-col items-center justify-center
            ${isDragOver 
              ? 'border-primary bg-primary/5 scale-105' 
              : 'border-border hover:border-primary/50 hover:bg-primary/2'
            }
            ${isProcessing ? 'pointer-events-none opacity-50' : ''}
          `}
        >
          <div className="space-y-3">
            {selectedFile ? (
              <div className="space-y-2">
                <File className="w-8 h-8 mx-auto text-primary" />
                <div className="text-sm font-medium truncate max-w-48">
                  {selectedFile.name}
                </div>
                <div className="text-xs text-muted-foreground">
                  {formatFileSize(selectedFile.size)}
                </div>
                
                {uploadProgress > 0 && uploadProgress < 100 && (
                  <div className="w-full">
                    <Progress value={uploadProgress} className="h-2" />
                    <div className="text-xs text-muted-foreground mt-1">
                      {uploadProgress}% uploaded
                    </div>
                  </div>
                )}
                
                {success && (
                  <div className="flex items-center justify-center space-x-2 text-success">
                    <CheckCircle className="w-4 h-4" />
                    <span className="text-sm">Upload successful!</span>
                  </div>
                )}
                
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={(e) => {
                    e.stopPropagation();
                    clearFile();
                  }}
                  className="mt-2"
                >
                  <X className="w-4 h-4 mr-1" />
                  Clear
                </Button>
              </div>
            ) : (
              <div className="space-y-2">
                <Upload className="w-8 h-8 mx-auto text-muted-foreground" />
                <div className="text-sm font-medium">
                  {isDragOver ? "Drop your audio file here" : "Upload Audio File"}
                </div>
                <div className="text-xs text-muted-foreground">
                  Drag & drop or click to browse
                </div>
              </div>
            )}
          </div>
        </div>

        {/* File Requirements */}
        <div className="text-xs text-muted-foreground space-y-1">
          <div>
            <strong>Supported formats:</strong> {acceptedFormats.join(', ').toUpperCase()}
          </div>
          <div>
            <strong>Max file size:</strong> {maxFileSize}MB
          </div>
        </div>

        {/* Error Display */}
        {error && (
          <div className="flex items-center space-x-2 text-destructive text-sm bg-destructive/10 border border-destructive/20 rounded p-3">
            <AlertCircle className="w-4 h-4" />
            <span>{error}</span>
          </div>
        )}

        {/* Processing State */}
        {isProcessing && (
          <div className="flex items-center space-x-2 text-primary text-sm bg-primary/10 border border-primary/20 rounded p-3">
            <div className="w-4 h-4 border-2 border-primary border-t-transparent rounded-full animate-spin" />
            <span>Analyzing audio with quantum-enhanced AI...</span>
          </div>
        )}

        {/* Hidden file input */}
        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*"
          onChange={handleFileInput}
          style={{ display: 'none' }}
        />
      </div>
    </Card>
  );
});

EnhancedUploadArea.displayName = 'EnhancedUploadArea';
