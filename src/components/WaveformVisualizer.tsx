import { useState, useEffect } from "react";

interface WaveformVisualizerProps {
  isActive: boolean;
  status: string;
}

const WaveformVisualizer = ({ isActive, status }: WaveformVisualizerProps) => {
  const [bars] = useState(Array.from({ length: 12 }, (_, i) => i));

  return (
    <div className="flex flex-col items-center justify-center space-y-6 py-12">
      {/* Animated Waveform */}
      <div className="flex items-center justify-center space-x-2 h-24">
        {bars.map((bar) => (
          <div
            key={bar}
            className={`
              w-2 bg-gradient-to-t from-quantum to-cyber rounded-full transition-all duration-300
              ${isActive
                ? 'animate-waveform h-16 shadow-cyber'
                : 'h-4 opacity-50'
              }
            `}
            style={{
              animationDelay: `${bar * 0.1}s`,
            }}
          />
        ))}
      </div>

      {/* Pulsing Center Circle */}
      <div className="relative">
        <div
          className={`
            w-32 h-32 rounded-full border-4 border-quantum/50 flex items-center justify-center transition-all duration-500
            ${isActive
              ? 'animate-neural-glow bg-gradient-quantum'
              : 'bg-card/50'
            }
          `}
        >
          <div className="w-16 h-16 rounded-full bg-quantum/30 animate-quantum-pulse" />
        </div>

        {/* Outer rings */}
        {isActive && (
          <>
            <div className="absolute inset-0 w-40 h-40 -m-4 rounded-full border border-cyber/30 animate-pulse" />
            <div className="absolute inset-0 w-48 h-48 -m-8 rounded-full border border-neural/20 animate-pulse"
                 style={{ animationDelay: '0.5s' }} />
          </>
        )}
      </div>

      {/* Status Text */}
      <div className="text-center">
        <p className="text-lg font-semibold text-foreground mb-2">
          Status: <span className={isActive ? 'text-quantum' : 'text-muted-foreground'}>{status}</span>
        </p>
        <div className="flex items-center justify-center space-x-2">
          <div className={`w-2 h-2 rounded-full ${isActive ? 'bg-auth animate-pulse' : 'bg-muted'}`} />
          <span className="text-sm text-muted-foreground">
            {isActive ? 'All systems active' : 'Awaiting input'}
          </span>
        </div>
      </div>
    </div>
  );
};

export default WaveformVisualizer;
