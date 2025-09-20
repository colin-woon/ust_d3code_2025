import { Settings, FileText, Info, Github, Award, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

export const Header = () => {
  return (
    <header className="border-b border-border bg-card/80 backdrop-blur-sm sticky top-0 z-50" style={{ willChange: 'transform', transform: 'translateZ(0)' }}>
      <div className="container mx-auto px-4 sm:px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-4">
            <img
              src="/quantumbaeslogo.png"
              alt="QuantumBaes Logo"
              className="w-8 h-8 rounded-lg object-cover"
            />
            <div className="flex items-center space-x-3">
              <h1 className="text-xl sm:text-2xl font-bold quantum-text-glow">
                QuantumBaes
              </h1>
              <Badge variant="secondary" className="hidden sm:inline-flex text-xs">
                v1.0-hackathon
              </Badge>
            </div>
          </div>

          <div className="flex items-center space-x-2">
            {/* Key Features Indicators */}
            <div className="hidden md:flex items-center space-x-3 mr-4">
              <Tooltip>
                <TooltipTrigger asChild>
                  <div className="flex items-center space-x-1 text-success text-xs">
                    <Award className="w-4 h-4" />
                    <span>89% Smaller</span>
                  </div>
                </TooltipTrigger>
                <TooltipContent>
                  <p>Quantum training achieves 89% parameter reduction</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <div className="flex items-center space-x-1 text-primary text-xs">
                    <Zap className="w-4 h-4" />
                    <span>Real-time</span>
                  </div>
                </TooltipTrigger>
                <TooltipContent>
                  <p>Optimized for edge device deployment</p>
                </TooltipContent>
              </Tooltip>
            </div>

            <nav className="flex items-center space-x-2">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="ghost" size="sm" className="neural-glow focus-quantum touch-target">
                    <Info className="w-4 h-4" />
                    <span className="sr-only">About</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>About QuantumBaes</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="ghost" size="sm" className="neural-glow focus-quantum touch-target">
                    <Github className="w-4 h-4" />
                    <span className="sr-only">GitHub</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>View source code</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="ghost" size="sm" className="neural-glow focus-quantum touch-target">
                    <Settings className="w-4 h-4" />
                    <span className="sr-only">Settings</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>Application settings</p>
                </TooltipContent>
              </Tooltip>
            </nav>
          </div>
        </div>

        {/* Mobile-friendly tagline */}
        <div className="mt-2 text-center sm:text-left">
          <p className="text-xs text-muted-foreground">
            <span className="hidden sm:inline">Quantum-Enhanced AI for Real-time Deepfake Audio Detection • </span>
            <span className="font-semibold text-primary">Lighter, Smarter Models with Quantum Training</span>
          </p>
        </div>
      </div>
    </header>
  );
};
