import { Button } from "@/components/ui/button";
import { Github, Users, Lock } from "lucide-react";

export const Footer = () => {
  return (
    <footer className="border-t border-border bg-card/80" style={{ willChange: 'transform', transform: 'translateZ(0)' }}>
      <div className="container mx-auto px-6 py-6">
        <div className="flex flex-col md:flex-row items-center justify-between space-y-4 md:space-y-0">
          <div className="flex items-center space-x-4 text-sm text-muted-foreground">
            <span>Built at UST D3code Hackathon 2025</span>
            <span>•</span>
            <Button variant="ghost" size="sm" className="h-auto p-0 text-muted-foreground hover:text-foreground">
              <Users className="w-4 h-4 mr-1" />
              Team Databaes
            </Button>
            <span>•</span>
            <Button variant="ghost" size="sm" className="h-auto p-0 text-muted-foreground hover:text-foreground">
              <Github className="w-4 h-4 mr-1" />
              Source
            </Button>
          </div>

          <div className="flex items-center space-x-2 text-sm">
            <Lock className="w-4 h-4 text-success" />
            <span className="text-success font-semibold">All Local Processing</span>
          </div>
        </div>

        <div className="mt-4 pt-4 border-t border-border text-center">
          <p className="text-sm text-muted-foreground">
            <span className="font-semibold text-primary">QuantumBaes:</span> Lighter, Smarter Models with Quantum Training
          </p>
          <p className="text-xs text-muted-foreground mt-1">
            Demonstrating quantum advantage in model compression for real-time deepfake detection
          </p>
        </div>
      </div>
    </footer>
  );
};
