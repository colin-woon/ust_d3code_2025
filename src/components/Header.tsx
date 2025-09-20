import { Settings, FileText, Info } from "lucide-react";
import { Button } from "@/components/ui/button";

export const Header = () => {
  return (
    <header className="border-b border-border bg-card/50 backdrop-blur-sm">
      <div className="container mx-auto px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <img
              src="/QuantumBaesslogo.png"
              alt="QuantumBaess Logo"
              className="w-8 h-8 rounded-lg object-cover"
            />
            <h1 className="text-2xl font-bold quantum-text-glow">
              QuantumBaes
            </h1>
            {/* <span className="text-xs text-muted-foreground bg-muted px-2 py-1 rounded-full">
              v0.1-hackathon
            </span> */}
          </div>

          {/* <nav className="hidden md:flex items-center space-x-6">
            <Button variant="ghost" size="sm" className="neural-glow">
              <Info className="w-4 h-4 mr-2" />
              About
            </Button>
            <Button variant="ghost" size="sm" className="neural-glow">
              <FileText className="w-4 h-4 mr-2" />
              Docs
            </Button>
            <Button variant="ghost" size="sm" className="neural-glow">
              <Settings className="w-4 h-4 mr-2" />
              Settings
            </Button>
          </nav> */}
        </div>
      </div>
    </header>
  );
};
