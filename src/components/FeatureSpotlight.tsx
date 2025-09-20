import { memo, useState } from "react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { X, ChevronRight, ChevronLeft, Lightbulb } from "lucide-react";

interface Feature {
  id: string;
  title: string;
  description: string;
  highlight: string;
  icon: string;
  category: "ui" | "quantum" | "performance" | "accessibility";
}

const FEATURES: Feature[] = [
  {
    id: "enhanced_upload",
    title: "Enhanced Audio Upload",
    description: "Drag & drop interface with real-time validation, file preview, and progress tracking for seamless audio analysis.",
    highlight: "Drag & drop + Real-time validation",
    icon: "🎧",
    category: "ui"
  },
  {
    id: "circular_confidence",
    title: "Circular Confidence Meters",
    description: "Beautiful circular progress indicators showing prediction confidence with detailed breakdown of Real vs Fake probabilities.",
    highlight: "Visual confidence breakdown",
    icon: "📊",
    category: "ui"
  },
  {
    id: "quantum_circuit",
    title: "Interactive Quantum Circuit",
    description: "Visualize and interact with the 8-qubit variational quantum circuit used in model training with adjustable parameters.",
    highlight: "Interactive quantum visualization",
    icon: "⚛️",
    category: "quantum"
  },
  {
    id: "comparison_dashboard",
    title: "Advanced Comparison Dashboard",
    description: "Side-by-side metrics comparison, parameter reduction visualization, and quantum advantage analysis.",
    highlight: "Comprehensive model comparison",
    icon: "🔬",
    category: "performance"
  },
  {
    id: "responsive_design",
    title: "Mobile-First Responsive Design",
    description: "Optimized for all device sizes with touch-friendly controls and adaptive layouts.",
    highlight: "Mobile-optimized interface",
    icon: "📱",
    category: "ui"
  },
  {
    id: "accessibility",
    title: "Enhanced Accessibility",
    description: "Screen reader support, keyboard navigation, high contrast mode, and reduced motion preferences.",
    highlight: "WCAG 2.1 compliance",
    icon: "♿",
    category: "accessibility"
  }
];

interface FeatureSpotlightProps {
  isVisible: boolean;
  onClose: () => void;
}

export const FeatureSpotlight = memo(({ isVisible, onClose }: FeatureSpotlightProps) => {
  const [currentFeature, setCurrentFeature] = useState(0);

  if (!isVisible) return null;

  const feature = FEATURES[currentFeature];
  
  const getCategoryColor = (category: Feature['category']) => {
    switch (category) {
      case "ui": return "bg-primary/10 text-primary border-primary/20";
      case "quantum": return "bg-secondary/10 text-secondary border-secondary/20";
      case "performance": return "bg-success/10 text-success border-success/20";
      case "accessibility": return "bg-accent/10 text-accent border-accent/20";
      default: return "bg-muted/10 text-muted-foreground border-muted/20";
    }
  };

  const nextFeature = () => {
    setCurrentFeature((prev) => (prev + 1) % FEATURES.length);
  };

  const prevFeature = () => {
    setCurrentFeature((prev) => (prev - 1 + FEATURES.length) % FEATURES.length);
  };

  return (
    <div className="fixed inset-0 bg-background/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <Card className="quantum-panel max-w-md w-full">
        <div className="space-y-6 p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <Lightbulb className="w-5 h-5 text-primary" />
              <h3 className="font-semibold">What's New</h3>
            </div>
            <Button variant="ghost" size="sm" onClick={onClose} className="h-8 w-8 p-0">
              <X className="w-4 h-4" />
            </Button>
          </div>

          <div className="text-center space-y-4">
            <div className="text-6xl">{feature.icon}</div>
            
            <div className="space-y-2">
              <Badge className={getCategoryColor(feature.category)}>
                {feature.category.toUpperCase()}
              </Badge>
              <h4 className="font-semibold text-lg">{feature.title}</h4>
              <p className="text-sm text-muted-foreground leading-relaxed">
                {feature.description}
              </p>
            </div>

            <div className="bg-primary/10 border border-primary/20 rounded-lg p-3">
              <div className="text-xs text-muted-foreground mb-1">Key Feature</div>
              <div className="font-medium text-primary text-sm">{feature.highlight}</div>
            </div>
          </div>

          <div className="flex items-center justify-between">
            <Button 
              variant="ghost" 
              size="sm" 
              onClick={prevFeature}
              disabled={currentFeature === 0}
              className="touch-target"
            >
              <ChevronLeft className="w-4 h-4" />
              Previous
            </Button>

            <div className="flex space-x-2">
              {FEATURES.map((_, index) => (
                <div
                  key={index}
                  className={`w-2 h-2 rounded-full transition-colors duration-200 ${
                    index === currentFeature ? 'bg-primary' : 'bg-muted'
                  }`}
                />
              ))}
            </div>

            <Button 
              variant="ghost" 
              size="sm" 
              onClick={nextFeature}
              disabled={currentFeature === FEATURES.length - 1}
              className="touch-target"
            >
              Next
              <ChevronRight className="w-4 h-4" />
            </Button>
          </div>

          <div className="text-center">
            <div className="text-xs text-muted-foreground">
              {currentFeature + 1} of {FEATURES.length} new features
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
});

FeatureSpotlight.displayName = 'FeatureSpotlight';
