import { Brain } from "lucide-react";

const InferenceLoader = () => {
  return (
    <div className="w-full aspect-[4/3] rounded-xl glass-card glow-border flex flex-col items-center justify-center gap-4">
      <div className="relative">
        <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center pulse-glow">
          <Brain className="w-8 h-8 text-primary animate-pulse" />
        </div>
        <div className="absolute inset-0 w-16 h-16 rounded-2xl border-2 border-primary/30 animate-spin-slow" />
      </div>
      <div className="text-center">
        <p className="text-sm font-semibold">Running Inference</p>
        <p className="text-xs text-muted-foreground mt-1">
          Analyzing terrain features...
        </p>
      </div>
      <div className="w-48 h-1.5 rounded-full bg-muted overflow-hidden">
        <div className="h-full bg-gradient-to-r from-primary to-accent rounded-full animate-shimmer w-1/2" />
      </div>
    </div>
  );
};

export default InferenceLoader;
