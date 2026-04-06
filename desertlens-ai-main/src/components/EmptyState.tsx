import { Scan } from "lucide-react";

const EmptyState = () => {
  return (
    <div className="w-full aspect-[4/3] rounded-xl glass-card border-2 border-dashed flex flex-col items-center justify-center gap-3">
      <div className="w-14 h-14 rounded-2xl bg-muted flex items-center justify-center">
        <Scan className="w-6 h-6 text-muted-foreground" />
      </div>
      <div className="text-center">
        <p className="text-sm font-medium text-muted-foreground">
          No results yet
        </p>
        <p className="text-xs text-muted-foreground/70 mt-1">
          Upload an image and run inference
        </p>
      </div>
    </div>
  );
};

export default EmptyState;
