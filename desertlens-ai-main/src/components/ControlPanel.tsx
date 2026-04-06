import { Play, AlertTriangle, Download, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ControlPanelProps {
  hasImage: boolean;
  isRunning: boolean;
  hasResults: boolean;
  showErrors: boolean;
  onRunInference: () => void;
  onToggleErrors: () => void;
  onDownloadSegmented: () => void;
  onDownloadErrors: () => void;
}

const ControlPanel = ({
  hasImage,
  isRunning,
  hasResults,
  showErrors,
  onRunInference,
  onToggleErrors,
  onDownloadSegmented,
  onDownloadErrors,
}: ControlPanelProps) => {
  return (
    <div className="flex flex-col gap-2.5">
      <Button
        onClick={onRunInference}
        disabled={!hasImage || isRunning}
        className="w-full h-11 rounded-xl font-semibold text-sm transition-all relative overflow-hidden group"
        size="lg"
      >
        {isRunning ? (
          <>
            <Loader2 className="w-4 h-4 mr-2 animate-spin" />
            Model Running...
          </>
        ) : (
          <>
            <Play className="w-4 h-4 mr-2 group-hover:scale-110 transition-transform" />
            Run Inference
          </>
        )}
        {isRunning && (
          <div className="absolute inset-0 bg-gradient-to-r from-transparent via-primary-foreground/10 to-transparent animate-shimmer" />
        )}
      </Button>

      {hasResults && (
        <div className="flex flex-col gap-2 animate-fade-in">
          <Button
            variant={showErrors ? "default" : "outline"}
            onClick={onToggleErrors}
            className="w-full rounded-xl text-sm h-9"
          >
            <AlertTriangle className="w-3.5 h-3.5 mr-2" />
            {showErrors ? "Hide Errors" : "Show Errors"}
          </Button>

          <div className="flex gap-2">
            <Button
              variant="outline"
              onClick={onDownloadSegmented}
              className="flex-1 rounded-xl text-sm h-9"
            >
              <Download className="w-3.5 h-3.5 mr-2" />
              Segmented
            </Button>
            <Button
              variant="outline"
              onClick={onDownloadErrors}
              className="flex-1 rounded-xl text-sm h-9"
            >
              <Download className="w-3.5 h-3.5 mr-2" />
              Errors
            </Button>
          </div>
        </div>
      )}
    </div>
  );
};

export default ControlPanel;
