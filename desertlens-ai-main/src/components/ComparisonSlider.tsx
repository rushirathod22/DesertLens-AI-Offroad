import { useState, useRef, useCallback, useEffect } from "react";
import { GripVertical } from "lucide-react";

interface ComparisonSliderProps {
  originalSrc: string;
  segmentedSrc: string;
  errorSrc?: string;
  showErrors: boolean;
}

const ComparisonSlider = ({
  originalSrc,
  segmentedSrc,
  errorSrc,
  showErrors,
}: ComparisonSliderProps) => {
  const [sliderPos, setSliderPos] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);
  const isDragging = useRef(false);

  const updatePosition = useCallback((clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * 100;
    setSliderPos(Math.max(0, Math.min(100, x)));
  }, []);

  const handleMouseDown = () => {
    isDragging.current = true;
  };

  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (isDragging.current) updatePosition(e.clientX);
    };
    const handleMouseUp = () => {
      isDragging.current = false;
    };
    const handleTouchMove = (e: TouchEvent) => {
      if (isDragging.current) updatePosition(e.touches[0].clientX);
    };

    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseup", handleMouseUp);
    window.addEventListener("touchmove", handleTouchMove);
    window.addEventListener("touchend", handleMouseUp);
    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseup", handleMouseUp);
      window.removeEventListener("touchmove", handleTouchMove);
      window.removeEventListener("touchend", handleMouseUp);
    };
  }, [updatePosition]);

  const rightImage = showErrors && errorSrc ? errorSrc : segmentedSrc;

  return (
    <div
      ref={containerRef}
      className="relative w-full aspect-[4/3] rounded-xl overflow-hidden glass-card glow-border select-none cursor-col-resize"
      onMouseDown={handleMouseDown}
      onTouchStart={handleMouseDown}
    >
      {/* Right image (full) */}
      <img
        src={rightImage}
        alt="Segmented"
        className="absolute inset-0 w-full h-full object-cover"
        draggable={false}
      />

      {/* Left image (clipped) */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ width: `${sliderPos}%` }}
      >
        <img
          src={originalSrc}
          alt="Original"
          className="absolute inset-0 w-full h-full object-cover"
          style={{ width: `${containerRef.current?.offsetWidth || 100}px` }}
          draggable={false}
        />
      </div>

      {/* Slider line */}
      <div
        className="absolute top-0 bottom-0 w-0.5 bg-primary/80 z-10"
        style={{ left: `${sliderPos}%` }}
      >
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-10 h-10 rounded-full bg-primary flex items-center justify-center shadow-lg shadow-primary/30">
          <GripVertical className="w-4 h-4 text-primary-foreground" />
        </div>
      </div>

      {/* Labels */}
      <div className="absolute top-3 left-3 z-20 px-2.5 py-1 rounded-md text-[11px] font-semibold bg-background/80 backdrop-blur-sm text-foreground">
        Original
      </div>
      <div className="absolute top-3 right-3 z-20 px-2.5 py-1 rounded-md text-[11px] font-semibold bg-background/80 backdrop-blur-sm text-foreground">
        {showErrors ? "Error Map" : "Segmented"}
      </div>
    </div>
  );
};

export default ComparisonSlider;
