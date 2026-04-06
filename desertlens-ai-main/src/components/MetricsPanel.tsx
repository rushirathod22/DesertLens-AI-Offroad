import { Timer, BarChart3, TrendingUp } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import {
  Tooltip as UITooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";

interface MetricsPanelProps {
  inferenceTime: number;
  meanConfidence: number;
  perClassConfidence: { name: string; confidence: number }[];
  benchmarkIoU?: number; // Latest Val IoU from Hero Run
}

const MetricsPanel = ({ inferenceTime, meanConfidence, perClassConfidence, benchmarkIoU = 0.54 }: MetricsPanelProps) => {
  const getBarColor = (score: number) => {
    if (score >= 0.8) return "hsl(142, 71%, 45%)";
    if (score >= 0.6) return "hsl(217, 91%, 60%)";
    if (score >= 0.4) return "hsl(38, 92%, 50%)";
    return "hsl(0, 84%, 60%)";
  };

  return (
    <div className="animate-slide-up" style={{ animationDelay: "0.2s" }}>
      <div className="flex items-center gap-2 mb-4">
        <BarChart3 className="w-5 h-5 text-primary" />
        <h2 className="text-lg font-bold">Model Performance</h2>
      </div>

      <div className="grid grid-cols-2 gap-3 mb-4">
        <UITooltip>
          <TooltipTrigger asChild>
            <div className="glass-card p-4 glow-border bg-primary/5">
              <div className="flex items-center gap-2 mb-1">
                <TrendingUp className="w-3.5 h-3.5 text-primary" />
                <span className="text-[11px] font-medium text-primary uppercase tracking-wider">
                  Benchmark IoU
                </span>
              </div>
              <p className="text-2xl font-bold tabular-nums text-primary">
                {(benchmarkIoU * 100).toFixed(1)}
                <span className="text-sm font-normal opacity-70 ml-1">%</span>
              </p>
            </div>
          </TooltipTrigger>
          <TooltipContent>
            Best Validation IoU achieved during the Hero training run
          </TooltipContent>
        </UITooltip>

        <UITooltip>
          <TooltipTrigger asChild>
            <div className="glass-card p-4 glow-border">
              <div className="flex items-center gap-2 mb-1">
                <BarChart3 className="w-3.5 h-3.5 text-muted-foreground" />
                <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
                  Live Confidence
                </span>
              </div>
              <p className="text-2xl font-bold tabular-nums">
                {(meanConfidence * 100).toFixed(1)}
                <span className="text-sm font-normal text-muted-foreground ml-1">%</span>
              </p>
            </div>
          </TooltipTrigger>
          <TooltipContent>
            Average model certainty for THIS specific image
          </TooltipContent>
        </UITooltip>
      </div>

      <div className="grid grid-cols-1 gap-3 mb-4">
        <div className="glass-card p-4 glow-border">
          <div className="flex items-center gap-2 mb-1">
            <Timer className="w-3.5 h-3.5 text-muted-foreground" />
            <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
              System Latency
            </span>
          </div>
          <p className="text-xl font-bold tabular-nums">
            {inferenceTime}
            <span className="text-sm font-normal text-muted-foreground ml-1">ms (GPU Accelerated)</span>
          </p>
        </div>
      </div>

      <div className="glass-card p-4 glow-border">
        <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider mb-3">
          Per-Class Confidence
        </p>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={perClassConfidence} margin={{ top: 0, right: 0, left: -20, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
            <XAxis
              dataKey="name"
              tick={{ fontSize: 11, fill: "hsl(var(--muted-foreground))" }}
              axisLine={{ stroke: "hsl(var(--border))" }}
              tickLine={false}
            />
            <YAxis
              domain={[0, 1]}
              tick={{ fontSize: 11, fill: "hsl(var(--muted-foreground))" }}
              axisLine={{ stroke: "hsl(var(--border))" }}
              tickLine={false}
              tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
            />
            <Tooltip
              contentStyle={{
                background: "hsl(var(--card))",
                border: "1px solid hsl(var(--border))",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, "Confidence"]}
            />
            <Bar dataKey="confidence" radius={[4, 4, 0, 0]}>
              {perClassConfidence.map((entry, index) => (
                <Cell key={index} fill={getBarColor(entry.confidence)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

export default MetricsPanel;
