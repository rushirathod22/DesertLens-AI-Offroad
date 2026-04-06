import { Moon, Sun, Brain } from "lucide-react";
import { Button } from "@/components/ui/button";

interface NavbarProps {
  isDark: boolean;
  onToggleTheme: () => void;
}

const Navbar = ({ isDark, onToggleTheme }: NavbarProps) => {
  return (
    <nav className="sticky top-0 z-50 glass-card border-b px-6 py-3">
      <div className="max-w-7xl mx-auto flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-primary/10 flex items-center justify-center">
            <Brain className="w-5 h-5 text-primary" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">
              <span className="gradient-text">Offroad AI</span>{" "}
              <span className="text-foreground">Segmentation</span>
            </h1>
            <p className="text-[10px] text-muted-foreground font-medium uppercase tracking-widest">
              Semantic Segmentation Engine
            </p>
          </div>
        </div>

        <Button
          variant="outline"
          size="icon"
          onClick={onToggleTheme}
          className="rounded-full w-9 h-9 transition-all hover:scale-110"
        >
          {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </Button>
      </div>
    </nav>
  );
};

export default Navbar;
