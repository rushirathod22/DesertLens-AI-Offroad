const classes = [
  { name: "Background", color: "#000000" },
  { name: "Trees", color: "#228B22" },
  { name: "Lush Bushes", color: "#00FF7F" },
  { name: "Dry Grass", color: "#BDB76B" },
  { name: "Dry Bushes", color: "#8B772A" },
  { name: "Ground Clutter", color: "#A0522D" },
  { name: "Logs", color: "#654321" },
  { name: "Rocks", color: "#808080" },
  { name: "Landscape", color: "#D2B48C" },
  { name: "Sky", color: "#87CEEB" },
];

const ClassLegend = () => {
  return (
    <div className="glass-card p-4 glow-border animate-fade-in">
      <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider mb-3">
        Class Legend
      </p>
      <div className="grid grid-cols-3 gap-2">
        {classes.map((cls) => (
          <div key={cls.name} className="flex items-center gap-2">
            <div
              className="w-3 h-3 rounded-sm flex-shrink-0"
              style={{ backgroundColor: cls.color }}
            />
            <span className="text-xs font-medium">{cls.name}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

export default ClassLegend;
