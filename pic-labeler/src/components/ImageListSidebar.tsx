import { useState, useMemo } from "react";
import type { ImageAnnotation, ImageStatus } from "@/lib/annotation-types";

interface ImageListSidebarProps {
  imageFiles: string[];
  annotations: Record<string, ImageAnnotation>;
  currentIndex: number;
  onSelectImage: (index: number) => void;
}

const STATUS_ICONS: Record<ImageStatus, string> = {
  unlabeled: "○",
  in_progress: "◐",
  completed: "●",
};

const STATUS_COLORS: Record<ImageStatus, string> = {
  unlabeled: "text-muted-foreground",
  in_progress: "text-warning",
  completed: "text-success",
};

type FilterType = "all" | ImageStatus;

export function ImageListSidebar({
  imageFiles,
  annotations,
  currentIndex,
  onSelectImage,
}: ImageListSidebarProps) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<FilterType>("all");

  const filtered = useMemo(() => {
    return imageFiles
      .map((f, i) => ({ filename: f, index: i }))
      .filter(({ filename }) => {
        if (search && !filename.toLowerCase().includes(search.toLowerCase())) return false;
        if (filter === "all") return true;
        const status = annotations[filename]?.status ?? "unlabeled";
        return status === filter;
      });
  }, [imageFiles, annotations, search, filter]);

  const filters: Array<{ label: string; value: FilterType }> = [
    { label: "All", value: "all" },
    { label: "Unlabeled", value: "unlabeled" },
    { label: "In Progress", value: "in_progress" },
    { label: "Completed", value: "completed" },
  ];

  return (
    <div className="w-56 flex flex-col border-r border-border bg-card/50 shrink-0">
      <div className="p-2 border-b border-border space-y-2">
        <input
          type="text"
          placeholder="Search..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="w-full px-2 py-1 text-xs rounded bg-input text-foreground placeholder:text-muted-foreground border-none outline-none focus:ring-1 focus:ring-ring"
        />
        <div className="flex flex-wrap gap-1">
          {filters.map((f) => (
            <button
              key={f.value}
              onClick={() => setFilter(f.value)}
              className={`px-2 py-0.5 text-[10px] rounded-full transition-colors ${
                filter === f.value
                  ? "bg-primary text-primary-foreground"
                  : "bg-secondary text-secondary-foreground hover:bg-accent"
              }`}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>
      <div className="flex-1 overflow-y-auto">
        {filtered.map(({ filename, index }) => {
          const status = annotations[filename]?.status ?? "unlabeled";
          const boxCount = annotations[filename]?.boxes.length ?? 0;
          const isCurrent = index === currentIndex;
          return (
            <button
              key={filename}
              onClick={() => onSelectImage(index)}
              className={`w-full text-left px-2 py-1.5 border-b border-border/50 transition-colors text-xs ${
                isCurrent
                  ? "bg-primary/15 border-l-2 border-l-primary"
                  : "hover:bg-accent/50"
              }`}
            >
              <div className="flex items-center gap-1.5">
                <span className={STATUS_COLORS[status]} title={status}>
                  {STATUS_ICONS[status]}
                </span>
                <span className="truncate flex-1 font-mono text-[11px]">
                  {filename}
                </span>
              </div>
              {boxCount > 0 && (
                <span className="text-muted-foreground text-[10px] ml-5">
                  {boxCount} box{boxCount > 1 ? "es" : ""}
                </span>
              )}
            </button>
          );
        })}
        {filtered.length === 0 && (
          <div className="p-4 text-center text-muted-foreground text-xs">
            No images found
          </div>
        )}
      </div>
    </div>
  );
}
