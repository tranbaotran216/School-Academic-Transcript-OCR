import { useEffect, useRef } from "react";
import type { BBox } from "@/lib/annotation-types";

interface BoxListSidebarProps {
  boxes: BBox[];
  selectedBoxId: string | null;
  focusBoxId: string | null;
  onSelectBox: (boxId: string | null) => void;
  onUpdateLabel: (boxId: string, label: string) => void;
  onDeleteBox: (boxId: string) => void;
  onFocusHandled: () => void;
}

export function BoxListSidebar({
  boxes,
  selectedBoxId,
  focusBoxId,
  onSelectBox,
  onUpdateLabel,
  onDeleteBox,
  onFocusHandled,
}: BoxListSidebarProps) {
  const inputRefs = useRef<Record<string, HTMLInputElement | null>>({});
  const rowRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (!focusBoxId) return;

    const input = inputRefs.current[focusBoxId];
    const row = rowRefs.current[focusBoxId];
    input?.focus();
    input?.select();
    row?.scrollIntoView({ block: "nearest" });
    onFocusHandled();
  }, [focusBoxId, onFocusHandled]);

  const focusBoxAtIndex = (index: number) => {
    const nextBox = boxes[index];
    if (!nextBox) return;

    onSelectBox(nextBox.id);
    window.requestAnimationFrame(() => {
      const input = inputRefs.current[nextBox.id];
      const row = rowRefs.current[nextBox.id];
      input?.focus();
      input?.select();
      row?.scrollIntoView({ block: "nearest" });
    });
  };

  return (
    <div className="w-64 flex flex-col border-l border-border bg-card/50 shrink-0">
      <div className="px-3 py-2 border-b border-border">
        <h3 className="text-xs font-semibold text-foreground uppercase tracking-wider">
          Bounding Boxes
        </h3>
        <span className="text-[10px] text-muted-foreground">
          {boxes.length} box{boxes.length !== 1 ? "es" : ""}
        </span>
      </div>
      <div className="flex-1 overflow-y-auto">
        {boxes.length === 0 ? (
          <div className="p-4 text-center text-muted-foreground text-xs">
            Draw boxes on the image to start labeling
          </div>
        ) : (
          boxes.map((box, idx) => {
            const isSelected = box.id === selectedBoxId;
            const hasEmptyLabel = !box.label.trim();
            return (
              <div
                key={box.id}
                ref={(el) => {
                  rowRefs.current[box.id] = el;
                }}
                onClick={() => onSelectBox(box.id)}
                className={`px-3 py-2 border-b border-border/50 cursor-pointer transition-colors ${
                  isSelected ? "bg-primary/15 border-l-2 border-l-primary" : "hover:bg-accent/50"
                }`}
              >
                <div className="flex items-center gap-2 mb-1">
                  <span className="text-[10px] font-mono text-muted-foreground w-4">
                    #{idx + 1}
                  </span>
                  <input
                    ref={(el) => {
                      inputRefs.current[box.id] = el;
                    }}
                    type="text"
                    value={box.label}
                    onChange={(e) => onUpdateLabel(box.id, e.target.value)}
                    onClick={(e) => e.stopPropagation()}
                    onFocus={() => onSelectBox(box.id)}
                    onKeyDown={(e) => {
                      e.stopPropagation();
                      if (e.key !== "Tab") return;

                      e.preventDefault();
                      const nextIndex = Math.max(
                        0,
                        Math.min(boxes.length - 1, idx + (e.shiftKey ? -1 : 1)),
                      );
                      focusBoxAtIndex(nextIndex);
                    }}
                    placeholder="Enter label..."
                    aria-label={`Box ${idx + 1} label`}
                    className={`flex-1 text-xs px-1.5 py-0.5 rounded bg-input text-foreground placeholder:text-muted-foreground border-none outline-none focus:ring-1 focus:ring-ring ${
                      hasEmptyLabel ? "ring-1 ring-warning/70 bg-warning/10" : ""
                    }`}
                  />
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteBox(box.id);
                    }}
                    className="text-destructive hover:text-destructive/80 text-xs px-1"
                    title="Delete box"
                  >
                    x
                  </button>
                </div>
                <div className="text-[10px] font-mono text-muted-foreground ml-6">
                  [{box.coordinate.map((c) => c.toFixed(1)).join(", ")}]
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
