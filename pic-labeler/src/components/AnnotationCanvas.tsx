import { useRef, useEffect, useState, useCallback } from "react";
import type { BBox } from "@/lib/annotation-types";
import type { DisplayTransform } from "@/lib/annotation-helpers";
import {
  convertDisplayToOriginalCoordinates,
  convertOriginalToDisplayCoordinates,
  normalizeBBox,
  isBBoxTooSmall,
  generateId,
} from "@/lib/annotation-helpers";

// Colors for bbox cycling
const BBOX_COLORS = [
  "#22c55e", "#3b82f6", "#f59e0b", "#ef4444", "#a855f7",
  "#ec4899", "#14b8a6", "#f97316", "#06b6d4", "#84cc16",
];

function getBBoxColor(index: number): string {
  return BBOX_COLORS[index % BBOX_COLORS.length];
}

type InteractionMode = "none" | "drawing" | "moving" | "resizing" | "panning";
type ResizeHandle = "nw" | "ne" | "sw" | "se" | "n" | "s" | "e" | "w";

interface AnnotationCanvasProps {
  imageUrl: string | null;
  boxes: BBox[];
  selectedBoxId: string | null;
  naturalWidth: number;
  naturalHeight: number;
  onNaturalSize: (w: number, h: number) => void;
  onAddBox: (box: Omit<BBox, "id">) => string;
  onUpdateBox: (boxId: string, updates: Partial<BBox>) => void;
  onSelectBox: (boxId: string | null) => void;
}

export function AnnotationCanvas({
  imageUrl,
  boxes,
  selectedBoxId,
  naturalWidth,
  naturalHeight,
  onNaturalSize,
  onAddBox,
  onUpdateBox,
  onSelectBox,
}: AnnotationCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [containerSize, setContainerSize] = useState({ w: 800, h: 600 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [mode, setMode] = useState<InteractionMode>("none");
  const [drawStart, setDrawStart] = useState<{ x: number; y: number } | null>(null);
  const [drawEnd, setDrawEnd] = useState<{ x: number; y: number } | null>(null);
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 });
  const [resizeHandle, setResizeHandle] = useState<ResizeHandle | null>(null);
  const [resizeStartCoord, setResizeStartCoord] = useState<[number, number, number, number] | null>(null);
  const [resizeStartMouse, setResizeStartMouse] = useState<{ x: number; y: number } | null>(null);
  const panStart = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  // Compute transform
  const getTransform = useCallback((): DisplayTransform & { displayW: number; displayH: number } => {
    if (!naturalWidth || !naturalHeight) return { scale: 1, offsetX: 0, offsetY: 0, displayW: 0, displayH: 0 };
    const fitScale = Math.min(
      containerSize.w / naturalWidth,
      containerSize.h / naturalHeight
    );
    const scale = fitScale * zoom;
    const displayW = naturalWidth * scale;
    const displayH = naturalHeight * scale;
    const offsetX = (containerSize.w - displayW) / 2 + pan.x;
    const offsetY = (containerSize.h - displayH) / 2 + pan.y;
    return { scale, offsetX, offsetY, displayW, displayH };
  }, [naturalWidth, naturalHeight, containerSize, zoom, pan]);

  // Observe container size
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        setContainerSize({
          w: entry.contentRect.width,
          h: entry.contentRect.height,
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load image
  useEffect(() => {
    if (!imageUrl) {
      imgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      if (img.naturalWidth && img.naturalHeight) {
        onNaturalSize(img.naturalWidth, img.naturalHeight);
      }
      // Reset zoom/pan on new image
      setZoom(1);
      setPan({ x: 0, y: 0 });
      draw();
    };
    img.src = imageUrl;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl]);

  // Draw function
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    canvas.width = containerSize.w;
    canvas.height = containerSize.h;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Dark checkerboard background
    ctx.fillStyle = "#1a1a2e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const transform = getTransform();
    const img = imgRef.current;

    if (img && img.complete && naturalWidth > 0) {
      ctx.drawImage(img, transform.offsetX, transform.offsetY, transform.displayW, transform.displayH);
    }

    // Draw boxes
    boxes.forEach((box, idx) => {
      const color = getBBoxColor(idx);
      const isSelected = box.id === selectedBoxId;
      const [dx1, dy1] = convertOriginalToDisplayCoordinates(box.coordinate[0], box.coordinate[1], transform);
      const [dx2, dy2] = convertOriginalToDisplayCoordinates(box.coordinate[2], box.coordinate[3], transform);
      const w = dx2 - dx1;
      const h = dy2 - dy1;

      ctx.strokeStyle = isSelected ? "#60a5fa" : color;
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.setLineDash(isSelected ? [] : []);
      ctx.strokeRect(dx1, dy1, w, h);

      // Fill with transparency
      ctx.fillStyle = isSelected ? "rgba(96,165,250,0.1)" : `${color}15`;
      ctx.fillRect(dx1, dy1, w, h);

      // Label
      if (box.label) {
        const fontSize = Math.max(11, Math.min(14, 12 * transform.scale));
        ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
        const textW = ctx.measureText(box.label).width;
        const padding = 4;
        const labelH = fontSize + padding * 2;
        const labelY = dy1 - labelH;
        const bgY = labelY < 0 ? dy1 : labelY;

        ctx.fillStyle = isSelected ? "#60a5fa" : color;
        ctx.fillRect(dx1, bgY, textW + padding * 2, labelH);
        ctx.fillStyle = "#fff";
        ctx.fillText(box.label, dx1 + padding, bgY + fontSize + padding / 2);
      }

      // Resize handles for selected
      if (isSelected) {
        const handleSize = 7;
        const handles = [
          [dx1, dy1], [dx1 + w / 2, dy1], [dx2, dy1],
          [dx1, dy1 + h / 2], [dx2, dy1 + h / 2],
          [dx1, dy2], [dx1 + w / 2, dy2], [dx2, dy2],
        ];
        handles.forEach(([hx, hy]) => {
          ctx.fillStyle = "#fff";
          ctx.strokeStyle = "#60a5fa";
          ctx.lineWidth = 1.5;
          ctx.fillRect(hx - handleSize / 2, hy - handleSize / 2, handleSize, handleSize);
          ctx.strokeRect(hx - handleSize / 2, hy - handleSize / 2, handleSize, handleSize);
        });
      }
    });

    // Draw current drawing bbox
    if (mode === "drawing" && drawStart && drawEnd) {
      const [ox1, oy1] = convertDisplayToOriginalCoordinates(
        drawStart.x, drawStart.y, transform, naturalWidth, naturalHeight
      );
      const [ox2, oy2] = convertDisplayToOriginalCoordinates(
        drawEnd.x, drawEnd.y, transform, naturalWidth, naturalHeight
      );
      const [ddx1, ddy1] = convertOriginalToDisplayCoordinates(Math.min(ox1, ox2), Math.min(oy1, oy2), transform);
      const [ddx2, ddy2] = convertOriginalToDisplayCoordinates(Math.max(ox1, ox2), Math.max(oy1, oy2), transform);

      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 3]);
      ctx.strokeRect(ddx1, ddy1, ddx2 - ddx1, ddy2 - ddy1);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(96,165,250,0.15)";
      ctx.fillRect(ddx1, ddy1, ddx2 - ddx1, ddy2 - ddy1);
    }
  }, [containerSize, getTransform, boxes, selectedBoxId, mode, drawStart, drawEnd, naturalWidth, naturalHeight]);

  // Redraw on any dependency change
  useEffect(() => {
    draw();
  }, [draw]);

  // Hit test: find box at display coords
  const hitTestBox = useCallback(
    (mx: number, my: number): string | null => {
      const transform = getTransform();
      // Check in reverse order (top-most first)
      for (let i = boxes.length - 1; i >= 0; i--) {
        const box = boxes[i];
        const [dx1, dy1] = convertOriginalToDisplayCoordinates(box.coordinate[0], box.coordinate[1], transform);
        const [dx2, dy2] = convertOriginalToDisplayCoordinates(box.coordinate[2], box.coordinate[3], transform);
        if (mx >= dx1 && mx <= dx2 && my >= dy1 && my <= dy2) {
          return box.id;
        }
      }
      return null;
    },
    [boxes, getTransform]
  );

  // Hit test resize handle
  const hitTestHandle = useCallback(
    (mx: number, my: number): ResizeHandle | null => {
      if (!selectedBoxId) return null;
      const box = boxes.find((b) => b.id === selectedBoxId);
      if (!box) return null;
      const transform = getTransform();
      const [dx1, dy1] = convertOriginalToDisplayCoordinates(box.coordinate[0], box.coordinate[1], transform);
      const [dx2, dy2] = convertOriginalToDisplayCoordinates(box.coordinate[2], box.coordinate[3], transform);
      const threshold = 8;
      const midX = (dx1 + dx2) / 2;
      const midY = (dy1 + dy2) / 2;

      const handleMap: Array<[ResizeHandle, number, number]> = [
        ["nw", dx1, dy1], ["n", midX, dy1], ["ne", dx2, dy1],
        ["w", dx1, midY], ["e", dx2, midY],
        ["sw", dx1, dy2], ["s", midX, dy2], ["se", dx2, dy2],
      ];
      for (const [handle, hx, hy] of handleMap) {
        if (Math.abs(mx - hx) <= threshold && Math.abs(my - hy) <= threshold) {
          return handle;
        }
      }
      return null;
    },
    [selectedBoxId, boxes, getTransform]
  );

  const getCanvasPos = useCallback((e: React.MouseEvent): { x: number; y: number } => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }, []);

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button === 1 || (e.button === 0 && e.altKey)) {
        // Middle click or alt+click -> pan
        const pos = getCanvasPos(e);
        panStart.current = { x: pos.x, y: pos.y, panX: pan.x, panY: pan.y };
        setMode("panning");
        return;
      }
      if (e.button !== 0) return;

      const pos = getCanvasPos(e);

      // Check resize handle first
      const handle = hitTestHandle(pos.x, pos.y);
      if (handle && selectedBoxId) {
        const box = boxes.find((b) => b.id === selectedBoxId);
        if (box) {
          setMode("resizing");
          setResizeHandle(handle);
          setResizeStartCoord([...box.coordinate]);
          setResizeStartMouse(pos);
          return;
        }
      }

      // Check if clicking existing box
      const hitId = hitTestBox(pos.x, pos.y);
      if (hitId) {
        onSelectBox(hitId);
        const box = boxes.find((b) => b.id === hitId);
        if (box) {
          const transform = getTransform();
          const [dx1, dy1] = convertOriginalToDisplayCoordinates(box.coordinate[0], box.coordinate[1], transform);
          setDragOffset({ x: pos.x - dx1, y: pos.y - dy1 });
          setMode("moving");
        }
        return;
      }

      // Start drawing new box
      onSelectBox(null);
      setMode("drawing");
      setDrawStart(pos);
      setDrawEnd(pos);
    },
    [getCanvasPos, hitTestHandle, hitTestBox, selectedBoxId, boxes, onSelectBox, getTransform, pan]
  );

  const handleMouseMove = useCallback(
    (e: React.MouseEvent) => {
      const pos = getCanvasPos(e);

      if (mode === "panning" && panStart.current) {
        setPan({
          x: panStart.current.panX + (pos.x - panStart.current.x),
          y: panStart.current.panY + (pos.y - panStart.current.y),
        });
        return;
      }

      if (mode === "drawing") {
        setDrawEnd(pos);
        return;
      }

      if (mode === "moving" && selectedBoxId) {
        const box = boxes.find((b) => b.id === selectedBoxId);
        if (!box) return;
        const transform = getTransform();
        const [origTL] = [convertDisplayToOriginalCoordinates(
          pos.x - dragOffset.x, pos.y - dragOffset.y, transform, naturalWidth, naturalHeight
        )];
        const bw = box.coordinate[2] - box.coordinate[0];
        const bh = box.coordinate[3] - box.coordinate[1];
        let nx1 = origTL[0];
        let ny1 = origTL[1];
        // Clamp
        nx1 = Math.max(0, Math.min(nx1, naturalWidth - bw));
        ny1 = Math.max(0, Math.min(ny1, naturalHeight - bh));
        onUpdateBox(selectedBoxId, {
          coordinate: [nx1, ny1, nx1 + bw, ny1 + bh],
        });
        return;
      }

      if (mode === "resizing" && selectedBoxId && resizeHandle && resizeStartCoord && resizeStartMouse) {
        const transform = getTransform();
        const dx = (pos.x - resizeStartMouse.x) / transform.scale;
        const dy = (pos.y - resizeStartMouse.y) / transform.scale;
        const [ox1, oy1, ox2, oy2] = resizeStartCoord;
        let nx1 = ox1, ny1 = oy1, nx2 = ox2, ny2 = oy2;

        if (resizeHandle.includes("w")) nx1 = ox1 + dx;
        if (resizeHandle.includes("e")) nx2 = ox2 + dx;
        if (resizeHandle.includes("n")) ny1 = oy1 + dy;
        if (resizeHandle.includes("s")) ny2 = oy2 + dy;

        const normalized = normalizeBBox(nx1, ny1, nx2, ny2, naturalWidth, naturalHeight);
        onUpdateBox(selectedBoxId, { coordinate: normalized });
        return;
      }

      // Cursor handling
      const canvas = canvasRef.current;
      if (!canvas) return;
      const handleHit = hitTestHandle(pos.x, pos.y);
      if (handleHit) {
        const cursors: Record<ResizeHandle, string> = {
          nw: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", se: "nwse-resize",
          n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
        };
        canvas.style.cursor = cursors[handleHit];
      } else if (hitTestBox(pos.x, pos.y)) {
        canvas.style.cursor = "move";
      } else {
        canvas.style.cursor = "crosshair";
      }
    },
    [mode, getCanvasPos, selectedBoxId, boxes, getTransform, dragOffset, naturalWidth, naturalHeight, onUpdateBox, resizeHandle, resizeStartCoord, resizeStartMouse, hitTestHandle, hitTestBox]
  );

  const handleMouseUp = useCallback(
    () => {
      if (mode === "drawing" && drawStart && drawEnd) {
        const transform = getTransform();
        const [ox1, oy1] = convertDisplayToOriginalCoordinates(
          drawStart.x, drawStart.y, transform, naturalWidth, naturalHeight
        );
        const [ox2, oy2] = convertDisplayToOriginalCoordinates(
          drawEnd.x, drawEnd.y, transform, naturalWidth, naturalHeight
        );
        const normalized = normalizeBBox(ox1, oy1, ox2, oy2, naturalWidth, naturalHeight);
        if (!isBBoxTooSmall(normalized)) {
          const newId = onAddBox({ label: "", coordinate: normalized });
          onSelectBox(newId);
        }
      }
      setMode("none");
      setDrawStart(null);
      setDrawEnd(null);
      setResizeHandle(null);
      setResizeStartCoord(null);
      setResizeStartMouse(null);
      panStart.current = null;
    },
    [mode, drawStart, drawEnd, getTransform, naturalWidth, naturalHeight, onAddBox, onSelectBox]
  );

  // Zoom with scroll wheel
  const handleWheel = useCallback(
    (e: React.WheelEvent) => {
      e.preventDefault();
      const delta = e.deltaY > 0 ? 0.9 : 1.1;
      setZoom((z) => Math.max(0.1, Math.min(z * delta, 20)));
    },
    []
  );

  const fitToScreen = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  return (
    <div className="relative flex-1 flex flex-col overflow-hidden">
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-border bg-card/50 text-xs">
        <button onClick={fitToScreen} className="px-2 py-1 rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors">
          Fit
        </button>
        <button onClick={() => setZoom((z) => Math.min(z * 1.2, 20))} className="px-2 py-1 rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors">
          Zoom +
        </button>
        <button onClick={() => setZoom((z) => Math.max(z * 0.8, 0.1))} className="px-2 py-1 rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors">
          Zoom −
        </button>
        <span className="text-muted-foreground">{Math.round(zoom * 100)}%</span>
        <span className="text-muted-foreground ml-auto">
          {naturalWidth > 0 ? `${naturalWidth}×${naturalHeight}` : ""}
        </span>
      </div>
      <div ref={containerRef} className="flex-1 relative overflow-hidden">
        <canvas
          ref={canvasRef}
          className="absolute inset-0"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
          onContextMenu={(e) => e.preventDefault()}
        />
      </div>
    </div>
  );
}
