import { createFileRoute } from "@tanstack/react-router";
import { useState, useCallback, useEffect, useMemo } from "react";
import { useAnnotationProject } from "@/hooks/use-annotation-project";
import { AnnotationCanvas } from "@/components/AnnotationCanvas";
import { ImageListSidebar } from "@/components/ImageListSidebar";
import { BoxListSidebar } from "@/components/BoxListSidebar";
import { exportCompletedLabelsAsZip, downloadBlob } from "@/lib/export-utils";
import { generateId, isImageFile, parseImportedJson } from "@/lib/annotation-helpers";
import { shouldSkipDetectedBox, type CellCoordinate } from "@/lib/box-utils";
import type { BBox } from "@/lib/annotation-types";

export const Route = createFileRoute("/")({
  component: AnnotationApp,
  head: () => ({
    meta: [
      { title: "Image Annotation Tool" },
      { name: "description", content: "Local-first image annotation tool with bounding boxes" },
    ],
  }),
});

type AutoDetectMode = "replace" | "append";

type BackendDetectedBox = {
  label: string;
  coordinate: CellCoordinate;
};

type BackendDetectResponse = {
  boxes?: Array<{
    label?: unknown;
    coordinate?: unknown;
  }>;
  count?: number;
};

async function detectCellsWithPaddleBackend(
  imageUrl: string,
  filename: string,
): Promise<BackendDetectedBox[]> {
  const imageResponse = await fetch(imageUrl);
  if (!imageResponse.ok) {
    throw new Error("Could not read current image.");
  }

  const imageBlob = await imageResponse.blob();
  const formData = new FormData();
  formData.append("file", imageBlob, filename);

  let response: Response;
  try {
    response = await fetch("http://localhost:8000/detect-cells", {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Cannot connect to PaddleOCR backend at http://localhost:8000. Start it with: cd backend; uvicorn app:app --reload --host 0.0.0.0 --port 8000",
    );
  }

  if (!response.ok) {
    let message = "Auto detection failed. Please check the PaddleOCR backend.";
    try {
      const errorBody = (await response.json()) as { detail?: string };
      if (errorBody.detail) message = errorBody.detail;
    } catch {
      // Keep the default message when the backend did not return JSON.
    }
    throw new Error(message);
  }

  const data = (await response.json()) as BackendDetectResponse;
  if (!Array.isArray(data.boxes)) return [];

  return data.boxes.flatMap((box) => {
    if (!isCellCoordinate(box.coordinate)) return [];
    return [
      {
        label: typeof box.label === "string" ? box.label : "",
        coordinate: box.coordinate,
      },
    ];
  });
}

function isCellCoordinate(value: unknown): value is CellCoordinate {
  return (
    Array.isArray(value) &&
    value.length === 4 &&
    value.every((item) => typeof item === "number" && Number.isFinite(item))
  );
}

function AnnotationApp() {
  const {
    state,
    loaded,
    currentImageUrl,
    currentFilename,
    currentAnnotation,
    completedCount,
    loadImages,
    setCurrentIndex,
    updateAnnotation,
    setNaturalSize,
    addBox,
    updateBox,
    deleteBox,
    completeImage,
    goToNextUncompleted,
    importLabels,
    clearAll,
    forceSave,
  } = useAnnotationProject();

  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);
  const [focusBoxId, setFocusBoxId] = useState<string | null>(null);
  const [showConfirmClear, setShowConfirmClear] = useState(false);
  const [showEmptyWarning, setShowEmptyWarning] = useState(false);
  const [showDetectChoice, setShowDetectChoice] = useState(false);
  const [isDetectingCells, setIsDetectingCells] = useState(false);
  const [detectStatus, setDetectStatus] = useState<string | null>(null);

  const boxes = useMemo(() => currentAnnotation?.boxes ?? [], [currentAnnotation?.boxes]);
  const naturalWidth = currentAnnotation?.naturalWidth ?? 0;
  const naturalHeight = currentAnnotation?.naturalHeight ?? 0;

  // Reset selection when changing image
  useEffect(() => {
    setSelectedBoxId(null);
  }, [state.currentIndex]);

  const handleUploadImages = useCallback(() => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.accept = ".jpg,.jpeg,.png,.webp";
    input.setAttribute("webkitdirectory", "");
    input.onchange = async () => {
      const files = Array.from(input.files ?? []).filter((f) => isImageFile(f.name));
      if (files.length > 0) await loadImages(files);
    };
    input.click();
  }, [loadImages]);

  const handleUploadLabels = useCallback(() => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.accept = ".json,.zip";
    input.setAttribute("webkitdirectory", "");
    input.onchange = async () => {
      const files = Array.from(input.files ?? []);
      const labels: Record<string, { boxes: BBox[] }> = {};

      for (const file of files) {
        if (file.name.endsWith(".json")) {
          try {
            const text = await file.text();
            const parsed = parseImportedJson(text);
            if (parsed) {
              labels[file.name] = parsed;
            }
          } catch {
            console.warn(`Failed to parse ${file.name}`);
          }
        } else if (file.name.endsWith(".zip")) {
          try {
            const JSZip = (await import("jszip")).default;
            const zip = await JSZip.loadAsync(file);
            for (const [path, zipEntry] of Object.entries(zip.files)) {
              if (zipEntry.dir || !path.endsWith(".json")) continue;
              const text = await zipEntry.async("string");
              const parsed = parseImportedJson(text);
              const jsonName = path.split("/").pop()!;
              if (parsed) labels[jsonName] = parsed;
            }
          } catch {
            console.warn(`Failed to parse zip ${file.name}`);
          }
        }
      }

      if (Object.keys(labels).length > 0) {
        importLabels(labels);
      }
    };
    input.click();
  }, [importLabels]);

  const handleDownload = useCallback(async () => {
    if (completedCount === 0) {
      alert("Chưa có ảnh nào hoàn thành để download.");
      return;
    }
    const blob = await exportCompletedLabelsAsZip(state.annotations);
    if (blob) downloadBlob(blob, "labels_export.zip");
  }, [state.annotations, completedCount]);

  const handleComplete = useCallback(() => {
    if (!currentFilename) return;
    if (boxes.length === 0) {
      setShowEmptyWarning(true);
      return;
    }
    completeImage(currentFilename);
    goToNextUncompleted();
  }, [currentFilename, boxes, completeImage, goToNextUncompleted]);

  const confirmCompleteEmpty = useCallback(() => {
    if (!currentFilename) return;
    completeImage(currentFilename);
    goToNextUncompleted();
    setShowEmptyWarning(false);
  }, [currentFilename, completeImage, goToNextUncompleted]);

  const handleClear = useCallback(async () => {
    await clearAll();
    setShowConfirmClear(false);
  }, [clearAll]);

  const handleDeleteSelected = useCallback(() => {
    if (selectedBoxId && currentFilename) {
      deleteBox(currentFilename, selectedBoxId);
      setSelectedBoxId(null);
    }
  }, [selectedBoxId, currentFilename, deleteBox]);

  const runAutoDetectCells = useCallback(
    async (mode: AutoDetectMode) => {
      setShowDetectChoice(false);

      if (!currentFilename || !currentImageUrl) {
        setDetectStatus("No image loaded.");
        return;
      }

      setIsDetectingCells(true);
      setDetectStatus("Detecting cells with PaddleOCR...");

      try {
        const detected = await detectCellsWithPaddleBackend(currentImageUrl, currentFilename);
        if (detected.length === 0) {
          setDetectStatus("No cells detected.");
          return;
        }

        const detectedBoxes: BBox[] = detected.map((box) => ({
          id: generateId(),
          label: box.label,
          coordinate: box.coordinate,
        }));

        let focusId = detectedBoxes[0]?.id ?? null;

        if (mode === "replace") {
          updateAnnotation(currentFilename, (annotation) => ({
            ...annotation,
            boxes: detectedBoxes,
          }));
        } else {
          const appended: BBox[] = [];
          const merged = [...boxes];

          for (const detectedBox of detectedBoxes) {
            if (shouldSkipDetectedBox([...merged, ...appended], detectedBox, 0.8)) continue;
            appended.push(detectedBox);
          }

          if (appended.length === 0) {
            focusId = boxes[0]?.id ?? null;
          } else {
            focusId = appended[0].id;
          }

          updateAnnotation(currentFilename, (annotation) => ({
            ...annotation,
            boxes: [...annotation.boxes, ...appended],
          }));
        }

        if (focusId) {
          setSelectedBoxId(focusId);
          setFocusBoxId(focusId);
        }
        setDetectStatus(`Detected ${detected.length} boxes.`);
      } catch (error) {
        setDetectStatus(
          error instanceof Error
            ? error.message
            : "Auto detection failed. Please check the PaddleOCR backend.",
        );
      } finally {
        setIsDetectingCells(false);
      }
    },
    [boxes, currentFilename, currentImageUrl, updateAnnotation],
  );

  const handleAutoDetectCells = useCallback(() => {
    if (!currentFilename || !currentImageUrl) {
      setDetectStatus("No image loaded.");
      return;
    }

    if (boxes.length > 0) {
      setShowDetectChoice(true);
      return;
    }

    void runAutoDetectCells("replace");
  }, [boxes.length, currentFilename, currentImageUrl, runAutoDetectCells]);

  // Keyboard shortcuts
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      const isTyping =
        target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable;

      if (isTyping) {
        if (e.key === "Escape") {
          (target as HTMLInputElement).blur();
          setSelectedBoxId(null);
        }
        return;
      }

      if ((e.key === "a" || e.key === "ArrowLeft") && state.imageFiles.length > 0) {
        e.preventDefault();
        setCurrentIndex(Math.max(0, state.currentIndex - 1));
        return;
      }
      if ((e.key === "d" || e.key === "ArrowRight") && state.imageFiles.length > 0) {
        e.preventDefault();
        setCurrentIndex(Math.min(state.imageFiles.length - 1, state.currentIndex + 1));
        return;
      }
      if (e.key === "Enter") {
        e.preventDefault();
        handleComplete();
        return;
      }
      if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        handleDeleteSelected();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "s") {
        e.preventDefault();
        forceSave();
        return;
      }
      if (e.key === "Escape") {
        setSelectedBoxId(null);
        return;
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [
    state.currentIndex,
    state.imageFiles.length,
    setCurrentIndex,
    handleComplete,
    handleDeleteSelected,
    forceSave,
  ]);

  if (!loaded) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-background text-foreground">
        <div className="text-muted-foreground">Loading...</div>
      </div>
    );
  }

  const hasImages = state.imageFiles.length > 0;

  return (
    <div className="flex flex-col h-screen bg-background text-foreground overflow-hidden">
      {/* Top bar */}
      <div className="flex items-center gap-2 px-3 py-2 border-b border-border bg-card/80 shrink-0">
        <h1 className="text-sm font-semibold mr-2 whitespace-nowrap">📦 Annotation Tool</h1>
        <button
          onClick={handleUploadImages}
          className="px-3 py-1.5 text-xs rounded bg-primary text-primary-foreground hover:bg-primary/90 transition-colors font-medium"
        >
          Upload Images
        </button>
        <button
          onClick={handleUploadLabels}
          className="px-3 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors"
        >
          Import Labels
        </button>
        <button
          onClick={handleDownload}
          className="px-3 py-1.5 text-xs rounded bg-success text-success-foreground hover:bg-success/90 transition-colors font-medium"
        >
          Download JSON
        </button>
        <button
          onClick={() => setShowConfirmClear(true)}
          className="px-3 py-1.5 text-xs rounded bg-destructive/20 text-destructive hover:bg-destructive/30 transition-colors"
        >
          Clear
        </button>
        <div className="flex-1" />
        {hasImages && (
          <div className="flex items-center gap-3 text-xs text-muted-foreground">
            <span className="font-mono">
              {state.currentIndex + 1} / {state.imageFiles.length}
            </span>
            <span>
              Completed: <span className="text-success font-semibold">{completedCount}</span> /{" "}
              {state.imageFiles.length}
            </span>
          </div>
        )}
      </div>

      {/* Main area */}
      {!hasImages ? (
        <div className="flex-1 flex items-center justify-center">
          <div className="text-center">
            <div className="text-6xl mb-4">🖼️</div>
            <h2 className="text-lg font-semibold text-foreground mb-2">No images loaded</h2>
            <p className="text-muted-foreground text-sm mb-4">
              Upload a folder of images to start annotating
            </p>
            <button
              onClick={handleUploadImages}
              className="px-6 py-2 rounded-lg bg-primary text-primary-foreground hover:bg-primary/90 transition-colors font-medium"
            >
              Upload Image Folder
            </button>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex overflow-hidden">
          {/* Left sidebar: image list */}
          <ImageListSidebar
            imageFiles={state.imageFiles}
            annotations={state.annotations}
            currentIndex={state.currentIndex}
            onSelectImage={setCurrentIndex}
          />

          {/* Center: canvas */}
          <div className="flex-1 flex flex-col overflow-hidden">
            {/* Image info bar */}
            <div className="flex items-center gap-2 px-3 py-1 border-b border-border bg-card/30 text-xs shrink-0">
              <span className="font-mono truncate text-foreground">{currentFilename}</span>
              <button
                onClick={handleAutoDetectCells}
                disabled={isDetectingCells}
                className="ml-2 px-3 py-1 rounded bg-primary text-primary-foreground hover:bg-primary/90 transition-colors disabled:opacity-50 disabled:cursor-wait font-medium"
              >
                {isDetectingCells ? "Detecting..." : "Auto Detect Cells"}
              </button>
              {detectStatus && (
                <span className="text-muted-foreground truncate">{detectStatus}</span>
              )}
              {currentAnnotation && (
                <span
                  className={`ml-auto px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                    currentAnnotation.status === "completed"
                      ? "bg-success/20 text-success"
                      : currentAnnotation.status === "in_progress"
                        ? "bg-warning/20 text-warning"
                        : "bg-muted text-muted-foreground"
                  }`}
                >
                  {currentAnnotation.status.replace("_", " ")}
                </span>
              )}
            </div>

            <AnnotationCanvas
              imageUrl={currentImageUrl}
              boxes={boxes}
              selectedBoxId={selectedBoxId}
              naturalWidth={naturalWidth}
              naturalHeight={naturalHeight}
              onNaturalSize={(w, h) => currentFilename && setNaturalSize(currentFilename, w, h)}
              onAddBox={(box) => {
                if (!currentFilename) return "";
                const newId = addBox(currentFilename, box);
                setFocusBoxId(newId);
                return newId;
              }}
              onUpdateBox={(id, updates) =>
                currentFilename && updateBox(currentFilename, id, updates)
              }
              onSelectBox={setSelectedBoxId}
            />

            {/* Navigation bar */}
            <div className="flex items-center justify-center gap-3 px-3 py-2 border-t border-border bg-card/50 shrink-0">
              <button
                onClick={() => setCurrentIndex(state.currentIndex - 1)}
                disabled={state.currentIndex <= 0}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              >
                ← Previous
              </button>
              <button
                onClick={handleComplete}
                className="px-6 py-1.5 text-xs rounded bg-success text-success-foreground hover:bg-success/90 transition-colors font-semibold"
              >
                ✓ Hoàn thành ảnh
              </button>
              <button
                onClick={() => setCurrentIndex(state.currentIndex + 1)}
                disabled={state.currentIndex >= state.imageFiles.length - 1}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              >
                Next →
              </button>
            </div>
          </div>

          {/* Right sidebar: box list */}
          <BoxListSidebar
            boxes={boxes}
            selectedBoxId={selectedBoxId}
            focusBoxId={focusBoxId}
            onSelectBox={setSelectedBoxId}
            onUpdateLabel={(id, label) =>
              currentFilename && updateBox(currentFilename, id, { label })
            }
            onDeleteBox={(id) => currentFilename && deleteBox(currentFilename, id)}
            onFocusHandled={() => setFocusBoxId(null)}
          />
        </div>
      )}

      {/* Confirm clear modal */}
      {showConfirmClear && (
        <div className="fixed inset-0 bg-background/80 flex items-center justify-center z-50">
          <div className="bg-card border border-border rounded-lg p-6 max-w-sm">
            <h3 className="text-sm font-semibold mb-2">Clear project?</h3>
            <p className="text-xs text-muted-foreground mb-4">
              This will delete all images and annotations. This action cannot be undone.
            </p>
            <div className="flex flex-wrap gap-2 justify-end">
              <button
                onClick={() => setShowConfirmClear(false)}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleClear}
                className="px-4 py-1.5 text-xs rounded bg-destructive text-destructive-foreground hover:bg-destructive/90 transition-colors"
              >
                Clear All
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Auto detect existing boxes choice */}
      {showDetectChoice && (
        <div className="fixed inset-0 bg-background/80 flex items-center justify-center z-50">
          <div className="bg-card border border-border rounded-lg p-6 max-w-sm">
            <h3 className="text-sm font-semibold mb-2">Auto Detect Cells</h3>
            <p className="text-xs text-muted-foreground mb-4">
              This image already has bounding boxes. What do you want to do?
            </p>
            <div className="flex flex-wrap gap-2 justify-end">
              <button
                onClick={() => void runAutoDetectCells("replace")}
                className="px-4 py-1.5 text-xs rounded bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
              >
                Replace existing boxes
              </button>
              <button
                onClick={() => void runAutoDetectCells("append")}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors"
              >
                Append detected boxes
              </button>
              <button
                onClick={() => setShowDetectChoice(false)}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors"
              >
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Empty bbox warning */}
      {showEmptyWarning && (
        <div className="fixed inset-0 bg-background/80 flex items-center justify-center z-50">
          <div className="bg-card border border-border rounded-lg p-6 max-w-sm">
            <h3 className="text-sm font-semibold mb-2">⚠️ Ảnh chưa có bbox</h3>
            <p className="text-xs text-muted-foreground mb-4">
              Ảnh này chưa có bbox. Bạn vẫn muốn đánh dấu hoàn thành?
            </p>
            <div className="flex gap-2 justify-end">
              <button
                onClick={() => setShowEmptyWarning(false)}
                className="px-4 py-1.5 text-xs rounded bg-secondary text-secondary-foreground hover:bg-accent transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={confirmCompleteEmpty}
                className="px-4 py-1.5 text-xs rounded bg-warning text-warning-foreground hover:bg-warning/90 transition-colors"
              >
                Hoàn thành
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Keyboard shortcuts hint */}
      <div className="shrink-0 flex items-center gap-4 px-3 py-1 border-t border-border bg-card/30 text-[10px] text-muted-foreground">
        <span>A/← Prev</span>
        <span>D/→ Next</span>
        <span>Enter Complete</span>
        <span>Del Delete box</span>
        <span>Ctrl+S Save</span>
        <span>Esc Deselect</span>
        <span>Alt+Drag Pan</span>
        <span>Scroll Zoom</span>
      </div>
    </div>
  );
}
