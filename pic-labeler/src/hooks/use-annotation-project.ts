import { useState, useCallback, useEffect, useRef } from "react";
import type {
  ProjectState,
  ImageAnnotation,
  BBox,
  ImageStatus,
} from "@/lib/annotation-types";
import {
  saveProject,
  loadProject,
  clearProject,
  saveImageBlob,
  loadImageBlob,
  clearImageBlobs,
} from "@/lib/annotation-store";
import { generateId } from "@/lib/annotation-helpers";

const EMPTY_STATE: ProjectState = {
  imageFiles: [],
  currentIndex: 0,
  annotations: {},
};

export function useAnnotationProject() {
  const [state, setState] = useState<ProjectState>(EMPTY_STATE);
  const [loaded, setLoaded] = useState(false);
  const [currentImageUrl, setCurrentImageUrl] = useState<string | null>(null);
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Load from IndexedDB on mount
  useEffect(() => {
    loadProject().then((saved) => {
      if (saved) setState(saved);
      setLoaded(true);
    });
  }, []);

  // Debounced save
  const persistState = useCallback((newState: ProjectState) => {
    if (saveTimer.current) clearTimeout(saveTimer.current);
    saveTimer.current = setTimeout(() => {
      saveProject(newState);
    }, 300);
  }, []);

  const updateState = useCallback(
    (updater: (prev: ProjectState) => ProjectState) => {
      setState((prev) => {
        const next = updater(prev);
        persistState(next);
        return next;
      });
    },
    [persistState]
  );

  // Load current image blob URL
  useEffect(() => {
    if (!loaded || state.imageFiles.length === 0) {
      setCurrentImageUrl(null);
      return;
    }
    const filename = state.imageFiles[state.currentIndex];
    if (!filename) { setCurrentImageUrl(null); return; }
    let revoked = false;
    loadImageBlob(filename).then((blob) => {
      if (revoked) return;
      if (blob) {
        const url = URL.createObjectURL(blob);
        setCurrentImageUrl(url);
      } else {
        setCurrentImageUrl(null);
      }
    });
    return () => {
      revoked = true;
      if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loaded, state.currentIndex, state.imageFiles]);

  const loadImages = useCallback(
    async (files: File[]) => {
      const sorted = [...files].sort((a, b) =>
        a.name.localeCompare(b.name, undefined, { numeric: true })
      );
      const filenames = sorted.map((f) => f.name);

      // Save blobs
      for (const f of sorted) {
        await saveImageBlob(f.name, f);
      }

      updateState((prev) => {
        const annotations = { ...prev.annotations };
        for (const name of filenames) {
          if (!annotations[name]) {
            annotations[name] = {
              filename: name,
              boxes: [],
              status: "unlabeled",
              naturalWidth: 0,
              naturalHeight: 0,
            };
          }
        }
        // Merge with existing
        const allFiles = Array.from(new Set([...prev.imageFiles, ...filenames]));
        allFiles.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
        return { ...prev, imageFiles: allFiles, annotations };
      });
    },
    [updateState]
  );

  const setCurrentIndex = useCallback(
    (index: number) => {
      updateState((prev) => ({
        ...prev,
        currentIndex: Math.max(0, Math.min(index, prev.imageFiles.length - 1)),
      }));
    },
    [updateState]
  );

  const currentFilename = state.imageFiles[state.currentIndex] ?? null;
  const currentAnnotation: ImageAnnotation | null = currentFilename
    ? state.annotations[currentFilename] ?? null
    : null;

  const updateAnnotation = useCallback(
    (filename: string, updater: (a: ImageAnnotation) => ImageAnnotation) => {
      updateState((prev) => {
        const existing = prev.annotations[filename];
        if (!existing) return prev;
        const updated = updater(existing);
        // Auto set in_progress if boxes changed
        if (
          updated.status === "unlabeled" &&
          updated.boxes.length > 0
        ) {
          updated.status = "in_progress";
        }
        return {
          ...prev,
          annotations: { ...prev.annotations, [filename]: updated },
        };
      });
    },
    [updateState]
  );

  const setNaturalSize = useCallback(
    (filename: string, w: number, h: number) => {
      updateAnnotation(filename, (a) => ({
        ...a,
        naturalWidth: w,
        naturalHeight: h,
      }));
    },
    [updateAnnotation]
  );

  const addBox = useCallback(
    (filename: string, box: Omit<BBox, "id">) => {
      const newBox: BBox = { ...box, id: generateId() };
      updateAnnotation(filename, (a) => ({
        ...a,
        boxes: [...a.boxes, newBox],
      }));
      return newBox.id;
    },
    [updateAnnotation]
  );

  const updateBox = useCallback(
    (filename: string, boxId: string, updates: Partial<BBox>) => {
      updateAnnotation(filename, (a) => ({
        ...a,
        boxes: a.boxes.map((b) =>
          b.id === boxId ? { ...b, ...updates } : b
        ),
      }));
    },
    [updateAnnotation]
  );

  const deleteBox = useCallback(
    (filename: string, boxId: string) => {
      updateAnnotation(filename, (a) => ({
        ...a,
        boxes: a.boxes.filter((b) => b.id !== boxId),
      }));
    },
    [updateAnnotation]
  );

  const completeImage = useCallback(
    (filename: string) => {
      updateAnnotation(filename, (a) => ({ ...a, status: "completed" }));
    },
    [updateAnnotation]
  );

  const goToNextUncompleted = useCallback(() => {
    setState((prev) => {
      const start = prev.currentIndex + 1;
      for (let i = start; i < prev.imageFiles.length; i++) {
        const ann = prev.annotations[prev.imageFiles[i]];
        if (!ann || ann.status !== "completed") {
          const next = { ...prev, currentIndex: i };
          persistState(next);
          return next;
        }
      }
      // If no uncompleted found, just go next
      const nextIdx = Math.min(prev.currentIndex + 1, prev.imageFiles.length - 1);
      const next = { ...prev, currentIndex: nextIdx };
      persistState(next);
      return next;
    });
  }, [persistState]);

  const importLabels = useCallback(
    (labels: Record<string, { boxes: BBox[] }>) => {
      updateState((prev) => {
        const annotations = { ...prev.annotations };
        for (const [jsonName, data] of Object.entries(labels)) {
          // Match by base name
          const base = jsonName.replace(/\.json$/i, "");
          const matchedFile = prev.imageFiles.find((f) => {
            const fBase = f.substring(0, f.lastIndexOf("."));
            return fBase === base;
          });
          if (matchedFile && annotations[matchedFile]) {
            annotations[matchedFile] = {
              ...annotations[matchedFile],
              boxes: data.boxes,
              status: "completed",
            };
          }
        }
        return { ...prev, annotations };
      });
    },
    [updateState]
  );

  const clearAll = useCallback(async () => {
    await clearProject();
    await clearImageBlobs(state.imageFiles);
    setState(EMPTY_STATE);
    setCurrentImageUrl(null);
  }, [state.imageFiles]);

  const getImageUrl = useCallback(async (filename: string): Promise<string | null> => {
    const blob = await loadImageBlob(filename);
    return blob ? URL.createObjectURL(blob) : null;
  }, []);

  const completedCount = Object.values(state.annotations).filter(
    (a) => a.status === "completed"
  ).length;

  const forceSave = useCallback(() => {
    saveProject(state);
  }, [state]);

  return {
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
    getImageUrl,
    forceSave,
  };
}
