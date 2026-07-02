import JSZip from "jszip";
import { generateJsonForImage, imageFilenameToJsonFilename } from "./annotation-helpers";
import type { ImageAnnotation, BBox } from "./annotation-types";

export async function exportCompletedLabelsAsZip(
  annotations: Record<string, ImageAnnotation>
): Promise<Blob | null> {
  const completed = Object.values(annotations).filter(
    (a) => a.status === "completed"
  );
  if (completed.length === 0) return null;

  const zip = new JSZip();
  const labelsFolder = zip.folder("labels")!;

  for (const ann of completed) {
    const json = generateJsonForImage(ann.filename, ann.boxes);
    const jsonFilename = imageFilenameToJsonFilename(ann.filename);
    labelsFolder.file(jsonFilename, JSON.stringify(json, null, 2));
  }

  return zip.generateAsync({ type: "blob" });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
