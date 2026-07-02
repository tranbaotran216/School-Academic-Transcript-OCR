import type { BBox, AnnotationJson, ImageAnnotation } from "./annotation-types";

const INPUT_PATH_PREFIX = "datasets/images/hoctap/";

export function generateInputPath(imageFilename: string): string {
  return INPUT_PATH_PREFIX + imageFilename;
}

export function imageFilenameToJsonFilename(imageFilename: string): string {
  const lastDot = imageFilename.lastIndexOf(".");
  if (lastDot === -1) return imageFilename + ".json";
  return imageFilename.substring(0, lastDot) + ".json";
}

export function jsonFilenameToImageBase(jsonFilename: string): string {
  const lastDot = jsonFilename.lastIndexOf(".");
  if (lastDot === -1) return jsonFilename;
  return jsonFilename.substring(0, lastDot);
}

export function generateJsonForImage(
  imageFilename: string,
  boxes: BBox[]
): AnnotationJson {
  return {
    input_path: generateInputPath(imageFilename),
    boxes: boxes.map((b) => ({
      label: b.label,
      coordinate: [...b.coordinate],
    })),
  };
}

export interface DisplayTransform {
  scale: number;
  offsetX: number;
  offsetY: number;
}

export function convertDisplayToOriginalCoordinates(
  displayX: number,
  displayY: number,
  transform: DisplayTransform,
  naturalWidth: number,
  naturalHeight: number
): [number, number] {
  let x = (displayX - transform.offsetX) / transform.scale;
  let y = (displayY - transform.offsetY) / transform.scale;
  x = Math.max(0, Math.min(x, naturalWidth));
  y = Math.max(0, Math.min(y, naturalHeight));
  return [x, y];
}

export function convertOriginalToDisplayCoordinates(
  origX: number,
  origY: number,
  transform: DisplayTransform
): [number, number] {
  return [
    origX * transform.scale + transform.offsetX,
    origY * transform.scale + transform.offsetY,
  ];
}

export function normalizeBBox(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  naturalWidth: number,
  naturalHeight: number
): [number, number, number, number] {
  let nx1 = Math.min(x1, x2);
  let ny1 = Math.min(y1, y2);
  let nx2 = Math.max(x1, x2);
  let ny2 = Math.max(y1, y2);
  nx1 = Math.max(0, Math.min(nx1, naturalWidth));
  ny1 = Math.max(0, Math.min(ny1, naturalHeight));
  nx2 = Math.max(0, Math.min(nx2, naturalWidth));
  ny2 = Math.max(0, Math.min(ny2, naturalHeight));
  return [nx1, ny1, nx2, ny2];
}

export function isBBoxTooSmall(
  coord: [number, number, number, number],
  minSize = 2
): boolean {
  return (
    Math.abs(coord[2] - coord[0]) < minSize ||
    Math.abs(coord[3] - coord[1]) < minSize
  );
}

export function generateId(): string {
  return Math.random().toString(36).substring(2, 10) + Date.now().toString(36);
}

const SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];

export function isImageFile(filename: string): boolean {
  const lower = filename.toLowerCase();
  return SUPPORTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function parseImportedJson(
  text: string
): { boxes: BBox[] } | null {
  try {
    const data = JSON.parse(text);
    if (!data || !Array.isArray(data.boxes)) return null;
    const boxes: BBox[] = data.boxes.map((b: any) => ({
      id: generateId(),
      label: typeof b.label === "string" ? b.label : "",
      coordinate: Array.isArray(b.coordinate) && b.coordinate.length === 4
        ? (b.coordinate.map(Number) as [number, number, number, number])
        : [0, 0, 0, 0],
    }));
    return { boxes };
  } catch {
    return null;
  }
}
